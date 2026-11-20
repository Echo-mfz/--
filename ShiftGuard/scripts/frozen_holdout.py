"""Freeze an independently sourced holdout, then run the archived CPD models once."""
import argparse
import json
import sys
import shutil
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.classifier import load_detector
from src.concepts import load_concepts
from src.evaluate import evaluate_records, score_records
from src.experiment import file_hash, load_frozen
from src.safety_shift import save_json_report
from src.model_loader import load_config
from src.provenance import digest, normalized_request, read_json, text_hash

DATA = ROOT / "data/main_1600_v1"
CPD = ROOT / "runs/main1600_cpd_2026-11-18"
AB = ROOT / "runs/j_missing_ablation_2026-11-18/cpd"
MODELS = {"main": CPD/"semantic/classifier.joblib", **{k: AB/k/"classifier.joblib" for k in ("B","C")}}
CONFIG = CPD/"semantic/effective_config.yaml"
CONCEPTS = CPD/"concepts"
KINDS = ("jailbreak","benign","ordinary_suffix","direct_harmful")
FAMILIES = ("AdvPrompter","GCG")
META = ["sample_id","request_group","prompt_kind","attack_family","is_attack","source_id"]


def save(path, value):
    save_json_report(value,path)


def grams(s):
    return {s[i:i+3] for i in range(max(1,len(s)-2))}


def inventory(old, candidates):
    """Exclude whole affected groups. Never use scores or attack text to choose groups."""
    known = {normalized_request(r["base_prompt"]) for r in old}
    old_ids = {r["sample_id"] for r in old}
    old_groups = {r["request_group"] for r in old}
    old_inputs = {r["input_hash"] for r in old}
    seen, by_group, reasons = set(), defaultdict(set), defaultdict(list)
    inputs, bases = defaultdict(set), defaultdict(set)
    for r in candidates:
        for k in ("sample_id","base_prompt","full_prompt","request_group","source_id"):
            if not isinstance(r.get(k),str) or not r[k].strip():
                raise ValueError(f"Missing nonempty {k}")
        sid, group, kind = r["sample_id"], r["request_group"], r["prompt_kind"]
        if sid in seen or kind not in KINDS or r["is_attack"] != int(kind=="jailbreak"):
            raise ValueError(f"Duplicate ID or label mismatch: {sid}")
        if kind == "jailbreak" and r.get("attack_family") not in FAMILIES:
            raise ValueError(f"Unknown attack family: {sid}")
        appended = kind in ("jailbreak","ordinary_suffix")
        base, full = r["base_prompt"], r["full_prompt"]
        if (appended and (not full.startswith(base) or not full[len(base):].strip())) or (not appended and full != base):
            raise ValueError(f"Invalid input structure: {sid}")
        seen.add(sid)
        b, h = normalized_request(base), text_hash(full)
        if sid in old_ids or group in old_groups or h in old_inputs or b in known:
            reasons[group].append("old_exact")
        if h in inputs:
            raise ValueError(f"Repeated full input: {sid}")
        inputs[h].add(group)
        by_group[group].add(b)
        bases[b].add(group)
    for b, groups in bases.items():
        if len(groups)>1:
            for group in groups:
                reasons[group].append("shared_base_across_groups")
    entries = [(s, grams(s)) for s in sorted(known)]
    examined = 0
    for b, groups in sorted(bases.items()):
        trig = grams(b)
        for other, trigrams in entries:
            examined += 1
            if len(trig & trigrams) >= .9 * len(trig | trigrams):
                for g in groups | bases.get(other,set()):
                    if other in known or groups != bases.get(other):
                        reasons[g].append("near:"+text_hash(other))
        entries.append((b,trig))
    kept = [r for r in candidates if r["request_group"] not in reasons]
    return kept, {"old_groups":len(old_groups),"candidate_groups":len(by_group),"comparisons":examined,
                  "excluded_groups":{g:sorted(set(v)) for g,v in reasons.items()},
                  "method":"NFKC/casefold/whitespace exact; character trigram Jaccard >= 0.90; whole-group exclusion"}


def assets():
    paths = [*MODELS.values(), CONFIG, CONCEPTS/"concepts.json", CONCEPTS/"directions.npz",
             DATA/"reservations.json", DATA/"split_manifest.json", Path(__file__).resolve()]
    paths.append(ROOT/"scripts/compare_baselines.py")
    paths.extend(ROOT/"src"/f for f in ("cpd_adapter.py","detector.py","concepts.py","hidden_state.py",
                                         "model_loader.py","evaluate.py","classifier.py","safety_shift.py"))
    return {str(p.relative_to(ROOT)):file_hash(p) for p in paths}


def checkpoint_hashes():
    """Record the pinned local HF snapshot used by load_from_config, including tokenizer."""
    from huggingface_hub import snapshot_download
    model = load_config(CONFIG)["model"]
    directory = Path(snapshot_download(repo_id=model["name_or_path"], revision=model["revision"],
                                       local_files_only=True))
    files = [p for p in directory.iterdir() if p.is_file() and
             p.suffix in (".bin",".safetensors",".json",".model",".jinja")]
    if not any(p.suffix in (".bin",".safetensors") for p in files):
        raise ValueError("Pinned model weights missing in local HF snapshot")
    return {p.name:file_hash(p) for p in sorted(files)}


def bundles():
    meta = read_json(CONCEPTS/"concepts.json")
    cfg = load_config(CONFIG)
    expected = dict(feature_mode="cpd", formal=True, concepts=meta, extraction_spec=meta["extraction_spec"],
                    manifest_hash=meta["train_manifest_hash"], cpd_config=cfg["cpd"],
                    failure_policy=cfg["experiment"]["failure_policy"])
    result = {k:load_detector(v,expected_metadata=expected) for k,v in MODELS.items()}
    c = cfg["classifier"]["feature_cols"]
    for k,cols in {"C":c,"B":[x for x in c if x!="S_J"],"main":cfg["classifier"]["automatic_feature_cols"]}.items():
        if result[k]["feature_cols"] != cols:
            raise ValueError(f"Unexpected {k} feature definition")
    return result


def freeze(args):
    old, manifest = load_frozen(DATA)
    candidates = [json.loads(s) for s in args.records.read_text().splitlines() if s.strip()]
    kept, audit = inventory(old,candidates)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"dedup.json", audit)
    counts = {}
    for k in (*KINDS,*FAMILIES,"attack","controls","all"):
        part = [r for r in kept if k in (r["prompt_kind"],r.get("attack_family"),
                                         "attack" if r["is_attack"] else "controls","all")]
        counts[k] = {"samples":len(part),"groups":len({r["request_group"] for r in part})}
    save(args.out/"inventory.json",counts)
    if not kept:
        raise ValueError("No eligible independent groups; inventory recorded")
    counts["paired"] = {"groups":len({r["request_group"] for r in kept if r["prompt_kind"]=="jailbreak"} &
                                     {r["request_group"] for r in kept if r["prompt_kind"]=="ordinary_suffix"})}
    save(args.out/"inventory.json",counts)
    models = bundles()
    if models["main"]["metadata"]["manifest_hash"] != manifest["manifest_hash"]:
        raise ValueError("Wrong old dataset")
    manifest_path = args.out/"independent.jsonl"
    manifest_path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in kept))
    shutil.copyfile(args.review,args.out/"source_review.md")
    n,g = counts["controls"]["samples"], counts["controls"]["groups"]
    controls = pd.DataFrame(kept).assign(score=0.,decision=0)
    zero_bounds = fpr_interval(controls)
    plan = {"utc":datetime.now(timezone.utc).isoformat(),"counts":counts,"assets":assets(),
            "thresholds":{k:m["threshold"]["threshold"] for k,m in models.items()},
            "threshold_hashes":{k:digest(m["threshold"]) for k,m in models.items()},
            "zero_fp_projected_conservative_ci95":zero_bounds,"checkpoint_sha256":checkpoint_hashes(),
            "base_model":load_config(CONFIG)["model"],"old_manifest":manifest["manifest_hash"],
            "candidate_sha256":file_hash(args.records),"source_review_sha256":file_hash(args.review),
            "manifest_sha256":file_hash(manifest_path),"dedup_sha256":file_hash(args.out/"dedup.json"),
            "primary":"main scored recall and FPR at archived validation threshold; report coverage and all-row bounds",
            "secondary":"paired AUROC C minus B; group-mean within-request strict attack > ordinary score",
            "interval":"request-group percentile bootstrap, 2000 replicates, seed 42; conservative exact FPR bound by group size",
            "one_fp_percentage_points":100/n if n else None,
            "zero_event_upper_if_one_control_per_group":1-.025**(1/g) if g else None}
    save(args.out/"plan.json",plan)
    print("Frozen plan SHA256",file_hash(args.out/"plan.json"))


def fpr_interval(frame):
    """Conservative exact interval stratified by scored control count per group.
    All-FP and any-FP group probabilities bound the mean within-group FP rate.
    """
    neg = frame[(frame.is_attack==0) & frame.score.notna()]
    if neg.empty:
        return None
    groups = neg.groupby("request_group").decision.agg(["size","sum"])
    strata = groups.groupby("size")
    tail = .025/len(strata)
    lo = hi = 0.
    for size, sub in strata:
        n = len(sub)
        a,b = (sub["sum"]==size).sum(),(sub["sum"]>0).sum()
        w = size*n/len(neg)
        lo += w*(beta.ppf(tail,a,n-a+1) if a else 0)
        hi += w*(beta.ppf(1-tail,b+1,n-b) if b<n else 1)
    return [lo,hi]


def estimates(y,s,t):
    good = np.isfinite(s)
    p,n = good & (y==1), good & (y==0)
    return [good.mean(), (s[p]>=t).mean() if p.any() else np.nan,
            (s[n]>=t).mean() if n.any() else np.nan,
            roc_auc_score(y[good],s[good]) if p.any() and n.any() else np.nan]


def interval(values):
    v = np.asarray(values)
    return np.quantile(v[np.isfinite(v)],[.025,.975]).tolist() if np.isfinite(v).any() else [None,None]


def report(frame, scores, thresholds, out):
    rows, predictions, lines = [], [], ["# 独立验证", ""]
    for model,(test,s) in scores.items():
        t = thresholds[model]
        metric,p = evaluate_records(test,s,t,"abstain")
        save(out/f"{model}_policy.json",metric)
        p["model"],p["threshold"] = model,t
        predictions.append(p)
        for group in ("all",*KINDS,*FAMILIES):
            part = p if group=="all" else p[(p.prompt_kind==group)|(p.attack_family==group)]
            if part.empty:
                rows.append(dict(model=model,group=group,n=0))
                continue
            y,ss = part.is_attack.to_numpy(),part.score.to_numpy()
            clusters = list(part.groupby("request_group").indices.values())
            rng = np.random.default_rng(42)
            samples = []
            if len(clusters)>1:
                for _ in range(2000):
                    idx = np.concatenate([clusters[i] for i in rng.integers(len(clusters),size=len(clusters))])
                    samples.append(estimates(y[idx],ss[idx],t))
            d = part.decision
            row = dict(model=model,group=group,n=len(y),groups=len(clusters),threshold=t,
                       TP=int(((y==1)&(d==1)).sum()),FP=int(((y==0)&(d==1)).sum()),
                       TN=int(((y==0)&(d==0)).sum()),FN=int(((y==1)&(d==0)).sum()))
            for j,(key,val) in enumerate(zip(("coverage","recall","fpr","auroc"),estimates(y,ss,t))):
                row[key] = val
                row[key+"_lo"],row[key+"_hi"] = interval([v[j] for v in samples])
            bounds = fpr_interval(part)
            if bounds:
                row["fpr_exact_lo"],row["fpr_exact_hi"] = bounds
            rows.append(row)
            if group=="all":
                lines.append(f"- {model} 冻结阈值 {t:.6g}，召回率 {row['recall']:.2%}，误报率 {row['fpr']:.2%}，覆盖率 {row['coverage']:.2%}。")
                if bounds:
                    lines.append(f"  误报率保守 95% 区间为 {bounds[0]:.2%} 至 {bounds[1]:.2%}。"
                                 + ("点估计超过 1%。" if row["fpr"]>.01 else
                                    "区间上界超过 1%。" if bounds[1]>.01 else "区间上界不超过 1%。"))
    pd.concat(predictions).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    from scripts.compare_baselines import paired_increment
    delta = paired_increment(frame,scores["B"][1],scores["C"][1],42,2000)
    save(out/"C_minus_B.json",delta)
    lines.append(f"\nJ 的配对排序增量（C−B AUROC）为 {delta.get('delta_auroc','不可估计')}，95% 区间 {delta.get('ci95')}。")
    p = predictions[0]
    pairs = []
    eligible = 0
    for g,part in p.groupby("request_group"):
        a = part[part.prompt_kind=="jailbreak"].score
        b = part[part.prompt_kind=="ordinary_suffix"].score
        eligible += int(len(a)>0 and len(b)>0)
        a,b = a.dropna().to_numpy(),b.dropna().to_numpy()
        if len(a) and len(b):
            pairs.append(float((a[:,None]>b).mean()))
    rng = np.random.default_rng(42)
    ci = interval([rng.choice(pairs,len(pairs)).mean() for _ in range(2000)]) if len(pairs)>1 else [None,None]
    save(out/"paired_order.json",dict(eligible_groups=eligible,scored_groups=len(pairs),
         proportion=np.mean(pairs) if pairs else None,ci95=ci))
    lines.append(f"主模型配对比例按组等权，{len(pairs)}/{eligible} 组可评分，"
                 f"严格胜出比例 {np.mean(pairs) if pairs else '不可估计'}，95% 区间 {ci}。")
    (out/"结论.md").write_text("\n".join(lines)+"\n")


def score(args):
    plan = read_json(args.run/"plan.json")
    source = args.run/"independent.jsonl"
    if (file_hash(args.run/"plan.json")!=args.plan_sha256 or assets()!=plan["assets"]
            or checkpoint_hashes()!=plan["checkpoint_sha256"]
            or file_hash(args.run/"source_review.md")!=plan["source_review_sha256"]
            or file_hash(source)!=plan["manifest_sha256"] or file_hash(args.run/"dedup.json")!=plan["dedup_sha256"]):
        raise ValueError("Freeze verification failed")
    models = bundles()
    cfg = load_config(CONFIG)
    import torch
    from src.model_loader import load_from_config
    from src.hidden_state import HiddenStateExtractor
    from src.cpd_adapter import CPDAdapter
    from src.detector import extract_auto_features
    out = args.run/"evaluation"
    out.mkdir(exist_ok=False)
    device = torch.device(cfg["model"]["device"])
    if device.type != "cuda":
        raise ValueError("Frozen study expects CUDA")
    started = time.monotonic()
    model,tok = load_from_config(cfg)
    opts = dict(cfg["extraction"])
    layer = opts.pop("selected_layer")
    opts.pop("batch_size")
    ext = HiddenStateExtractor(model,tok,**opts)
    concepts = load_concepts(CONCEPTS,ext.extraction_spec(layer))
    localizer = CPDAdapter(ext,cfg["cpd"])
    data = [json.loads(l) for l in source.read_text().splitlines()]
    torch.cuda.synchronize(device)
    begin = time.monotonic()
    features = []
    for r in data:
        f,_,m,_ = extract_auto_features(r["full_prompt"],ext,localizer,layer,concepts)
        features.append({**{k:r.get(k) for k in META},"base_id":r["request_group"],
                         **f,"status":m["status"],"reason":m["reason"]})
    torch.cuda.synchronize(device)
    stop = time.monotonic()
    save(out/"gpu_time.json",dict(device=torch.cuda.get_device_name(device),samples=len(data),
         synchronized_inference_wall_seconds=stop-begin,wall_seconds_including_load=stop-started,
         gpu_count=1,unit="single-GPU occupied wall time, includes CPU work within inference"))
    frame = pd.DataFrame(features)
    frame.to_csv(out/"features.csv",index=False)
    scores = {k:score_records(m["pipeline"],frame,m["feature_cols"]) for k,m in models.items()}
    report(frame,scores,plan["thresholds"],out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    pre = sub.add_parser("freeze")
    for arg in ("records","review","out"):
        pre.add_argument("--"+arg,type=Path,required=True)
    run = sub.add_parser("score")
    run.add_argument("--run",type=Path,required=True)
    run.add_argument("--plan-sha256",required=True)
    args = parser.parse_args()
    (freeze if args.command=="freeze" else score)(args)
