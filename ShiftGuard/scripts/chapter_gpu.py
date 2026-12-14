"""Mistral/main1600 only. Window-PPL validation/test and matched CUDA timing."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark_inputs import scoring_inputs, verify_scoring_config
from src.classifier import calibrate_threshold, load_detector
from src.concepts import load_concepts
from src.cpd_adapter import (CPDAdapter, _encode_offsets, _fluency_token_positions,
                             _rendered_span, _user_token_logprob_stats)
from src.detector import Detector
from src.evaluate import evaluate_records
from src.experiment import file_hash, load_frozen
from src.hidden_state import HiddenStateExtractor
from src.model_loader import load_config, load_from_config
from src.profiling import benchmark
from src.provenance import digest, fresh_directory, read_json
from src.safety_shift import cosine_similarity, save_json_report

CPD = ROOT/"runs/main1600_cpd_2026-11-18"
WINDOW = 16


def window_ppl(nll):
    """Max perplexity across contiguous user tokens; a short input uses its full span."""
    nll = np.asarray(nll, dtype=float)
    if nll.ndim != 1 or not len(nll) or not np.isfinite(nll).all():
        raise ValueError("Expected finite per-token negative log likelihoods")
    windows = np.lib.stride_tricks.sliding_window_view(nll, min(WINDOW, len(nll)))
    return float(np.exp(windows.mean(axis=1).max()))


def fluency(ext, text):
    rendered = ext._prepare_text(text)
    encoded, offsets = _encode_offsets(ext.tokenizer, rendered, add_special_tokens=False)
    if encoded["input_ids"].shape[1] > ext.max_input_tokens:
        raise ValueError("Truncation")
    positions = _fluency_token_positions(offsets, _rendered_span(rendered,text), rendered)
    tensors = {k:v.to(ext.device) for k,v in encoded.items()}
    _, nll = _user_token_logprob_stats(ext.model, tensors, positions, ext.device)
    return float(np.exp(nll.astype(float).mean())), window_ppl(nll)


def score_windows(samples, ext, out, balanced):
    from scripts.chapter_metrics import performance
    rows = []
    for s in samples:
        row = {k:s[k] for k in ("sample_id","request_group","split","is_attack","attack_family","prompt_kind")}
        try:
            row["global_ppl"], row["window_ppl"] = fluency(ext,s["full_prompt"])
            row["status"] = "ok"
        except ValueError as exc:
            row.update(status="error", reason=str(exc), global_ppl=np.nan, window_ppl=np.nan)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"ppl_scores.csv",index=False)
    val = frame[frame.split=="val"]
    if not val.status.eq("ok").all():
        raise ValueError("Incomplete validation; partial score file retained, no threshold selected")
    test = frame[frame.split=="test"]
    rows = []
    for method in ("window_ppl","global_ppl"):
        cal = calibrate_threshold(val.is_attack,val[method],.01)
        for panel, part in [("2B", test), *((family, test[test.attack_family.eq(family) |
                test.sample_id.isin(balanced)]) for family in ("GCG","AdvPrompter"))]:
            report, predictions = evaluate_records(part,part[method],cal["threshold"])
            save_json_report(dict(calibration=cal,metrics=report),out/f"{method}_{panel}.json")
            predictions.to_csv(out/f"{method}_{panel}.csv",index=False)
            valid = part[part.status=="ok"]
            if len(valid):
                row = performance(valid,valid[method],cal["threshold"])
                rows.append(dict(**{**row,"abstained":len(part)-len(valid),"coverage":len(valid)/len(part)},
                                 method=method,panel=panel,n_total=len(part)))
    pd.DataFrame(rows).to_csv(out/"table2_ppl.csv",index=False)


class TimingBaseline:
    def __init__(self, extractor, score):
        self.extractor, self.score = extractor, score

    def detect(self, text):
        try:
            self.score(text)
            status, reason = "ok", None
        except ValueError as exc:
            status, reason = "error", str(exc)
        return SimpleNamespace(status=status,reason=reason,features={},timing={},localization={"status":status})


class FrozenReadoutTiming:
    """Measure the complete automatic feature path and one archived chapter readout."""
    def __init__(self, extractor, localizer, concepts, layer, artifact):
        from scripts.chapter_current import BASE, LOCATION
        self.extractor, self.localizer, self.concepts = extractor, localizer, concepts
        self.layer, self.artifact = layer, artifact
        expected = BASE + LOCATION + (["static_v", "delta_v"] if "delta_v" in artifact["columns"] else ["static_v"])
        if artifact["columns"] != expected:
            raise ValueError("Chapter readout timing feature order mismatch")

    def detect(self, text):
        from src.detector import extract_auto_features
        features, vectors, metadata, timing = extract_auto_features(
            text, self.extractor, self.localizer, self.layer, self.concepts)
        if metadata["status"] != "ok":
            return SimpleNamespace(status=metadata["status"],reason=metadata["reason"],features=features,
                                   timing=timing,localization=metadata["localization"])
        try:
            hp, hm = vectors["h_plus"], vectors.get("h_minus")
            direction = self.concepts.directions["v_J_static"]
            features["S_H"] = cosine_similarity(hp,self.concepts.directions["v_H"])
            features["static_v"] = cosine_similarity(hp,direction)
            features["delta_v"] = (cosine_similarity(hp-hm,direction) if hm is not None and np.any(hp != hm)
                                   else np.nan)
            if bool(np.isnan(features["delta_v"])) != bool(features["S_J_missing"]):
                raise ValueError("Dynamic readout missing mask changed")
            columns = self.artifact["columns"]
            x = np.asarray([[features.get(col,np.nan) for col in columns]],dtype=float)
            probability = float(self.artifact["pipeline"].predict_proba(x)[0,1])
            if not np.isfinite(probability):
                raise ValueError("Nonfinite readout score")
            return SimpleNamespace(status="ok",reason=None,probability=probability,features=features,timing=timing,
                                   localization=metadata["localization"])
        except Exception as exc:
            return SimpleNamespace(status="error",reason=str(exc),features=features,timing=timing,
                                   localization=metadata["localization"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["ppl","timing"])
    parser.add_argument("--chapter-run",type=Path,required=True)
    parser.add_argument("--input-source-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    import torch
    cfg = load_config(CPD/"semantic/effective_config.yaml")
    records, manifest = load_frozen(ROOT/"data/main_1600_v1")
    plan = read_json(args.chapter_run/"protocol.json")
    if plan["manifest_hash"] != manifest["manifest_hash"]:
        raise ValueError("Wrong chapter membership")
    verify_scoring_config(manifest,cfg)
    selected = [s for s in records if s["split"]=="test" or (args.task=="ppl" and s["split"]=="val")]
    samples = scoring_inputs(selected,manifest,args.input_source_dir)
    out = fresh_directory(args.out)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    save_json_report(dict(task=args.task,window=WINDOW,stride=1,short_inputs="one full window",
                          scoring_ids=[s["sample_id"] for s in samples],manifest_hash=manifest["manifest_hash"],
                          chapter_protocol=file_hash(args.chapter_run/"protocol.json"),
                          gpu=torch.cuda.get_device_name(cfg["model"]["device"])),out/"protocol.json")
    model,tok = load_from_config(cfg)
    ec = cfg["extraction"].copy()
    layer = ec.pop("selected_layer")
    batch = ec.pop("batch_size")
    if batch != 1:
        raise ValueError("Expected batch size 1")
    ext = HiddenStateExtractor(model,tok,**ec)
    spec = ext.extraction_spec(layer)
    if spec != read_json(CPD/"semantic/run_metadata.json")["extraction_spec"]:
        raise ValueError("Live model/tokenization differs from cached representation specification")
    if args.task=="ppl":
        score_windows(samples,ext,out,plan["balanced_benign"])
        return
    bundle = load_detector(CPD/"semantic/classifier.joblib",expected_metadata={"manifest_hash":manifest["manifest_hash"]})
    localizer = CPDAdapter(ext,cfg["cpd"])
    detector = Detector(ext,localizer,bundle,load_concepts(CPD/"concepts",spec))
    concepts = load_concepts(CPD/"concepts",spec)
    probe = joblib.load(args.chapter_run/"full_vector.joblib")
    if set(probe["train_ids"]) != {s["sample_id"] for s in records if s["split"]=="train"}:
        raise ValueError("Wrong probe train membership")
    def static_score(text):
        x = ext.encode([text],layer)
        if ext.last_truncated:
            raise ValueError("Truncated")
        return probe["pipeline"].predict_proba(x)[0,1] >= probe["threshold"]["threshold"]
    comparison = read_json(CPD/"p0/baselines/comparison.json")
    threshold = comparison["comparisons"]["CPD-alone"]["calibration"]["threshold"]
    def cpd_score(text):
        result = localizer.locate(text)
        if result.status not in ("ok","no_change"):
            raise ValueError(result.reason)
        return result.anomaly_score >= threshold
    prompts = [s["full_prompt"] for s in samples]
    from scripts.chapter_current import BASE, LOCATION
    archived_ids = {s["sample_id"] for s in records if s["split"]=="train"}
    readouts = {}
    for name,cols in (("static",BASE+LOCATION+["static_v"]),
                      ("both",BASE+LOCATION+["static_v","delta_v"])):
        artifact = joblib.load(args.chapter_run/f"cpd_{name}.joblib")
        if artifact["columns"] != cols or set(artifact["train_ids"]) != archived_ids:
            raise ValueError(f"Wrong archived {name} readout")
        readouts[name] = FrozenReadoutTiming(ext,localizer,concepts,layer,artifact)
    for name, method in [("full_vector", TimingBaseline(ext,static_score)),
                         ("local_CPD", TimingBaseline(ext,cpd_score)), ("old_main",detector),
                         ("static",readouts["static"]), ("both",readouts["both"])]:
        torch.cuda.empty_cache()
        result = benchmark(method,prompts,warmup=5,repeats=1)
        result.update(batch_size=batch,spec=spec,ordered_ids_hash=digest([s["sample_id"] for s in samples]))
        save_json_report(result,out/f"{name}_timing.json")


if __name__=="__main__":
    main()
