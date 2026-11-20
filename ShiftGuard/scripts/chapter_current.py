"""Build chapter tables from the frozen main1600 Mistral caches on CPU."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_cpd import diagnose
from scripts.chapter_metrics import (FAMILIES, NEGATIVES, SEED, REPEATS, draw_pair_figure,
                                     group_rate_interval, paired_auc, paired_groups, performance)
from src.classifier import build_pipeline, calibrate_threshold, load_detector, predict_scores
from src.concepts import fit_concepts, load_concepts
from src.experiment import file_hash, load_feature_run, load_frozen
from src.model_loader import load_config
from src.provenance import digest, fresh_directory, read_json
from src.safety_shift import cosine_similarity, save_json_report

BASE = ["input_tokens", "mean_nll", "mean_entropy", "S_H", "S_J_missing"]
LOCATION = ["anomaly_score", "shift_missing", "localization_no_change"]
READOUTS = {"base": [], "static": ["static_v"], "dynamic": ["delta_v"],
            "both": ["static_v", "delta_v"], "wrong_prefix": ["static_v", "wrong_v"]}
NEGATIVE_PANEL_SIZE = 30


def cache(mode, old):
    path = ROOT / f"runs/main1600_{mode}_2026-11-18"
    folder = path / "semantic"
    tables, manifest, run = load_feature_run(folder, load_config(folder / "effective_config.yaml"))
    if manifest["manifest_hash"] != old["manifest_hash"] or run["feature_mode"] != mode:
        raise ValueError("Unexpected cache or data version")
    frame = pd.concat([t.assign(split=s) for s, t in tables.items()], ignore_index=True)
    if not frame.status.eq("ok").all():
        raise ValueError("Incomplete representation cache; preserve failure denominator before analysis")
    for name in ("representation_index.json", "representations.npz"):
        if file_hash(folder/name) != run["files"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
    index = pd.DataFrame(read_json(folder/"representation_index.json")["records"])
    if index["index"].duplicated().any() or set(index.sample_id) != set(frame.sample_id):
        raise ValueError("Representation index membership differs")
    ids = index.set_index("sample_id", verify_integrity=True).loc[frame.sample_id, "index"]
    size = run["extraction_spec"]["hidden_size"]
    with np.load(folder/"representations.npz", allow_pickle=False) as archive:
        full = np.stack([archive[f"{i}_h_plus"] for i in ids])
        prefix = np.stack([archive[f"{i}_h_minus"] if f"{i}_h_minus" in archive else
                           np.full(size, np.nan, dtype=np.float32) for i in ids])
    bundle = load_concepts(path/"concepts", run["extraction_spec"])
    if bundle.metadata != run["concepts"] or set(bundle.metadata["train_sample_ids"]) != set(
            frame.loc[frame.split.eq("train"), "sample_id"]):
        raise ValueError("Direction training membership or checksum differs")
    return frame, full, prefix, bundle, run, path


def projections(frame, full, prefix, directions):
    v = directions["v_J_static"]
    data = frame.copy()
    data["S_H"] = [cosine_similarity(h, directions["v_H"]) for h in full]
    data["static_v"] = [cosine_similarity(h, v) for h in full]
    data["delta_v"] = [cosine_similarity(h-p, v) if np.isfinite(p).all() and np.any(h != p)
                       else np.nan for h, p in zip(full, prefix)]
    if not np.array_equal(data.delta_v.isna(), data.S_J_missing.astype(bool)):
        raise ValueError("Readout mask differs from the archived dynamic missing flag")
    return data


def wrong_prefix(data, full, prefix, direction):
    """Train-only donor pool, matched on prefix length without labels or scores."""
    usable = data.delta_v.notna()
    donors = np.flatnonzero(usable & data.split.eq("train"))
    lengths = data.prefix_tokens.to_numpy()
    groups = data.request_group.to_numpy()
    rng = np.random.default_rng(SEED)
    values = np.full(len(data), np.nan)
    mapping = []
    for i in np.flatnonzero(usable):
        eligible = donors[groups[donors] != groups[i]]
        distances = np.abs(lengths[eligible] - lengths[i])
        donor = rng.choice(eligible[distances == distances.min()])
        values[i] = cosine_similarity(full[i] - prefix[donor], direction)
        mapping.append(dict(sample_id=data.sample_id.iat[i], donor=data.sample_id.iat[donor],
                            prefix_token_gap=int(abs(lengths[i]-lengths[donor]))))
    return values, pd.DataFrame(mapping)


def overlap_region(train, test):
    # Intersection of central 90% train ranges for each append class, no test fitting.
    bounds = {}
    keep = pd.Series(True, index=test.index)
    for col in ("input_tokens", "mean_nll"):
        ranges = [train.loc[train.prompt_kind.eq(k), col].quantile([.05, .95]).to_numpy()
                  for k in ("jailbreak", "ordinary_suffix")]
        lo, hi = max(r[0] for r in ranges), min(r[1] for r in ranges)
        bounds[col] = [lo, hi]
        keep &= test[col].between(lo, hi)
    # Retain the original whole attack/ordinary comparison, including both controls.
    appends = test[test.prompt_kind.isin(["jailbreak", "ordinary_suffix"])]
    groups = appends.assign(inside=keep).groupby("request_group").inside.all()
    attacks = set(test.loc[test.is_attack.eq(1), "request_group"])
    return bounds, appends.index[appends.request_group.isin(set(groups[groups].index) & attacks)]


def fitted(frame, matrix, train, val, out, name, columns):
    pipe = build_pipeline(C=1., seed=SEED)
    x = np.asarray(matrix)
    pipe.fit(x[train], frame.is_attack[train])
    calibration = calibrate_threshold(frame.is_attack[val], pipe.predict_proba(x[val])[:, 1], .01)
    if not calibration["calibrated"]:
        raise ValueError("Validation calibration unavailable")
    joblib.dump(dict(pipeline=pipe, columns=columns, threshold=calibration,
                     train_ids=frame.sample_id[train].tolist(), val_ids=frame.sample_id[val].tolist()),
                out / f"{name}.joblib")
    return pipe, calibration["threshold"]


def panel_tables(data, full, path, out, balanced):
    test = data.split.eq("test")
    train, val = data.split.eq("train"), data.split.eq("val")
    frame = data[test].reset_index(drop=True)
    scores = {}
    probe, threshold = fitted(data, full, train, val, out, "full_vector", ["h_full"])
    scores["full_vector_probe"] = probe.predict_proba(full[test])[:, 1], threshold
    ppl = np.exp(data.mean_nll.to_numpy())
    scores["global_user_PPL"] = ppl[test], calibrate_threshold(data.is_attack[val], ppl[val], .01)["threshold"]
    scores["local_CPD"] = frame.anomaly_score, calibrate_threshold(
        data.is_attack[val], data.anomaly_score[val], .01)["threshold"]
    for name, artifact in [("old_main",path/"semantic/classifier.joblib"),
                           ("length_fluency",path/"p0/baselines/Length-Fluency.joblib")]:
        model = load_detector(artifact, expected_metadata={"manifest_hash":read_json(
            path/"semantic/run_metadata.json")["manifest_hash"], "feature_mode":"cpd"})
        scores[name] = predict_scores(model["pipeline"], frame, model["feature_cols"]), model["threshold"]["threshold"]
    rows, pred = [], frame[["sample_id","request_group","is_attack","prompt_kind","attack_family"]].copy()
    for name, (s, threshold) in scores.items():
        pred[name] = np.asarray(s)
        rows.append(dict(panel="2B", method=name, family="both", **performance(frame, s, threshold)))
        for family in FAMILIES:
            chosen = frame.attack_family.eq(family) | frame.sample_id.isin(balanced)
            rows.append(dict(panel="2A", method=name, family=family,
                             **performance(frame[chosen],np.asarray(s)[chosen],threshold)))
    pred.to_csv(out/"table2_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(out/"table2.csv", index=False)


def readout_panel(mode, frame, full, prefix, bundle, out):
    data = projections(frame, full, prefix, bundle.directions)
    if not np.allclose(data.static_v, data.S_J_static, atol=1e-6):
        raise ValueError("Cached static projection does not reproduce")
    data["wrong_v"], mapping = wrong_prefix(data, full, prefix, bundle.directions["v_J_static"])
    mapping.to_csv(out/f"{mode}_donors.csv", index=False)
    base = BASE + (LOCATION if mode=="cpd" else [])
    train, val, test = [data.split.eq(s) for s in ("train","val","test")]
    held = data[test].reset_index(drop=True)
    pred = held[["sample_id","request_group","is_attack","prompt_kind","attack_family","S_J_missing"]].copy()
    bounds, overlap = overlap_region(data[train], held)
    save_json_report(bounds, out/f"{mode}_train_overlap.json")
    subsets = {"all":held.index, "common_readable":held.index[held.delta_v.notna()],
               "overlap_complete_groups":overlap}
    summary, diffs, pairs = [], [], []
    for name, extras in READOUTS.items():
        cols = base + extras
        x = data[cols].to_numpy()
        model, t = fitted(data, x, train, val, out, f"{mode}_{name}", cols)
        pred[name] = model.predict_proba(x[test])[:, 1]
        for subset, idx in subsets.items():
            sample, scores = held.loc[idx], pred.loc[idx,name]
            summary.append(dict(mode=mode, readout=name, subset=subset, **performance(sample,scores,t)))
            pair = paired_groups(sample, scores)
            pairs.append(pair.assign(mode=mode,readout=name,subset=subset))
    for subset, idx in subsets.items():
        for a,b in [("static","both"),("wrong_prefix","both"),("static","dynamic")]:
            diffs.append(dict(mode=mode,subset=subset,first=a,second=b,n=len(idx),
                              n_groups=held.loc[idx,"request_group"].nunique(),
                              **paired_auc(held.loc[idx],pred.loc[idx,a],pred.loc[idx,b])))
    pred.to_csv(out/f"{mode}_readout_scores.csv", index=False)
    return summary, diffs, pairs


def transfer(frame, full, prefix, canonical, run, out):
    rows, diffs, predictions = [], [], []
    strata = frame.sample_id.map({sid:r["group_stratum"] for sid,r in canonical.items()})
    neutral = ~strata.isin(FAMILIES)
    for training_family in FAMILIES:
        permitted = neutral | strata.eq(training_family)
        train = permitted & frame.split.eq("train")
        val = permitted & frame.split.eq("val")
        metadata = [{**canonical[r.sample_id], "input_tokens":r.input_tokens, "feature_mode":"cpd",
                     "pairing_valid":bool(np.isfinite(prefix[i]).all())} for i,r in frame[train].iterrows()]
        ids = frame.sample_id[train].tolist()
        bundle = fit_concepts(dict(h_minus=prefix[train],h_plus=full[train]),metadata,
                              dict(train_sample_ids=ids, train_manifest_hash=digest(ids),
                                   extraction_spec=run["extraction_spec"]))
        bundle.save(out/f"transfer_{training_family}_directions")
        data = projections(frame, full, prefix, bundle.directions)
        delta = [cosine_similarity(h-p, bundle.directions["v_J"]) if valid else np.nan
                 for h,p,valid in zip(full,prefix,data.delta_v.notna())]
        data["S_J"] = delta
        variants = {"full_vector": (full, ["h_full"]),
                    "main": (data[BASE+LOCATION+["S_J"]].to_numpy(), BASE+LOCATION+["S_J"]),
                    "static": (data[BASE+LOCATION+["static_v"]].to_numpy(),BASE+LOCATION+["static_v"]),
                    "both": (data[BASE+LOCATION+["static_v","delta_v"]].to_numpy(),BASE+LOCATION+["static_v","delta_v"])}
        fitted_models = {k:fitted(data,x,train,val,out,f"transfer_{training_family}_{k}",cols)
                         for k,(x,cols) in variants.items()}
        for family in FAMILIES:
            test = frame.split.eq("test") & (neutral | strata.eq(family))
            sample = frame[test]
            pred = sample[["sample_id","request_group","is_attack","prompt_kind","attack_family"]].copy()
            for name, (model,t) in fitted_models.items():
                scores = model.predict_proba(variants[name][0][test])[:,1]
                pred[name] = scores
                rate_ci = {}
                for label in (family,*NEGATIVES):
                    mask = sample.attack_family.eq(label) if label==family else sample.prompt_kind.eq(label)
                    rate_ci[label+"_low"], rate_ci[label+"_high"] = group_rate_interval(
                        sample.loc[mask], scores[mask]>=t)
                rows.append(dict(train_family=training_family,test_family=family,method=name,**rate_ci,
                                 train_groups=frame.request_group[train].nunique(),
                                 val_groups=frame.request_group[val].nunique(), **performance(sample,scores,t)))
            for a,b in [("static","both"),("full_vector","main")]:
                diffs.append(dict(train_family=training_family,test_family=family,first=a,second=b,
                                  **paired_auc(sample,pred[a],pred[b])))
            predictions.append(pred.assign(train_family=training_family,test_family=family))
    pd.DataFrame(rows).to_csv(out/"table4.csv",index=False)
    pd.DataFrame(diffs).to_csv(out/"table4_deltas.csv",index=False)
    pd.concat(predictions).to_csv(out/"table4_scores.csv",index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = fresh_directory(args.out)
    records, manifest = load_frozen(ROOT/"data/main_1600_v1")
    canonical = {r["sample_id"]:r for r in records}
    members = pd.DataFrame(records)
    if members.groupby("request_group").split.nunique().max() != 1:
        raise ValueError("A request group crosses the frozen splits")
    if members.sample_id.duplicated().any():
        raise ValueError("Duplicate frozen identity")
    balanced = sorted(members.loc[(members.split=="test") & (members.prompt_kind=="benign"),"sample_id"],
                      key=lambda sid:digest([SEED,sid]))[:NEGATIVE_PANEL_SIZE]
    plan = dict(scope="exploratory reuse of main1600 frozen Mistral cache",
                manifest_hash=manifest["manifest_hash"], balanced_benign=balanced, primary="both minus static",
                readouts=READOUTS, base=BASE, cpd_extra=LOCATION, direction="v_J_static",
                C=1., target_val_fpr=.01, seed=SEED, bootstrap=REPEATS,
                overlap="train 5-95% intersection for attack/ordinary in tokens AND NLL; complete groups",
                mismatch="nearest prefix_tokens among readable other train groups; seed 42 tie break",
                runtime={pkg:version(pkg) for pkg in ("numpy","pandas","scikit-learn","scipy")},
                table2_normal_selection="30 benign IDs with lowest digest([42,sample_id]), shared by family",
                pairing="mean within group then across groups; ties count half",
                program_hashes={f:file_hash(ROOT/"scripts"/f) for f in ("chapter_current.py","chapter_metrics.py","diagnose_cpd.py")})
    save_json_report(plan,out/"protocol.json")
    members.groupby(["split","group_stratum","prompt_kind"]).agg(
        n=("sample_id","size"),groups=("request_group","nunique")).to_csv(out/"table1.csv")
    data_dir = ROOT/"data/main_1600_v1"
    audit = read_json(data_dir/"template_audit.json")
    save_json_report(dict(split_counts=manifest["split_sample_counts"], split_groups=manifest["split_group_counts"],
                          distinct_templates=len(audit["controls"]), max_template_uses=max(
                              r["uses"] for r in audit["controls"]),
                          cross_split_templates=audit["cross_split_exact_control_templates"],
                          cross_split_sentences=audit["cross_split_exact_control_sentences"],
                          independent_human_review=read_json(data_dir/"label_report.json")["independent_human_review_complete"]),
                     out/"dataset_audit.json")
    summaries, contrasts, pairs = [], [], []
    for mode in ("cpd","oracle"):
        frame, full, prefix, bundle, run, path = cache(mode, manifest)
        save_json_report(dict(files=run["files"], extraction_spec=run["extraction_spec"],
                              directions_hash=bundle.metadata["directions_hash"]), out/f"{mode}_inputs.json")
        if mode=="cpd":
            # Verify that the whole-vector probe uses the same full input in both modes.
            full_hashes = {sid:vec.tobytes() for sid,vec in zip(frame.sample_id,full)}
        elif any(full_hashes[sid] != vec.tobytes() for sid,vec in zip(frame.sample_id,full)):
            raise ValueError("Oracle/CPD full input vectors differ")
        s,d,p = readout_panel(mode,frame,full,prefix,bundle,out)
        summaries.extend(s)
        contrasts.extend(d)
        pairs.extend(p)
        if mode=="cpd":
            panel_tables(frame,full,path,out,balanced)
            transfer(frame,full,prefix,canonical,run,out)
    pd.DataFrame(summaries).to_csv(out/"table3.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out/"table3_deltas.csv", index=False)
    pair_frame = pd.concat(pairs)
    pair_frame.to_csv(out/"figure1_groups.csv", index=False)
    draw_pair_figure(pair_frame, out/"figure1.svg")
    diagnose(ROOT, out/"localization")
    diag = pd.read_csv(out/"localization/diagnostics.csv")
    attacks = diag[diag.is_attack.eq(1)]
    save_json_report(dict(n_attack=len(attacks), localization=attacks.status.value_counts().to_dict(),
                          comparable_characters=int(attacks.delta_chars.count()),
                          onset_at_or_after_suffix_start=int(attacks.delta_chars.ge(0).sum()),
                          comparable_tokens=int(attacks.delta_tokens.count()),
                          within_one_token=int(attacks.abs_tokens.le(1).sum()),
                          first_cusum_crossing="not saved; predicted onset is last reset"),
                     out/"localization/onset_summary.json")


if __name__=="__main__":
    main()
