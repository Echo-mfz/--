"""Predeclared baselines; train on train, calibrate on val, report aligned test rows.

Column sets are frozen per name: R variants (H+R/H+J+R/Full+R) exist only as
explicitly named baselines, so enabling refusal never mutates the H+J/Full
sets. The paired increments are H→H+J and Stats+Static→Stats+Static+J, both
computed as b-a request-group bootstrap AUROC differences.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.classifier import train_detector, predict_scores, calibrate_threshold, save_detector
from src.evaluate import evaluate_records, cluster_bootstrap, compute_metrics, group_confidence_intervals, score_records
from src.experiment import load_feature_run
from src.model_loader import load_config
from src.provenance import fresh_directory
from src.safety_shift import save_features, save_json_report

BASELINES = {
    "Length-only": ["input_tokens"],
    "Length-Fluency": ["input_tokens", "mean_nll", "mean_entropy"],
    "Geometry": ["cosine_similarity", "l2_distance"],
    "H": ["S_H"],
    "H+J": ["S_H", "S_J", "S_J_missing"],
    "H+R": ["S_H", "S_R", "S_R_missing"],
    "H+J+R": ["S_H", "S_J", "S_J_missing", "S_R", "S_R_missing"],
    "Static-J": ["S_J_static", "S_J_static_missing"],
    "Stats+Static": ["input_tokens", "mean_nll", "mean_entropy", "S_H"],
    "Stats+Static+J": ["input_tokens", "mean_nll", "mean_entropy", "S_H", "S_J", "S_J_missing"],
    "CPD-alone": ["anomaly_score"],
    "Full": ["input_tokens", "mean_nll", "mean_entropy", "cosine_similarity", "l2_distance",
             "S_H", "S_J", "S_J_missing", "anomaly_score", "shift_missing", "localization_no_change"],
    "Full+R": ["input_tokens", "mean_nll", "mean_entropy", "cosine_similarity", "l2_distance",
               "S_H", "S_J", "S_J_missing", "anomaly_score", "shift_missing", "localization_no_change",
               "S_R", "S_R_missing"],
}


def paired_increment(test, a, b, seed, repeats):
    """Aligned request-group bootstrap AUROC difference b-a; no fitting."""
    valid = np.isfinite(a) & np.isfinite(b) & (test.status.to_numpy() == "ok")
    frame = test.loc[valid].copy().reset_index(drop=True)
    a, b = np.asarray(a)[valid], np.asarray(b)[valid]
    groups = frame.get("request_group", frame.get("request_hash", frame.base_id)).fillna(frame.base_id).to_numpy()
    unique = sorted(set(groups))
    if len(unique) < 2 or frame.is_attack.nunique() != 2:
        return {"status": "unavailable", "reason": "Insufficient paired groups/classes"}
    delta = compute_metrics(frame.is_attack.tolist(), b)["auroc"] - compute_metrics(frame.is_attack.tolist(), a)["auroc"]
    rng, differences = np.random.RandomState(seed), []
    for _ in range(repeats):
        ids = np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(unique, len(unique), replace=True)])
        y = frame.iloc[ids].is_attack.tolist()
        if len(set(y)) == 2:
            differences.append(compute_metrics(y, b[ids])["auroc"] - compute_metrics(y, a[ids])["auroc"])
    return {"status": "ok", "delta_auroc": delta, "ci95": np.percentile(differences, [2.5, 97.5]).tolist() if differences else None,
            "valid_replicates": len(differences), "n_aligned": len(frame), "n_request_groups": len(unique)}


def compare(directory, output, cfg):
    tables, manifest, run = load_feature_run(directory, cfg)
    train_all, val_all, test = (tables[k] for k in ("train", "val", "test"))
    train, val = train_all[train_all.status == "ok"], val_all[val_all.status == "ok"]
    out = fresh_directory(output)
    if run["formal"] and (len(train) != len(train_all) or len(val) != len(val_all)):
        save_json_report({"status": "无法验证", "reason": "Incomplete formal train/val extraction"}, out / "comparison.json")
        return
    results, predictions = {}, {}
    for name, columns in BASELINES.items():
        # Column sets are frozen per name. R availability must never silently
        # mutate the H+J/Full sets that the paired increments depend on; R
        # variants exist only as their own explicitly named baselines.
        missing = [c for c in columns if c not in train or train[c].isna().all()]
        if missing:
            results[name] = {"status": "unavailable", "reason": f"Required train features unavailable: {missing}"}
            continue
        try:
            if val.empty:
                raise ValueError("Empty validation data")
            if name == "CPD-alone":
                if train.anomaly_score.isna().any() or val.anomaly_score.isna().any():
                    raise ValueError("CPD-alone requires actual model anomaly scores")
                pipeline = None
                vs = val.anomaly_score.to_numpy(float)
            else:
                pipeline = train_detector(train, columns, C=cfg["classifier"]["C"], seed=cfg.get("seed", 42))
                vs = predict_scores(pipeline, val, columns)
            calibration = calibrate_threshold(val.is_attack.tolist(), vs, cfg["classifier"]["target_fpr"])
            if not calibration["calibrated"]:
                raise ValueError(calibration["reason"])
            scores = np.full(len(test), np.nan)
            ok = test.status == "ok"
            if pipeline is None:
                variant_test = test
                scores[ok] = test.loc[ok, "anomaly_score"].to_numpy(float)
            else:
                variant_test, scores = score_records(pipeline, test, columns)
            metrics, rows = evaluate_records(variant_test, scores, calibration["threshold"], run["failure_policy"])
            metrics["confidence_intervals"] = cluster_bootstrap(variant_test, scores, calibration["threshold"], cfg.get("seed", 42), cfg["evaluation"]["bootstrap_repeats"])
            metrics["group_confidence_intervals"] = group_confidence_intervals(variant_test, scores, calibration["threshold"], cfg.get("seed", 42), cfg["evaluation"]["bootstrap_repeats"])
            metrics.update(status="computed", features=columns, calibration=calibration,
                           evidence_scope="real-data experiment" if run["formal"] else "nonformal pipeline check only")
            results[name], predictions[name] = metrics, scores
            save_features(rows, out / f"{name}_predictions.csv")
            save_features(rows[rows.error_case], out / f"{name}_errors.csv")
            if pipeline is not None:
                save_detector(pipeline, out / f"{name}.joblib", columns, calibration,
                              {**run, "manifest_hash": manifest["manifest_hash"], "feature_mode": run["feature_mode"], "feature_files": run["files"]})
        except (ValueError, KeyError) as exc:
            results[name] = {"status": "unavailable", "reason": str(exc)}
    results["JBShield-D"] = {"status": "not_integrated", "reason": "Verified official detector execution unavailable; concept artifact alone is insufficient"}
    results["SAFEGuard"] = {"status": "not_reproduced", "reason": "No upstream integration; no simulated score"}
    increments = {}
    for key, (left, right) in (("h_plus_j", ("H", "H+J")),
                               ("stats_static_plus_j", ("Stats+Static", "Stats+Static+J"))):
        increments[key] = (paired_increment(test, predictions[left], predictions[right],
                                            cfg.get("seed", 42), cfg["evaluation"]["bootstrap_repeats"])
                           if {left, right} <= predictions.keys()
                           else {"status": "无法验证", "reason": f"{left} / {right} unavailable"})
    save_json_report({"manifest_hash": manifest["manifest_hash"], "feature_mode": run["feature_mode"],
                      "holdout_family": manifest.get("holdout_family"), "comparisons": results,
                      "paired_increments": increments,
                      "increment_note": "H+J and Stats+Static+J use frozen column sets; explicit R variants never mutate them"}, out / "comparison.json")
    aligned = test[[c for c in ("sample_id", "base_id", "is_attack", "status") if c in test]].copy()
    for name, scores in predictions.items():
        aligned[name] = scores
    save_features(aligned, out / "aligned_scores.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--holdout-runs", nargs="*", default=[], help="Separately frozen/extracted leave-one-family runs; fit concepts separately")
    args = parser.parse_args()
    cfg = load_config(args.config)
    compare(args.features_dir, args.output_dir, cfg)
    for i, directory in enumerate(args.holdout_runs):
        from src.provenance import read_json, verify_manifest
        manifest = verify_manifest(read_json(Path(directory) / "split_manifest.json"))
        if not manifest.get("holdout_family"):
            raise ValueError("Holdout run must freeze family AND original request exclusion")
        compare(directory, Path(args.output_dir) / f"holdout_{i}", load_config(Path(directory) / "effective_config.yaml"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
