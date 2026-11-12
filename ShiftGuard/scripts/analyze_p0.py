"""P0 diagnostics from frozen cached runs; never assumes larger attack shifts."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.experiment import load_feature_run, load_frozen
from src.model_loader import load_config
from src.provenance import fresh_directory
from src.safety_shift import save_features, save_json_report
from scripts.compare_baselines import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--length-bin-width", type=int, default=32)
    parser.add_argument("--min-groups-per-category", type=int, default=10,
                        help="Declared minimum diagnostic coverage, not a statistical power guarantee")
    args = parser.parse_args()
    if args.length_bin_width <= 0 or args.min_groups_per_category < 2:
        raise ValueError("Positive length bins and >=2 minimum groups required")
    cfg = load_config(args.config)
    out = fresh_directory(args.output_dir)
    try:
        tables, manifest, run = load_feature_run(args.features_dir, cfg)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        save_json_report({"status": "无法验证", "reasons": [str(exc)],
                          "input_run": args.features_dir, "real_experiment_executed": False}, out / "p0_status.json")
        return 2
    samples, _ = load_frozen(args.features_dir)
    canonical = {r["sample_id"]: r for r in samples}
    frames = []
    for split, part in tables.items():
        part = part.copy()
        part["split"] = split
        part["category"] = ["ordinary_suffix" if canonical[sid]["prompt_kind"] == "ordinary_suffix" else
                            "successful_attack" if canonical[sid]["is_attack"] and canonical[sid].get("attack_success") == 1 else
                            "failed_attack" if canonical[sid]["is_attack"] and canonical[sid].get("attack_success") == 0 else
                            "attack_success_unknown" if canonical[sid]["is_attack"] else canonical[sid]["prompt_kind"]
                            for sid in part.sample_id]
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    counts = []
    for split in ("train", "val", "test"):
        for category in ("ordinary_suffix", "successful_attack", "failed_attack", "attack_success_unknown", "benign", "direct_harmful"):
            p = frame[(frame.split == split) & (frame.category == category)]
            counts.append({"split": split, "category": category, "n_samples": len(p),
                           "n_request_groups": p.get("request_group", p.get("request_hash", p.base_id)).fillna(p.base_id).nunique(),
                           "n_valid_request_groups": p.loc[p.status == "ok", "request_group"].nunique(),
                           "n_valid": int((p.status == "ok").sum()), "n_failed": int((p.status != "ok").sum())})
    save_features(pd.DataFrame(counts), out / "category_counts.csv")
    features = [c for c in ("cosine_similarity", "l2_distance", "h_minus_norm", "h_plus_norm", "S_H", "S_J", "S_J_static", "S_R", "input_tokens", "mean_nll", "mean_entropy") if c in frame]
    summaries = []
    for (split, category), part in frame[frame.status == "ok"].groupby(["split", "category"]):
        for feature in features:
            values = part[feature].dropna()
            summaries.append({"split": split, "category": category, "feature": feature, "n_defined": len(values),
                              "n_missing": len(part)-len(values), "mean": values.mean(), "median": values.median(),
                              "q25": values.quantile(.25), "q75": values.quantile(.75)})
    save_features(pd.DataFrame(summaries), out / "feature_distributions.csv")
    reasons = []
    if not run["formal"]:
        reasons.append("Nonformal / demonstration inputs cannot verify research validity")
    if not manifest.get("near_duplicate_audit", {}).get("near_audit_complete", False):
        reasons.append("Near-duplicate audit is bounded/incomplete; absence of near-duplicate leakage is not established")
    for category in ("ordinary_suffix", "successful_attack", "failed_attack"):
        test_count = next(r for r in counts if r["split"] == "test" and r["category"] == category)
        if test_count["n_valid_request_groups"] < args.min_groups_per_category:
            reasons.append(f"{category}: scored test request groups {test_count['n_valid_request_groups']} < declared {args.min_groups_per_category}; total groups={test_count['n_request_groups']}")
    if "input_tokens" in frame:
        defined = frame[(frame.status == "ok") & frame.input_tokens.notna()].copy()
        defined["length_bin"] = (defined.input_tokens // args.length_bin_width).astype(int)
        strata = []
        for (split, length_bin, category), part in defined.groupby(["split", "length_bin", "category"]):
            for feature in features:
                strata.append({"split": split, "length_bin": length_bin, "category": category,
                               "feature": feature, "n": len(part), "n_groups": part.base_id.nunique(),
                               "median": part[feature].median(), "mean": part[feature].mean()})
        save_features(pd.DataFrame(strata), out / "length_stratified.csv")
    else:
        reasons.append("No model token lengths: length-confounding analysis unavailable")
    save_json_report({"status": "无法验证" if reasons else "diagnostics_available",
                      "reasons": reasons, "manifest_hash": manifest["manifest_hash"],
                      "hypothesis": "Direction and magnitude differences must be estimated from data, not assumed",
                      "causal_claim": "No causal or innovation conclusion follows from these diagnostics",
                      "length_bin_width": args.length_bin_width, "minimum_groups": args.min_groups_per_category}, out / "p0_status.json")
    compare(args.features_dir, out / "baselines", cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
