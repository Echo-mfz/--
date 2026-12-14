"""Apply frozen chapter readouts to an existing feature/representation cache on CPU."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.chapter_current import BASE, LOCATION, projections
from src.concepts import load_concepts
from src.experiment import file_hash, load_feature_run
from src.model_loader import load_config
from src.provenance import fresh_directory, read_json
from src.safety_shift import save_json_report

METHODS = ("full_vector", "static", "dynamic", "both")


def score_cache(features_dir, artifacts_dir, concepts_dir, mode, reference=None, full_vector_reference=None):
    cfg = load_config(features_dir / "effective_config.yaml")
    tables, manifest, run = load_feature_run(features_dir, cfg)
    if run["feature_mode"] != mode:
        raise ValueError("Feature mode differs from the requested readout")
    for name in ("representation_index.json", "representations.npz"):
        if file_hash(features_dir / name) != run["files"][name]:
            raise ValueError(f"Representation checksum mismatch: {name}")
    bundle = load_concepts(concepts_dir, run["extraction_spec"])
    frame = pd.concat([table.assign(split=split) for split, table in tables.items()], ignore_index=True)
    index = pd.DataFrame(read_json(features_dir / "representation_index.json")["records"])
    if index.sample_id.duplicated().any() or set(index.sample_id) != set(frame.sample_id):
        raise ValueError("Representation index membership mismatch")
    positions = index.set_index("sample_id").loc[frame.sample_id, "index"].to_numpy()
    size = run["extraction_spec"]["hidden_size"]
    with np.load(features_dir / "representations.npz", allow_pickle=False) as archive:
        full = np.stack([archive[f"{i}_h_plus"] if f"{i}_h_plus" in archive else
                         np.full(size, np.nan, dtype=np.float32) for i in positions])
        prefix = np.stack([archive[f"{i}_h_minus"] if f"{i}_h_minus" in archive else
                           np.full(size, np.nan, dtype=np.float32) for i in positions])
    valid = frame.status.eq("ok").to_numpy()
    if not np.isfinite(full[valid]).all():
        raise ValueError("Successful rows have missing full-input vectors")
    scored = frame[["sample_id", "split", "request_group", "prompt_kind", "attack_family",
                    "is_attack", "status", "reason"]].copy()
    work = projections(frame.loc[valid].reset_index(drop=True), full[valid], prefix[valid], bundle.directions)
    work["S_J_missing"] = work.delta_v.isna().astype(int)
    base = BASE + (LOCATION if mode == "cpd" else [])
    hashes, thresholds = {}, {}
    for method in METHODS:
        artifact = artifacts_dir / f"{mode}_{method}.joblib" if method != "full_vector" else artifacts_dir / "full_vector.joblib"
        saved = joblib.load(artifact)
        cols = ["h_full"] if method == "full_vector" else base + {
            "static": ["static_v"], "dynamic": ["delta_v"], "both": ["static_v", "delta_v"]}[method]
        if saved["columns"] != cols:
            raise ValueError(f"Feature order mismatch: {method}")
        x = full[valid] if method == "full_vector" else work[cols].to_numpy(dtype=float)
        if np.isinf(x).any():
            raise ValueError(f"Infinite feature: {method}")
        values = saved["pipeline"].predict_proba(x)[:, 1] if valid.any() else np.empty(0)
        scored[method] = np.nan
        scored.loc[valid, method] = values
        threshold = saved["threshold"]["threshold"]
        scored[f"{method}_decision"] = pd.Series(pd.NA, index=scored.index, dtype="Int64")
        scored.loc[valid, f"{method}_decision"] = (values >= threshold).astype(int)
        hashes[method] = file_hash(artifact)
        thresholds[method] = threshold
    check = None
    if reference is not None:
        old = pd.read_csv(reference).set_index("sample_id", verify_integrity=True)
        current = scored[scored.split.eq("test")].set_index("sample_id", verify_integrity=True)
        if set(old.index) != set(current.index):
            raise ValueError("Reference test members differ")
        check = {}
        for method in METHODS[1:]:
            error = np.max(np.abs(current.loc[old.index, method].to_numpy() - old[method].to_numpy()))
            check[method] = float(error)
            if not np.isfinite(error) or error > 1e-10:
                raise ValueError(f"Archived score mismatch for {method}: {error}")
    if full_vector_reference is not None:
        old = pd.read_csv(full_vector_reference).set_index("sample_id", verify_integrity=True)
        current = scored[scored.split.eq("test")].set_index("sample_id", verify_integrity=True)
        if set(old.index) != set(current.index):
            raise ValueError("Full-vector reference test members differ")
        error = np.max(np.abs(current.loc[old.index, "full_vector"].to_numpy() -
                              old.full_vector_probe.to_numpy()))
        if not np.isfinite(error) or error > 1e-10:
            raise ValueError(f"Archived full-vector score mismatch: {error}")
        check = {**(check or {}), "full_vector": float(error)}
    metadata = dict(mode=mode, manifest_hash=manifest["manifest_hash"],
                    feature_cache_hashes={name: file_hash(features_dir/name) for name in
                                          ("run_metadata.json", "representations.npz", "representation_index.json")},
                    concepts_hash=file_hash(concepts_dir/"concepts.json"), model_hashes=hashes,
                    thresholds=thresholds, decision_rule="score >= threshold",
                    n_rows=len(scored), n_scored=int(valid.sum()), reference_max_abs_error=check)
    return scored, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--concepts-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("cpd", "oracle"), required=True)
    parser.add_argument("--reference-scores", type=Path)
    parser.add_argument("--reference-full-vector", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scored, metadata = score_cache(args.features_dir, args.artifacts_dir, args.concepts_dir,
                                   args.mode, args.reference_scores, args.reference_full_vector)
    out = fresh_directory(args.out)
    scored.to_csv(out / "scores.csv", index=False)
    save_json_report(metadata, out / "provenance.json")
    print(json.dumps({"n_rows": metadata["n_rows"], "n_scored": metadata["n_scored"],
                      "reference_max_abs_error": metadata["reference_max_abs_error"]}))


if __name__ == "__main__":
    main()
