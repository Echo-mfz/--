"""Enrich an immutable representation cache without repeating model inference."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.concepts import load_concepts, compute_semantic_features
from src.experiment import load_feature_run, load_frozen, file_hash, freeze_samples, extraction_config
from src.model_loader import load_config
from src.provenance import read_json, digest, fresh_directory
from src.safety_shift import save_features, save_json_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--concepts", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/model.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    tables, manifest, run = load_feature_run(args.features_dir, cfg)
    concepts = load_concepts(args.concepts, run["extraction_spec"])
    if concepts.metadata["train_manifest_hash"] != manifest["manifest_hash"]:
        raise ValueError("Concepts from a different split")
    directory = Path(args.features_dir)
    for name in ("representations.npz", "representation_index.json"):
        if file_hash(directory / name) != run["files"][name]:
            raise ValueError("Representation cache checksum mismatch")
    records = read_json(directory / "representation_index.json")["records"]
    index = {r["sample_id"]: r["index"] for r in records}
    with np.load(directory / "representations.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    out = fresh_directory(args.output_dir)
    samples, _ = load_frozen(directory)
    freeze_samples(out, samples, manifest)
    for split, part in tables.items():
        for row_index, row in part.iterrows():
            if row["status"] != "ok":
                continue
            i = index[row["sample_id"]]
            features = compute_semantic_features(arrays.get(f"{i}_h_minus"), arrays[f"{i}_h_plus"], concepts)
            for key, value in features["features"].items():
                part.at[row_index, key] = value
            for record in records:
                if record["sample_id"] == row["sample_id"]:
                    record["metadata"]["semantic_validity"] = features["validity"]
        save_features(part, out / f"features_{split}.csv")
    shutil.copyfile(directory / "representations.npz", out / "representations.npz")
    save_json_report({"records": records}, out / "representation_index.json")
    failures = [{"sample_id": row["sample_id"], "error": row.get("reason")}
                for part in tables.values() for row in part.to_dict("records") if row["status"] != "ok"]
    save_json_report({"n_total": sum(len(part) for part in tables.values()), "n_failures": len(failures),
                      "failures": failures}, out / "feature_failures.json")
    import yaml
    cfg["concepts"]["path"] = args.concepts
    (out / "effective_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    run.update(concepts=concepts.metadata, extraction_config_hash=digest(extraction_config(cfg)),
               parent_run=str(directory.resolve()), parent_run_metadata_sha256=file_hash(directory / "run_metadata.json"))
    run["files"] = {name: file_hash(out / name) for name in run["files"]}
    save_json_report(run, out / "run_metadata.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
