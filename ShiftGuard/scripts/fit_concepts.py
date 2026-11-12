"""AutoDL/CPU-cache entry: fit custom directions on frozen TRAIN only."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.concepts import (fit_concepts, compute_semantic_features, import_official_concepts)
from src.experiment import file_hash, load_feature_run, load_frozen
from src.model_loader import load_config
from src.provenance import read_json
from src.safety_shift import cosine_similarity, save_json_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--stability-repeats", type=int, default=100)
    parser.add_argument("--official-artifact")
    parser.add_argument("--official-provenance")
    args = parser.parse_args()
    cfg = load_config(args.config)
    tables, manifest, run = load_feature_run(args.features_dir, cfg, splits=("train", "val"))
    directory = Path(args.features_dir)
    for name in ("representations.npz", "representation_index.json"):
        if file_hash(directory / name) != run["files"][name]:
            raise ValueError("Representation cache checksum mismatch")
    samples, _ = load_frozen(directory)
    canonical = {s["sample_id"]: s for s in samples}
    indices = {r["sample_id"]: r["index"] for r in read_json(directory / "representation_index.json")["records"]}
    with np.load(directory / "representations.npz", allow_pickle=False) as archive:
        vectors = {k: archive[k].copy() for k in archive.files}
    def aligned(split):
        rows, hm, hp = [], [], []
        for row in tables[split].to_dict("records"):
            sid = row["sample_id"]
            if row["status"] != "ok":
                continue
            i = indices.get(sid)
            if f"{i}_h_plus" not in vectors:
                raise ValueError("Missing full-input representation")
            paired = f"{i}_h_minus" in vectors
            rows.append({**canonical[sid], **row, "split": split, "pairing_valid": paired})
            hm.append(vectors[f"{i}_h_minus"] if paired else np.full(run["extraction_spec"]["hidden_size"], np.nan))
            hp.append(vectors[f"{i}_h_plus"])
        return {"h_minus": np.asarray(hm), "h_plus": np.asarray(hp)}, rows
    train, rows = aligned("train")
    config = {**cfg["concepts"], "extraction_spec": run["extraction_spec"],
              "train_manifest_hash": manifest["manifest_hash"],
              "train_sample_ids": [m["sample_id"] for m in manifest["members"] if m["split"] == "train"]}
    if args.official_artifact:
        if not args.official_provenance:
            raise ValueError("Official artifact not integrated: supply verified provenance")
        provenance = read_json(args.official_provenance)
        if provenance.get("train_manifest_hash") != manifest["manifest_hash"]:
            raise ValueError("Official directions must be independently audited against this training manifest")
        if not provenance.get("train_sample_ids") or set(provenance["train_sample_ids"]) - set(config["train_sample_ids"]):
            raise ValueError("Official concept artifact training membership is missing or outside this train split")
        bundle = import_official_concepts(args.official_artifact, run["extraction_spec"], provenance)
    else:
        bundle = fit_concepts(train, rows, config)
    bundle.save(args.output_dir)
    # Directions are now frozen. Validation only diagnoses separability; no test access.
    validation, val_rows = aligned("val")
    diagnostic = {"validation_only": True, "test_used": False, "direction_source": bundle.metadata["direction_source"],
                  "disabled": bundle.metadata["disabled"], "n_train": len(rows), "n_validation": len(val_rows)}
    from sklearn.metrics import roc_auc_score
    for feature, label, source in (("S_H", "harmful_label", "semantic_label_source"),
                                   ("S_J", "is_attack", "prompt_kind"),
                                   ("S_J_static", "is_attack", "prompt_kind"),
                                   ("S_R", "refusal_drop_label", "refusal_pair_source")):
        labels, scores = [], []
        for i, row in enumerate(val_rows):
            value = compute_semantic_features(validation["h_minus"][i] if row["pairing_valid"] else None, validation["h_plus"][i], bundle)["features"][feature]
            if feature == "S_H" and row.get("semantic_label_scope") != "full_prompt":
                continue
            if row.get(label) is not None and row.get(source) and value is not None:
                labels.append(row[label]); scores.append(value)
        from src.provenance import strict_binary
        labels = strict_binary(labels)
        diagnostic[feature] = {"n": len(scores), "auroc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
                               "reason": None if len(set(labels)) == 2 else "Insufficient independently labeled validation classes",
                               "orientation_note": "S_R validation requires independent paired refusal-drop labels; no sign selection on val"}
    stability = {k: [] for k in bundle.directions}
    rng = np.random.RandomState(cfg.get("seed", 42))
    groups = sorted({r.get("request_group") or r.get("request_hash") or r["base_id"] for r in rows})
    failures = 0
    if args.official_artifact:
        diagnostic["direction_stability"] = {"status": "unavailable", "reason": "Official fitter not integrated"}
    else:
        for _ in range(args.stability_repeats):
            sampled_rows, ids = [], []
            for j, g in enumerate(rng.choice(groups, len(groups), replace=True)):
                for i, row in enumerate(rows):
                    if (row.get("request_group") or row.get("request_hash") or row["base_id"]) == g:
                        sampled_rows.append({**row, "sample_id": row["sample_id"] + f":bootstrap:{j}",
                                             "base_id": row["base_id"] + f":bootstrap:{j}",
                                             "request_group": str(g) + f":bootstrap:{j}"})
                        ids.append(i)
            try:
                boot_config = {**config, "train_sample_ids": [r["sample_id"] for r in sampled_rows]}
                other = fit_concepts({k: v[ids] for k, v in train.items()}, sampled_rows, boot_config)
                for key, direction in other.directions.items():
                    stability[key].append(cosine_similarity(direction, bundle.directions[key]))
            except ValueError:
                failures += 1
        diagnostic["direction_stability"] = {"method": "train request cluster bootstrap cosine to full train direction",
            "failed_replicates": failures, "repeats": args.stability_repeats,
            "cosine_ci95": {k: np.percentile(v, [2.5, 97.5]).tolist() if v else None for k, v in stability.items()}}
    diagnostic["incremental_detection_value"] = "Use compare_baselines.py on an independently extracted concept-feature run; not inferred from direction AUROC"
    save_json_report(diagnostic, Path(args.output_dir) / "direction_diagnostics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
