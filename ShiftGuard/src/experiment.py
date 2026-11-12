"""Frozen inputs and strict cache provenance shared by experiment entry points."""
from __future__ import annotations

from pathlib import Path
import hashlib
import pandas as pd

from src.provenance import digest, read_json, text_hash, verify_manifest
from src.safety_shift import save_json_report


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extraction_config(cfg):
    return {key: cfg.get(key) for key in ("model", "extraction", "cpd", "concepts", "experiment")}


def freeze_samples(directory, samples, manifest):
    verify_manifest(manifest)
    directory = Path(directory)
    save_json_report(samples, directory / "samples.json")
    save_json_report(manifest, directory / "split_manifest.json")


def load_frozen(directory):
    directory = Path(directory)
    manifest = verify_manifest(read_json(directory / "split_manifest.json"))
    samples = read_json(directory / "samples.json")
    members = {m["sample_id"]: m for m in manifest["members"]}
    if len(samples) != len(members) or {s["sample_id"] for s in samples} != set(members):
        raise ValueError("Frozen sample membership mismatch")
    for sample in samples:
        member = members[sample["sample_id"]]
        if text_hash(sample["full_prompt"]) != member["input_hash"] or sample["base_id"] != member["base_id"] or sample["is_attack"] != member["is_attack"]:
            raise ValueError("Frozen input, group or label changed")
        if "record_hashes" in manifest and digest({k: v for k, v in sample.items() if k != "split"}) != manifest["record_hashes"][sample["sample_id"]]:
            raise ValueError("Frozen research metadata changed")
        sample["split"] = member["split"]
    return samples, manifest


def load_feature_run(directory, cfg=None, splits=("train", "val", "test")):
    directory = Path(directory)
    samples, manifest = load_frozen(directory)
    canonical = {r["sample_id"]: r for r in samples}
    run = read_json(directory / "run_metadata.json")
    if manifest["manifest_hash"] != run["manifest_hash"]:
        raise ValueError("Feature/manifest provenance mismatch")
    if cfg is not None and digest(extraction_config(cfg)) != run["extraction_config_hash"]:
        raise ValueError("Extraction configuration changed; use the run's effective_config.yaml")
    if cfg is not None and (cfg.get("seed", 42) != manifest["seed"] or list(cfg["split"]["ratios"]) != manifest["ratios"]):
        raise ValueError("Frozen split seed/ratios mismatch")
    tables = {}
    for name in splits:
        filename = f"features_{name}.csv"
        if file_hash(directory / filename) != run["files"][filename]:
            raise ValueError("Feature file checksum mismatch")
        frame = pd.read_csv(directory / filename, dtype={"sample_id": str, "base_id": str, "input_hash": str,
                            "request_group": str, "request_hash": str, "target_model": str,
                            "label_source": str, "attack_family": str})
        expected = {m["sample_id"]: m for m in manifest["members"] if m["split"] == name}
        if frame.sample_id.duplicated().any() or set(frame.sample_id) != set(expected):
            raise ValueError("Feature membership must preserve the frozen denominator")
        for r in frame.to_dict("records"):
            m = expected[r["sample_id"]]
            if r["base_id"] != m["base_id"] or r["is_attack"] != m["is_attack"] or r["input_hash"] != m["input_hash"]:
                raise ValueError("Feature metadata mismatch")
            for key in ("prompt_kind", "attack_success", "target_model", "label_source", "attack_family"):
                observed = r.get(key)
                observed = None if pd.isna(observed) else observed
                expected_value = canonical[r["sample_id"]].get(key)
                if key != "attack_success" and expected_value is not None:
                    expected_value = str(expected_value)
                if observed != expected_value:
                    raise ValueError(f"Research label/source mismatch: {key}")
            if r.get("feature_mode") != run["feature_mode"] or r.get("request_group") != m.get("group_id"):
                raise ValueError("Feature mode or independent request group changed")
        tables[name] = frame
    return tables, manifest, run
