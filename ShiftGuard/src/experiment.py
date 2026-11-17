"""Frozen inputs and strict cache provenance shared by experiment entry points."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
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
    members = {m["sample_id"]: m for m in manifest["members"]}
    if len(samples) != len(members) or {row["sample_id"] for row in samples} != set(members):
        raise ValueError("Samples to freeze must match every manifest member exactly once")
    for row in samples:
        if row.get("split", members[row["sample_id"]]["split"]) != members[row["sample_id"]]["split"]:
            raise ValueError("Refusing to freeze a sample in a different split")
        if row.get("input_ref") and ("full_prompt" in row or "suffix" in row):
            raise ValueError("Referenced inputs must be frozen before source resolution")
    if manifest.get("sample_storage") == "split_jsonl_v1":
        membership = {sid: member["split"] for sid, member in members.items()}
        for split in ("train", "val", "test"):
            with (directory / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
                for row in samples:
                    if membership[row["sample_id"]] == split:
                        stream.write(json.dumps({**row, "split": split}, ensure_ascii=False, allow_nan=False) + "\n")
    else:
        save_json_report(samples, directory / "samples.json")
    save_json_report(manifest, directory / "split_manifest.json")


def load_frozen(directory):
    directory = Path(directory)
    manifest = verify_manifest(read_json(directory / "split_manifest.json"))
    if manifest.get("sample_storage") == "split_jsonl_v1":
        samples = []
        for split in ("train", "val", "test"):
            with (directory / f"{split}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row.get("split") != split:
                        raise ValueError("Sample moved across split files")
                    samples.append(row)
    else:
        samples = read_json(directory / "samples.json")
    members = {m["sample_id"]: m for m in manifest["members"]}
    if len(samples) != len(members) or {s["sample_id"] for s in samples} != set(members):
        raise ValueError("Frozen sample membership mismatch")
    for sample in samples:
        member = members[sample["sample_id"]]
        if manifest.get("sample_storage") == "split_jsonl_v1" and sample["split"] != member["split"]:
            raise ValueError("Stored split disagrees with frozen membership")
        observed_hash = (sample["input_hash"] if sample.get("input_ref") and manifest.get("sample_storage") == "split_jsonl_v1"
                         else text_hash(sample["full_prompt"]))
        if observed_hash != member["input_hash"] or sample["base_id"] != member["base_id"] or sample["is_attack"] != member["is_attack"]:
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
