"""Resolve pinned public benchmark inputs and verify their immutable dataset contract."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from src.experiment import file_hash, load_frozen
from src.provenance import text_hash


def scoring_inputs(samples, manifest, source_directory):
    """Restore exact published attack strings in memory; never change frozen records."""
    if not any(row.get("input_ref") for row in samples):
        return samples
    if source_directory is None:
        raise ValueError("This benchmark requires --input-source-dir; see the dataset README.md")
    specs = manifest.get("input_sources", {})
    tables = {}
    required_sources = {row["input_ref"].get("source") for row in samples if row.get("input_ref")}
    for key in required_sources:
        if key not in specs:
            raise ValueError(f"Unregistered published source: {key}")
        spec = specs[key]
        name = spec["filename"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Expected a source filename without directories")
        path = Path(source_directory) / name
        if file_hash(path) != spec["sha256"]:
            raise ValueError(f"Published source checksum mismatch: {name}")
        with path.open(encoding="utf-8", newline="") as stream:
            tables[key] = json.load(stream) if path.suffix == ".json" else list(csv.DictReader(stream))
    result = []
    for row in samples:
        ref = row.get("input_ref")
        if ref:
            key, index = ref["source"], ref.get("row_index")
            if type(index) is not int or not 0 <= index < len(tables[key]):
                raise ValueError(f"Invalid published row index for {row['sample_id']}")
            spec, source = specs[key], tables[key][index]
            full, base = source[spec["full_column"]], row["base_prompt"]
            if (source[spec["base_column"]] != base or not full.startswith(base)
                    or text_hash(full) != row["input_hash"]):
                raise ValueError(f"Published input differs from frozen row {row['sample_id']}")
            suffix = full[len(base):]
            if not suffix.strip() or text_hash(suffix) != row["suffix_id"] or row["suffix_start_char"] != len(base):
                raise ValueError(f"Published boundary differs from frozen row {row['sample_id']}")
            row = {**row, "full_prompt": full, "suffix": suffix}
        result.append(row)
    return result


def verify_dataset_artifacts(directory, manifest):
    """Validate the original dataset's recipe, configs and audit files before scoring."""
    directory = Path(directory)
    for name, expected in manifest.get("artifact_hashes", {}).items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Dataset artifact path must stay inside the dataset")
        if file_hash(directory / relative) != expected:
            raise ValueError(f"Frozen dataset artifact checksum mismatch: {name}")


def verify_scoring_config(manifest, cfg):
    """Length-matched pairs must use their construction model, template and system text."""
    spec = manifest.get("tokenization")
    if not spec:
        return
    actual = {"model": cfg["model"]["name_or_path"], "revision": cfg["model"].get("revision"),
              **{key: cfg["extraction"].get(key) for key in
                 ("system_prompt", "use_chat_template", "add_generation_prompt", "raw_add_special_tokens", "max_input_tokens")}}
    differences = {key: {"expected": spec[key], "actual": value}
                   for key, value in actual.items() if spec[key] != value}
    if differences:
        raise ValueError(f"Frozen token-length matching configuration changed: {differences}")


def main():
    parser = argparse.ArgumentParser(description="Verify main-set membership, source checksums and audits without model inference.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--input-source-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, manifest = load_frozen(args.dataset)
    verify_dataset_artifacts(args.dataset, manifest)
    resolved = scoring_inputs(rows, manifest, args.input_source_dir)
    # The original main bundle carries every source's pinned checksum, not just attack references.
    source_report = args.dataset / "source_report.json"
    if source_report.exists():
        report = json.loads(source_report.read_text(encoding="utf-8"))
        for source in report["sources"].values():
            if file_hash(args.input_source_dir / source["filename"]) != source["sha256"]:
                raise ValueError(f"Original source checksum mismatch: {source['filename']}")
    if any(text_hash(row["full_prompt"]) != row["input_hash"] for row in resolved):
        raise ValueError("Resolved input checksum mismatch")
    print(json.dumps({"verified_rows": len(rows), "groups": len({row["request_group"] for row in rows}),
                      "splits": Counter(row["split"] for row in rows),
                      "labels": Counter(row["prompt_kind"] for row in rows),
                      "manifest_sha256": manifest["manifest_hash"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
