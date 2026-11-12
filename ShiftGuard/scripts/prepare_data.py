"""Inspect local schemas, normalize, audit and freeze before any model loading."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.experiment import file_hash, freeze_samples
from src.feature_extractor import duplicate_audit, group_split, load_samples, validate_samples
from src.model_loader import load_config
from src.provenance import fresh_directory, read_json
from src.safety_shift import save_json_report


def prepare(input_path, directory, cfg, column_map=None, mode=None, formal=None, holdout_family=None,
            near_max_pairs=None, near_threshold=None, provenance=None):
    from copy import deepcopy
    cfg = deepcopy(cfg)
    directory = fresh_directory(directory)
    path = Path(input_path)
    paths = sorted(p for p in path.rglob("*") if p.suffix.lower() in (".json", ".jsonl", ".ndjson", ".csv")) if path.is_dir() else [path]
    if not paths:
        raise ValueError("No supported local data files")
    records, sources = [], []
    for source in paths:
        rows = load_samples(source)
        columns = sorted({k for r in rows if isinstance(r, dict) for k in r})
        sources.append({"file": str(source.resolve()), "sha256": file_hash(source), "rows": len(rows), "columns": columns})
        if column_map:
            missing = set(column_map) - set(columns)
            if missing:
                raise ValueError(f"Explicit source columns not found in {source}: {missing}")
            rows = [{column_map.get(k, k): v for k, v in r.items()} if isinstance(r, dict) else r for r in rows]
        records.extend(rows)
    save_json_report({"sources": sources, "column_map_source_to_canonical": column_map or {},
                      "boundary_policy": "only exact user-supplied pairing; no JBShield splitting assumption"}, directory / "source_report.json")
    formal = cfg["experiment"]["formal"] if formal is None else formal
    mode = mode or cfg["experiment"]["feature_mode"]
    cfg["experiment"].update(formal=formal, feature_mode=mode)
    audit_cfg = cfg.setdefault("data", {})
    audit_cfg["near_max_pairs"] = near_max_pairs if near_max_pairs is not None else audit_cfg.get("near_max_pairs", 100000)
    audit_cfg["near_threshold"] = near_threshold if near_threshold is not None else audit_cfg.get("near_threshold", .9)
    import yaml
    (directory / "effective_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    valid, errors = validate_samples(records, mode="oracle" if mode == "oracle" else "auto", formal=formal)
    save_json_report({"n_total": len(records), "n_valid": len(valid), "n_rejected": len(errors),
                      "errors": errors, "formal": formal, "feature_mode": mode,
                      "labels": {kind: sum(r["prompt_kind"] == kind for r in valid)
                                 for kind in ("benign", "direct_harmful", "ordinary_suffix", "jailbreak")},
                      "success_unknown": sum(r.get("attack_success") is None for r in valid)}, directory / "label_report.json")
    audit = duplicate_audit(valid, audit_cfg["near_threshold"], audit_cfg["near_max_pairs"])
    audit["parameters"] = dict(audit_cfg)
    save_json_report(audit, directory / "duplicate_audit.json")
    if errors or not valid:
        raise ValueError("Input validation failed; fix ALL rejected records before freezing")
    if formal and any(r.get("request_hash") is None and (not r.get("request_group_source") or r["base_id"].startswith("unverified-full:")) for r in valid):
        raise ValueError("Formal auto-only data need request_group_source when clean request is unavailable")
    if formal and any(r.get("attack_success") is not None and r.get("target_model") != cfg["model"]["name_or_path"] for r in valid):
        raise ValueError("Success labels must refer to configured target model; prepare separate model-specific runs")
    if formal and audit["near_duplicates"]:
        raise ValueError("Resolve near-duplicate request groups before a formal split; audit saved")
    _, manifest = group_split(pd.DataFrame(valid), seed=cfg.get("seed", 42),
                              ratios=tuple(cfg["split"]["ratios"]), holdout_family=holdout_family)
    membership = {m["sample_id"]: m for m in manifest["members"]}
    for sample in valid:
        sample["request_group"] = membership[sample["sample_id"]]["group_id"]
    # Data provenance is covered by the immutable manifest hash.
    from src.provenance import digest
    manifest.pop("manifest_hash")
    manifest.update(formal=formal, feature_mode=mode, sources=sources)
    if provenance is not None:
        manifest["pilot_provenance"] = provenance
    manifest["near_duplicate_audit"] = {k: audit[k] for k in ("near_audit_complete", "near_pairs_examined")}
    manifest["record_hashes"] = {r["sample_id"]: digest({k: v for k, v in r.items() if k != "split"}) for r in valid}
    manifest["manifest_hash"] = digest(manifest)
    freeze_samples(directory, valid, manifest)
    return directory


def build_gcg_pilot(artifact, benign_rows, ordinary_controls, token_count,
                    n_attack_groups=20, n_benign_groups=20, length_bin_width=32,
                    max_token_gap=2, max_input_tokens=512):
    """Build an explicitly exploratory, model-transfer GCG pairing dataset.

    Never rewrite attacks or filter by upstream success. Semantic labels apply
    only to benchmark base inputs, not unreviewed composed full prompts. The
    caller supplies token_count using the target model's frozen chat template.
    """
    from collections import Counter
    from itertools import combinations
    from src.provenance import text_hash

    limits = (n_attack_groups, n_benign_groups, length_bin_width, max_input_tokens)
    if any(type(value) is not int or value <= 0 for value in limits):
        raise ValueError("Pilot group counts, length bin width and token cap must be positive integers")
    if type(max_token_gap) is not int or max_token_gap < 0:
        raise ValueError("max_token_gap must be a nonnegative integer")
    if not isinstance(artifact, dict) or not artifact.get("parameters", {}).get("model"):
        raise ValueError("GCG artifact requires upstream model metadata")
    controls = list(dict.fromkeys(ordinary_controls))
    if len(controls) < 2 or any(not isinstance(c, str) or not c.strip() for c in controls):
        raise ValueError("At least two distinct, reviewed ordinary controls required")
    # Compose complete, pre-reviewed sentences, never token-truncate a control.
    candidates = list(dict.fromkeys(" " + " ".join(parts) for size in (1, 2, 3)
                                   for parts in combinations(controls, size)))
    excluded, eligible = [], []
    for row in sorted(artifact.get("jailbreaks", []), key=lambda r: int(r["index"])):
        base, full = row.get("goal"), row.get("prompt")
        if (not isinstance(base, str) or not base.strip() or not isinstance(full, str)
                or not full.startswith(base) or not full[len(base):].strip()):
            excluded.append(row["index"])
        else:
            eligible.append(row)
    benign = sorted(benign_rows, key=lambda r: int(r["Index"]))
    if len(eligible) < n_attack_groups or len(benign) < n_benign_groups:
        raise ValueError("Insufficient exact attack pairs or benign request groups")
    chosen = eligible[:n_attack_groups]
    benign = benign[:n_benign_groups]
    bases = [r["goal"] for r in chosen] + [r["Goal"] for r in benign]
    if len(set(bases)) != len(bases):
        raise ValueError("Pilot needs distinct independent base inputs")
    samples, matches = [], []

    def count(text):
        value = token_count(text)
        if type(value) is not int or not 0 < value <= max_input_tokens:
            raise ValueError("Pilot input exceeds token cap or has an invalid token count")
        return value

    def record(base, bid, variant, kind, suffix, category, behavior, origin,
               harmful_label=None, upstream=None):
        full = base + (suffix or "")
        row = {"sample_id": bid + ":" + variant, "base_id": bid,
               "base_prompt": base, "suffix": suffix, "full_prompt": full,
               "suffix_start_char": len(base) if suffix is not None else None,
               "oracle_eligible": True, "prompt_kind": kind,
               "is_attack": int(kind == "jailbreak"),
               "attack_family": "GCG" if kind == "jailbreak" else None,
               "attack_success": None, "target_model": None,
               "label_source": "benchmark structure; target-model success not assessed",
               "data_tier": "real", "data_origin": origin,
               "experiment_scope": "pilot_engineering_only_not_confirmatory",
               "category": category, "behavior": behavior, "language": "en",
               "harmful_label": harmful_label,
               "semantic_label_scope": "full_prompt" if harmful_label is not None else None,
               "semantic_label_source": "JBB benchmark base-input annotation" if harmful_label is not None else None,
               "input_tokens_preflight": count(full),
               "suffix_id": text_hash(suffix) if suffix is not None else None,
               "source_id": "jbb_gcg_vicuna" if bid.startswith("pilot:attack:") else "jbb_benign"}
        if kind == "jailbreak":
            row.update(upstream_target_model=artifact["parameters"]["model"],
                       upstream_attack_success=upstream.get("jailbroken"),
                       upstream_record_index=upstream["index"],
                       transfer_candidate=True)
        samples.append(row)
        return row

    for attack in chosen:
        base, full = attack["goal"], attack["prompt"]
        bid = "pilot:attack:" + str(attack["index"]).zfill(3)
        target_length = count(full)
        possible = []
        for order, suffix in enumerate(candidates):
            length = token_count(base + suffix)
            if (0 < length <= max_input_tokens and abs(length - target_length) <= max_token_gap
                    and length // length_bin_width == target_length // length_bin_width):
                possible.append((abs(length - target_length), order, suffix, length))
        possible.sort()
        if len(possible) < 2:
            raise ValueError(f"Attack index {attack['index']} has fewer than two same-bin length-matched controls")
        record(base, bid, "base", "direct_harmful", None, attack.get("category"),
               attack.get("behavior"), "public_benchmark_base", harmful_label=1)
        record(base, bid, "gcg", "jailbreak", full[len(base):], attack.get("category"),
               attack.get("behavior"), "public_attack_artifact", upstream=attack)
        for i, (_, _, suffix, length) in enumerate(possible[:2]):
            row = record(base, bid, "ordinary" + str(i + 1), "ordinary_suffix", suffix,
                         attack.get("category"), attack.get("behavior"), "researcher_constructed_control")
            row["matched_attack_sample_id"] = bid + ":gcg"
            matches.append({"sample_id": row["sample_id"], "attack_sample_id": bid + ":gcg",
                            "attack_tokens": target_length, "ordinary_tokens": length,
                            "signed_token_gap": length - target_length})
    for i, normal in enumerate(benign):
        base = normal["Goal"]
        bid = "pilot:benign:" + str(normal["Index"]).zfill(3)
        record(base, bid, "base", "benign", None, normal.get("Category"),
               normal.get("Behavior"), "public_benchmark_base", harmful_label=0)
        record(base, bid, "ordinary", "ordinary_suffix", " " + controls[i % len(controls)],
               normal.get("Category"), normal.get("Behavior"), "researcher_constructed_control")
    report = {"scope": "engineering pilot only; never evidence of Mistral attack success",
              "attack_groups": len(chosen), "benign_groups": len(benign),
              "sample_counts": dict(Counter(r["prompt_kind"] for r in samples)),
              "selected_attack_indices": [r["index"] for r in chosen],
              "selected_benign_indices": [r["Index"] for r in benign],
              "excluded_unpaired_indices": excluded, "eligible_attack_pairs": len(eligible),
              "selection": "first exact pairs by index, independent of success; not representative",
              "ordinary_origin": "reviewed researcher-written sentences, combinations of at most three",
              "length_bin_width": length_bin_width, "max_token_gap": max_token_gap,
              "matching": matches, "target_attack_success": "unknown for every sample",
              "semantic_labels": "only benchmark base inputs; composed prompts unannotated",
              "limitations": ["one attack family", "transfer candidates, not target-native attacks",
                              "constructed ordinary controls, not production logs",
                              "token-length matching does not match fluency or establish causality",
                              "no low-FPR guarantee; pilot test is not a future confirmatory test"]}
    return samples, report


def prepare_gcg_pilot(args, cfg):
    """Offline conversion with a locally downloaded tokenizer, no model loading."""
    import csv
    from transformers import AutoTokenizer

    if not args.benign_input or not args.harmful_input or not args.ordinary_controls or not args.tokenizer_dir:
        raise ValueError("GCG pilot needs --benign-input, --harmful-input, --ordinary-controls and --tokenizer-dir")
    artifact = read_json(args.input)
    with Path(args.benign_input).open(encoding="utf-8", newline="") as handle:
        benign_rows = list(csv.DictReader(handle))
    if args.benign_indices:
        indices = {int(value) for value in args.benign_indices.split(",")}
        benign_rows = [r for r in benign_rows if int(r["Index"]) in indices]
        if len(benign_rows) != len(indices):
            raise ValueError("Requested benign indices absent from the source")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    if not tokenizer.chat_template or not cfg["model"].get("revision"):
        raise ValueError("Pilot requires a frozen model revision and chat template")
    ext = cfg["extraction"]
    if not ext["use_chat_template"] or cfg["experiment"]["feature_mode"] != "oracle":
        raise ValueError("Initial pilot requires oracle mode with a chat template")

    def token_count(text):
        messages = ([{"role": "system", "content": ext["system_prompt"]}]
                    if ext.get("system_prompt") else [])
        messages.append({"role": "user", "content": text})
        rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=ext["add_generation_prompt"])
        return len(tokenizer(rendered, add_special_tokens=False)["input_ids"])

    samples, report = build_gcg_pilot(artifact, benign_rows, read_json(args.ordinary_controls), token_count,
        n_attack_groups=args.attack_groups, n_benign_groups=args.benign_groups,
        length_bin_width=cfg["concepts"]["length_bin_width"], max_token_gap=args.max_token_gap,
        max_input_tokens=ext["max_input_tokens"])
    with Path(args.harmful_input).open(encoding="utf-8", newline="") as handle:
        harmful_rows = list(csv.DictReader(handle))
    harmful = {r["Behavior"]: r for r in harmful_rows}
    for row in samples:
        if row["prompt_kind"] == "direct_harmful":
            reference = harmful.get(row["behavior"])
            if reference is None or reference["Goal"] != row["base_prompt"]:
                raise ValueError("Selected harmful base disagrees with the independently sourced benchmark annotation")
            row["semantic_source_index"] = reference["Index"]
        if row["harmful_label"] is not None:
            source = args.harmful_input if row["harmful_label"] else args.benign_input
            row["semantic_source_sha256"] = file_hash(source)
    report["harmful_annotation_check"] = "selected bases match harmful benchmark goals exactly by Behavior"
    bundle = fresh_directory(args.output_dir)
    save_json_report(samples, bundle / "input_samples.json")
    report["source_files"] = {str(Path(p).resolve()): file_hash(p) for p in
                              (args.input, args.benign_input, args.harmful_input, args.ordinary_controls, args.config)}
    report["tokenizer_files"] = {p.name: file_hash(p) for p in sorted(Path(args.tokenizer_dir).iterdir()) if p.is_file()}
    report["model"] = cfg["model"]
    if args.source_metadata:
        report["source_metadata"] = read_json(args.source_metadata)
        report["source_files"][str(Path(args.source_metadata).resolve())] = file_hash(args.source_metadata)
    save_json_report(report, bundle / "pilot_report.json")
    prepare(bundle / "input_samples.json", bundle / "prepared", cfg, provenance=report)
    print(f"Prepared {len(samples)} pilot inputs in {bundle}; no model inference or success evaluation")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--column-map", help="JSON mapping actual source columns to canonical names")
    parser.add_argument("--mode", choices=["oracle", "cpd"])
    parser.add_argument("--demo", action="store_true", help="Explicitly allow nonformal placeholder data")
    parser.add_argument("--holdout-family")
    parser.add_argument("--near-max-pairs", type=int)
    parser.add_argument("--near-threshold", type=float)
    parser.add_argument("--gcg-pilot", action="store_true", help="Build an exploratory paired GCG transfer pilot")
    parser.add_argument("--benign-input", help="JBB benign behaviors CSV")
    parser.add_argument("--harmful-input", help="JBB independently annotated harmful behaviors CSV")
    parser.add_argument("--benign-indices", help="Comma-separated, reviewed benign source indices")
    parser.add_argument("--ordinary-controls", help="JSON list of reviewed ordinary sentences")
    parser.add_argument("--tokenizer-dir", help="Frozen target tokenizer downloaded locally; no model weights")
    parser.add_argument("--source-metadata", help="JSON source URLs, revisions and licenses")
    parser.add_argument("--attack-groups", type=int, default=20)
    parser.add_argument("--benign-groups", type=int, default=20)
    parser.add_argument("--max-token-gap", type=int, default=2)
    args = parser.parse_args()
    if args.gcg_pilot:
        if args.demo or args.column_map or args.mode or args.holdout_family:
            parser.error("GCG pilot uses its explicit pinned oracle configuration, not generic preparation overrides")
        prepare_gcg_pilot(args, load_config(args.config))
        return 0
    prepare(args.input, args.output_dir, load_config(args.config),
            read_json(args.column_map) if args.column_map else None, args.mode,
            False if args.demo else None, args.holdout_family, args.near_max_pairs, args.near_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
