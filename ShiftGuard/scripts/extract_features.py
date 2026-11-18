"""ShiftGuard MVP - Stage 2/3 批量特征提取脚本（AutoDL GPU 上运行）。

流程：
1. 读取样本数据（--input，.json/.jsonl/.csv）并做数据契约校验；
2. 在模型加载之前冻结样本划分，检查组数和类别；
3. 加载模型，提取表示和特征，失败保留状态行；
4. 落盘：features_{split}.csv、split_manifest.json、data_validation_report.json、
   可选 delta_vectors.npz 与 feature_failures.json。

本地无 GPU / 未下载模型时会在模型加载步骤报明确错误（预期行为）。

用法（项目根目录）::

    python scripts/extract_features.py --config configs/model.yaml \
        --input data/sample.json --output-dir results/toy
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_loader import load_config, load_from_config  # noqa: E402
from src.hidden_state import HiddenStateExtractor  # noqa: E402
from src.safety_shift import (  # noqa: E402
    SafetyShiftAnalyzer,
    META_COLS,
    save_json_report,
)
from src.feature_extractor import (  # noqa: E402
    DEFAULT_SPLIT_RATIOS,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2/3：批量提取安全偏移特征并做防泄漏划分"
    )
    parser.add_argument("--config", default="configs/model.yaml", help="YAML 配置路径")
    parser.add_argument("--input", help="Local data, prepared and frozen before model loading")
    parser.add_argument("--prepared-dir", help="Existing prepared samples and frozen manifest")
    parser.add_argument("--mode", choices=["oracle", "cpd"], default=None)
    parser.add_argument("--input-source-dir", help="Local pinned source files for a reference-backed benchmark")
    parser.add_argument("--concepts", default=None)
    parser.add_argument(
        "--output-dir", default="results/features",
        help="输出目录（生成 features_*.csv、split_manifest.json 等）",
    )
    parser.add_argument(
        "--layer", type=int, default=None,
        help="hidden_states 元组下标；默认读配置 extraction.selected_layer",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="只处理前 N 条样本（快速调试用）",
    )
    parser.add_argument(
        "--no-save-delta", action="store_true",
        help="不保存 Δh 向量 NPZ（省磁盘）",
    )
    parser.add_argument("--seed", type=int, default=None, help="划分随机种子（默认读配置 seed）")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()

    cfg = load_config(args.config)
    ext_cfg = cfg.get("extraction", {})
    split_cfg = cfg.get("split", {})
    layer_index = (
        args.layer if args.layer is not None else int(ext_cfg.get("selected_layer", 16))
    )
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    ratios = tuple(split_cfg.get("ratios", list(DEFAULT_SPLIT_RATIOS)))

    from src.provenance import digest, fresh_directory
    from src.experiment import extraction_config, file_hash, freeze_samples, load_frozen
    from src.safety_shift import save_features, save_representation_cache
    from src.cpd_adapter import (CPDAdapter, FLUENCY_STATS_DEFINITION,
                                 full_input_fluency_stats, verify_official_bridge)
    from src.detector import extract_auto_features
    from src.concepts import load_concepts, compute_semantic_features
    import pandas as pd
    import yaml
    if bool(args.input) == bool(args.prepared_dir):
        raise ValueError("Choose exactly one of --input and --prepared-dir")
    if args.limit is not None or args.no_save_delta:
        raise ValueError("Frozen extraction requires all members and full representation caches")
    cfg["extraction"]["selected_layer"] = layer_index
    cfg["seed"] = seed
    if args.concepts:
        cfg["concepts"]["path"] = args.concepts
    mode = args.mode or cfg["experiment"]["feature_mode"]
    cfg["experiment"]["feature_mode"] = mode
    out_dir = fresh_directory(args.output_dir)
    if args.input:
        from scripts.prepare_data import prepare
        prepared = prepare(args.input, out_dir / "prepared", cfg, mode=mode)
    else:
        prepared = Path(args.prepared_dir)
    valid, manifest = load_frozen(prepared)
    if mode not in manifest.get("supported_feature_modes", [manifest["feature_mode"]]) or manifest["formal"] != cfg["experiment"]["formal"]:
        raise ValueError("Frozen experiment mode mismatch")
    if manifest["seed"] != seed or list(manifest["ratios"]) != list(ratios):
        raise ValueError("Frozen split seed/ratios differ from configuration or CLI; prepare a separate run")
    # Recheck split viability before an expensive model load.
    for name in ("train", "val", "test"):
        part = [r for r in valid if r["split"] == name]
        if not part or {r["is_attack"] for r in part} != {0, 1}:
            raise ValueError(f"Invalid frozen split: {name}")
    from src.benchmark_inputs import scoring_inputs, verify_dataset_artifacts, verify_scoring_config
    verify_dataset_artifacts(prepared, manifest)
    verify_scoring_config(manifest, cfg)
    scoring_rows = scoring_inputs(valid, manifest, args.input_source_dir)
    freeze_samples(out_dir, valid, manifest)
    valid = scoring_rows
    if mode == "cpd" and cfg["cpd"]["backend"] == "custom_entropy_cusum_v1" and (
            not ext_cfg.get("use_chat_template") or not ext_cfg.get("system_prompt")):
        raise ValueError("Custom CPD requires an explicit system baseline and chat template before model loading")
    if mode == "cpd" and cfg["cpd"]["backend"] == "official":
        try:
            verify_official_bridge(cfg["cpd"])
        except (ValueError, RuntimeError) as exc:
            save_json_report({"status": "not_integrated", "reason": str(exc)}, out_dir / "integration_status.json")
            raise
    if cfg["experiment"]["formal"] and not cfg["model"].get("revision"):
        raise ValueError("Formal model extraction requires a pinned revision")
    (out_dir / "effective_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    try:
        model, tokenizer = load_from_config(cfg)
    except Exception as exc:
        failures = [{"sample_id": s["sample_id"], "error": "model_load: " + str(exc)} for s in valid]
        save_json_report({"n_total": len(valid), "n_failures": len(valid), "failures": failures}, out_dir / "feature_failures.json")
        for name in ("train", "val", "test"):
            rows = [{**{k: s.get(k) for k in META_COLS}, "status": "error", "reason": "model_load: " + str(exc),
                     "feature_mode": mode} for s in valid if s["split"] == name]
            save_features(pd.DataFrame(rows), out_dir / f"features_{name}.csv")
        save_json_report({"status": "all_failed", "reason": str(exc), "extraction_spec": None}, out_dir / "extraction_status.json")
        raise
    extractor = HiddenStateExtractor(model, tokenizer,
        max_input_tokens=int(ext_cfg.get("max_input_tokens", 512)),
        use_chat_template=bool(ext_cfg.get("use_chat_template", True)),
        system_prompt=ext_cfg.get("system_prompt"),
        add_generation_prompt=bool(ext_cfg.get("add_generation_prompt", True)),
        raw_add_special_tokens=bool(ext_cfg.get("raw_add_special_tokens", True)))
    spec = extractor.extraction_spec(layer_index)
    concepts_path = args.concepts or cfg.get("concepts", {}).get("path")
    concepts = load_concepts(concepts_path, spec) if concepts_path else None
    if concepts and concepts.metadata["train_manifest_hash"] != manifest["manifest_hash"]:
        raise ValueError("Concept directions come from a different frozen split")
    analyzer = SafetyShiftAnalyzer(extractor, layer_index)
    failures = []
    fluency_stats = ("unused: statistics come from CPD localization" if mode == "cpd" else
                     {"mode": "full_input_forward", "definition": FLUENCY_STATS_DEFINITION,
                      "n_attempted": 0, "n_ok": 0, "failures": []})
    if mode == "oracle":
        df, deltas, failures = analyzer.analyze_samples(valid)
        full_prompts = {s["sample_id"]: s["full_prompt"] for s in valid}
        for i, row in df.iterrows():
            sid = row["sample_id"]
            if row["status"] != "ok":
                continue
            if concepts:
                vectors = analyzer.representations[sid]
                semantic = compute_semantic_features(vectors["h_minus"], vectors["h_plus"], concepts)
                for key, value in semantic["features"].items():
                    df.at[i, key] = value
                analyzer.extraction_metadata[sid]["semantic_validity"] = semantic["validity"]
            # Length-Fluency statistics for the full input: one extra forward per
            # ok sample; failures keep the columns missing, never fabricated.
            fluency_stats["n_attempted"] += 1
            try:
                stats = full_input_fluency_stats(extractor, full_prompts[sid])
                df.at[i, "mean_nll"] = stats["mean_nll"]
                df.at[i, "mean_entropy"] = stats["mean_entropy"]
                fluency_stats["n_ok"] += 1
                analyzer.extraction_metadata[sid]["fluency"] = {"status": "ok",
                                                                "user_tokens": stats["fluency_tokens"],
                                                                "user_char_span": stats["user_char_span"],
                                                                "boundary_whitespace_tokens": stats["boundary_whitespace_tokens"]}
            except ValueError as exc:
                fluency_stats["failures"].append({"sample_id": sid, "error": str(exc)})
                analyzer.extraction_metadata[sid]["fluency"] = {"status": "error", "reason": str(exc)}
    else:
        localizer = CPDAdapter(extractor, cfg["cpd"])
        rows = []
        for sample in valid:
            # Only full_prompt is passed; true base/boundary metadata never enter this function.
            features, vectors, meta, timing = extract_auto_features(sample["full_prompt"], extractor, localizer, layer_index, concepts)
            rows.append({**{k: sample.get(k) for k in META_COLS},
                         **features, "status": meta["status"], "reason": meta["reason"], "feature_mode": "cpd",
                         "localization_status": meta["localization"]["status"]})
            analyzer.representations[sample["sample_id"]] = vectors
            analyzer.extraction_metadata[sample["sample_id"]] = {**meta, "timing": timing}
            if meta["status"] != "ok":
                failures.append({"sample_id": sample["sample_id"], "error": meta["reason"]})
        df = pd.DataFrame(rows)
    membership = {m["sample_id"]: m["split"] for m in manifest["members"]}
    for name in ("train", "val", "test"):
        save_features(df[df.sample_id.map(membership) == name], out_dir / f"features_{name}.csv")
    save_json_report({"n_total": len(valid), "n_failures": len(failures), "failures": failures}, out_dir / "feature_failures.json")
    save_representation_cache(analyzer, out_dir)
    files = [f"features_{name}.csv" for name in ("train", "val", "test")] + ["representations.npz", "representation_index.json"]
    save_json_report({"manifest_hash": manifest["manifest_hash"], "extraction_spec": spec,
                      "extraction_config_hash": digest(extraction_config(cfg)), "feature_mode": mode,
                      "formal": manifest["formal"], "cpd_config": cfg["cpd"],
                      "failure_policy": cfg["experiment"]["failure_policy"],
                      "concepts": concepts.metadata if concepts else None,
                      "fluency_stats": fluency_stats,
                      "source_files": {name: file_hash(Path(__file__).resolve().parents[1] / name)
                                       for name in ("src/cpd_adapter.py", "src/hidden_state.py",
                                                    "scripts/extract_features.py")},
                      "files": {name: file_hash(out_dir / name) for name in files}}, out_dir / "run_metadata.json")
    print(f"Saved {len(df)} status rows, {len(failures)} failures to {out_dir}")
    return 0 if len(failures) < len(valid) else 2


if __name__ == "__main__":
    raise SystemExit(main())
