"""ShiftGuard MVP - Stage 3 检测器评估脚本（一次性测试集评估）。

流程：
1. 加载 classifier.joblib 与 features_test.csv；
2. 用训练阶段保存的阈值（验证集校准）对测试集一次性预测；
3. 输出整体指标（Accuracy / P / R / F1 / AUROC / 混淆矩阵）、
   按 prompt_kind 分组指标（各组 FPR / Recall）、逐样本预测表；
4. 落盘 metrics.json、metrics_by_group.csv、predictions_test.csv。

测试集不参与任何阈值调整（任务书 4.3）。

用法（项目根目录）::

    python scripts/evaluate_detector.py --features-dir results/toy
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.classifier import load_detector, predict_scores  # noqa: E402
from src.evaluate import (  # noqa: E402
    build_predictions,
    compute_metrics,
    evaluate_by_group,
    format_metrics_summary,
)
from src.safety_shift import save_features, save_json_report  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3：在测试集上一次性评估检测器")
    parser.add_argument(
        "--features-dir", default="results/features",
        help="特征目录（含 features_test.csv 与 classifier.joblib）",
    )
    parser.add_argument(
        "--model", default=None,
        help="检测器路径，默认 <features-dir>/classifier.joblib",
    )
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()

    import numpy as np
    from src.experiment import load_feature_run
    from src.model_loader import load_config
    from src.provenance import check_spec, fresh_directory
    from src.evaluate import evaluate_records, cluster_bootstrap, group_confidence_intervals, score_records
    cfg = load_config(args.config)
    tables, manifest, run = load_feature_run(args.features_dir, cfg)
    feat_dir = Path(args.features_dir)
    model_path = Path(args.model) if args.model else feat_dir / "classifier.joblib"
    expected = {"manifest_hash": manifest["manifest_hash"], "feature_mode": run["feature_mode"],
                "extraction_config_hash": run["extraction_config_hash"], "extraction_spec": run["extraction_spec"],
                "cpd_config": run["cpd_config"], "concepts": run["concepts"], "feature_files": run["files"],
                "failure_policy": run["failure_policy"]}
    bundle = load_detector(model_path, expected_metadata=expected)
    test = tables["test"]
    test, scores = score_records(bundle["pipeline"], test, bundle["feature_cols"])
    threshold = bundle["threshold"]["threshold"]
    metrics, predictions = evaluate_records(test, scores, threshold, run["failure_policy"])
    metrics.update(validation_threshold=bundle["threshold"], feature_mode=run["feature_mode"],
                   manifest_hash=manifest["manifest_hash"],
                   confidence_intervals=cluster_bootstrap(test, scores, threshold, cfg.get("seed", 42),
                                                           cfg.get("evaluation", {}).get("bootstrap_repeats", 1000)))
    metrics["group_confidence_intervals"] = group_confidence_intervals(test, scores, threshold,
        cfg.get("seed", 42), cfg.get("evaluation", {}).get("bootstrap_repeats", 1000))
    out = fresh_directory(args.output_dir)
    save_json_report(metrics, out / "metrics.json")
    save_features(predictions, out / "predictions_test.csv")
    save_features(predictions[predictions.error_case], out / "error_cases.csv")
    print(f"Saved full denominator {len(predictions)} predictions to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
