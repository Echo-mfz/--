"""ShiftGuard MVP - Stage 3 检测器训练脚本。

流程：
1. 读取 extract_features.py 产出的 features_train.csv / features_val.csv；
2. 在训练集上拟合 Pipeline(Imputer, Scaler, LogisticRegression)；
3. 在验证集上校准 TPR@FPR 阈值（测试集不参与任何调参）；
4. 保存 classifier.joblib（含 pipeline、特征顺序、阈值信息、元数据）
   与 training_report.json（验证集指标）。

用法（项目根目录）::

    python scripts/train_detector.py --features-dir results/toy
    python scripts/train_detector.py --features-dir results/toy \
        --features cosine_similarity l2_distance --target-fpr 0.05
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.classifier import (  # noqa: E402
    DEFAULT_FEATURE_COLS,
    calibrate_threshold,
    predict_scores,
    save_detector,
    train_detector,
)
from src.evaluate import compute_metrics, format_metrics_summary  # noqa: E402
from src.safety_shift import save_json_report  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3：训练 LR 检测器并在验证集校准阈值")
    parser.add_argument(
        "--features-dir", default="results/features",
        help="特征目录（含 features_train.csv / features_val.csv）",
    )
    parser.add_argument(
        "--output", default=None,
        help="检测器保存路径，默认 <features-dir>/classifier.joblib",
    )
    parser.add_argument(
        "--features", nargs="+", default=None,
        help=f"特征列，默认 {list(DEFAULT_FEATURE_COLS)}",
    )
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--C", type=float, default=None, help="LogisticRegression 正则强度倒数")
    parser.add_argument("--target-fpr", type=float, default=None, help="阈值校准的 FPR 目标")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()

    from src.experiment import load_feature_run
    from src.model_loader import load_config
    from src.provenance import digest
    cfg = load_config(args.config)
    tables, manifest, run = load_feature_run(args.features_dir, cfg, splits=("train", "val"))
    train_all, val_all = tables["train"], tables["val"]
    train_df, val_df = train_all[train_all.status == "ok"], val_all[val_all.status == "ok"]
    if run["formal"] and (len(train_df) != len(train_all) or len(val_df) != len(val_all)):
        raise ValueError("Formal training/calibration refuses incomplete train or val extraction; failure report retained")
    classifier_cfg = cfg.get("classifier", {})
    default_key = "automatic_feature_cols" if run["feature_mode"] == "cpd" else "feature_cols"
    feature_cols = args.features or classifier_cfg.get(default_key, list(DEFAULT_FEATURE_COLS))
    regularization = args.C if args.C is not None else classifier_cfg.get("C", 1.0)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    target = args.target_fpr if args.target_fpr is not None else classifier_cfg.get("target_fpr", 0.01)
    if val_df.empty:
        raise ValueError("Nonempty validation data required; no default threshold fallback")
    clf = train_detector(train_df, feature_cols, C=regularization, seed=seed)
    scores = predict_scores(clf, val_df, feature_cols)
    threshold_info = calibrate_threshold(val_df.is_attack.tolist(), scores, target)
    if not threshold_info["calibrated"]:
        raise ValueError(threshold_info["reason"])
    val_metrics = compute_metrics(val_df.is_attack.tolist(), scores, threshold_info["threshold"])
    feat_dir = Path(args.features_dir)
    out_path = Path(args.output) if args.output else feat_dir / "classifier.joblib"
    if out_path.exists():
        raise FileExistsError("Classifier already exists; choose a new --output for another preregistered ablation")
    metadata = {"manifest_hash": manifest["manifest_hash"], "extraction_spec": run["extraction_spec"],
                "extraction_config_hash": run["extraction_config_hash"], "feature_mode": run["feature_mode"],
                "cpd_config": run["cpd_config"], "concepts": run["concepts"], "formal": run["formal"],
                "failure_policy": run["failure_policy"], "feature_files": run["files"],
                "n_train": len(train_df), "n_train_failed": len(train_all)-len(train_df),
                "n_val_failed": len(val_all)-len(val_df), "calibration_scope": "scored_validation_only",
                "classifier_config": {"feature_cols": feature_cols, "C": regularization, "target_fpr": target, "seed": seed}}
    metadata["training_config_hash"] = digest(metadata["classifier_config"])
    save_detector(clf, out_path, feature_cols, threshold_info, metadata)
    save_json_report({"classifier_path": str(out_path), "threshold": threshold_info,
                      "val_metrics": val_metrics, "metadata": metadata}, out_path.with_suffix(".training_report.json"))
    print(format_metrics_summary(val_metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
