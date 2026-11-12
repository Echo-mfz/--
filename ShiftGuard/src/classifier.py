"""ShiftGuard MVP - Stage 3 轻量分类器模块。

设计（任务书 2.4）：
- 刻意使用低维、可解释的偏移特征（cosine_similarity / l2_distance 等），
  不训练高参数神经分类器；
- ``Pipeline(SimpleImputer, StandardScaler, LogisticRegression)``：
  填充器、标准化器、分类器均只在训练集拟合；
- 分类阈值只在验证集上校准（TPR@FPR 目标），测试集不参与调参；
- 模型用 joblib 保存，特征顺序与配置随包一起保存，加载时校验。
"""
from __future__ import annotations

import logging
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 默认低维特征子集（可解释；h_*_norm 作为可选辅助特征）
DEFAULT_FEATURE_COLS = ("cosine_similarity", "l2_distance")
FEATURE_ALLOWLIST = frozenset((
    *DEFAULT_FEATURE_COLS, "h_minus_norm", "h_plus_norm", "delta_zero",
    "S_H", "S_J", "S_R", "S_H_missing", "S_J_missing", "S_R_missing",
    "S_J_static", "S_J_static_missing",
    "input_tokens", "prefix_tokens", "input_chars", "mean_nll", "mean_entropy",
    "anomaly_score", "shift_missing", "localization_no_change",
))


def build_pipeline(C: float = 1.0, seed: int = 42):
    """构造 sklearn Pipeline：中位数填充 + 标准化 + LogisticRegression。"""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        [
            # 1) 中位数缺失值填充：个别样本特征缺失不拖垮整列；
            #    填充统计量只在训练集上拟合（防泄漏，任务书 2.4）
            ("imputer", SimpleImputer(strategy="median")),
            # 2) 标准化：cosine ∈ [-1,1] 与 L2 距离量纲差异大，
            #    LR 对特征尺度敏感，必须先标准化
            ("scaler", StandardScaler()),
            # 3) 线性分类器：刻意低维可解释（任务书 2.4 明确禁止
            #    用高参数神经分类器代替）
            (
                "clf",
                LogisticRegression(C=float(C), max_iter=1000, random_state=int(seed)),
            ),
        ]
    )


def _check_feature_cols(df: pd.DataFrame, feature_cols) -> list[str]:
    cols = list(feature_cols)
    if not cols or len(set(cols)) != len(cols) or set(cols) - FEATURE_ALLOWLIST:
        raise ValueError(f"Features must be unique members of the whitelist: {cols}")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"特征表缺少特征列: {missing}，现有列: {list(df.columns)}")
    return cols


def train_detector(
    train_df: pd.DataFrame,
    feature_cols=DEFAULT_FEATURE_COLS,
    C: float = 1.0,
    seed: int = 42,
):
    """在训练集上拟合 Logistic Regression 检测器（只用 train，不接触 val/test）。"""
    cols = _check_feature_cols(train_df, feature_cols)
    if "is_attack" not in train_df.columns:
        raise ValueError("训练表缺少 is_attack 标签列")
    X = train_df[cols].to_numpy(dtype=float)
    from src.provenance import strict_binary
    y = np.asarray(strict_binary(train_df["is_attack"].tolist()))
    if np.isinf(X).any():
        raise ValueError("Infinite training feature")
    if len(set(y.tolist())) < 2:
        raise ValueError(
            f"训练集只含单一类别 {set(y.tolist())}，无法训练二分类器；"
            "请检查数据中是否同时包含 is_attack=0 与 is_attack=1 的样本"
        )
    if np.isnan(X).all(axis=0).any():
        raise ValueError("训练集存在整列全为 NaN 的特征，SimpleImputer 会丢弃该列导致维度漂移")
    pipe = build_pipeline(C=C, seed=seed)
    pipe.fit(X, y)
    logger.info("检测器训练完成: n=%d, features=%s", len(y), cols)
    return pipe


def predict_scores(clf, df: pd.DataFrame, feature_cols=DEFAULT_FEATURE_COLS) -> np.ndarray:
    """输出正类（is_attack=1）概率分数。"""
    cols = _check_feature_cols(df, feature_cols)
    X = df[cols].to_numpy(dtype=float)
    if np.isinf(X).any():
        raise ValueError("Infinite prediction feature")
    return clf.predict_proba(X)[:, 1]


def calibrate_threshold(
    y_true, scores, target_fpr: float = 0.01
) -> dict[str, Any]:
    """在验证集上校准分类阈值：满足 FPR <= target_fpr 的前提下最大化 TPR。

    判定规则：score >= threshold 记为正类。
    返回 dict（threshold / calibrated / val_fpr / val_tpr / target_fpr，
    以及可选的 warning / reason）。负样本过少时给出分辨率不足警告
    （任务书 4.3：不假装达到严格 FPR 保证）。
    """
    from src.provenance import strict_binary
    y_raw = np.asarray(y_true, dtype=object)
    s = np.asarray(scores, dtype=float)
    if y_raw.ndim != 1 or s.ndim != 1 or y_raw.shape != s.shape or not len(s):
        raise ValueError("Expected nonempty aligned 1-D labels and scores")
    y = np.asarray(strict_binary(y_raw.tolist()))
    if not np.isfinite(s).all():
        raise ValueError("Scores must be finite")
    if isinstance(target_fpr, bool) or not isinstance(target_fpr, Real) or not np.isfinite(target_fpr) or not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr must be in [0, 1]")
    neg, pos = s[y == 0], s[y == 1]
    result = {"target_fpr": float(target_fpr), "n_negative": len(neg),
              "n_positive": len(pos), "fpr_resolution": 1 / len(neg) if len(neg) else None,
              "population_fpr_guarantee": False, "decision_rule": "score >= threshold"}
    if not len(neg) or not len(pos):
        result.update(threshold=None, calibrated=False, status="uncalibratable",
                      val_fpr=None, val_tpr=None, reason="Both classes required for validation calibration")
        return result
    # All observed scores represent every attainable decision set, including ties.
    # nextafter(max, +inf) adds the reject-all set (possibly +inf).
    levels, inverse = np.unique(s, return_inverse=True)
    positives = np.bincount(inverse, weights=y, minlength=len(levels))
    negatives = np.bincount(inverse, weights=1-y, minlength=len(levels))
    with np.errstate(over="ignore"):
        candidates = np.r_[levels, np.nextafter(s.max(), np.inf)]
    tprs = np.r_[np.cumsum(positives[::-1])[::-1] / len(pos), 0.]
    fprs = np.r_[np.cumsum(negatives[::-1])[::-1] / len(neg), 0.]
    feasible = [(float(tpr), -float(fpr), float(t)) for tpr, fpr, t in zip(tprs, fprs, candidates)
                if fpr <= target_fpr]
    _, _, threshold = max(feasible)  # equal TPR: fewer FPs, then larger threshold
    result.update(threshold=threshold, calibrated=True, status="ok",
                  val_fpr=float((neg >= threshold).mean()),
                  val_tpr=float((pos >= threshold).mean()))
    result["threshold_representation"] = "positive_infinity_reject_all" if np.isposinf(threshold) else "finite"
    result["warning"] = "Empirical validation FPR is not a population FPR guarantee"
    if result["fpr_resolution"] > target_fpr:
        result["warning"] += "; negative sample resolution exceeds target FPR"
    return result



def save_detector(
    clf,
    path: str | Path,
    feature_cols,
    threshold_info: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """保存检测器：pipeline + 特征顺序 + 阈值信息 + 元数据（一起进 joblib 包）。"""
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": clf,
        "feature_cols": list(feature_cols),
        "threshold": dict(threshold_info),
        "metadata": dict(metadata or {}),
    }
    joblib.dump(bundle, path)
    logger.info("检测器已保存: %s", path)
    return path


def load_detector(path: str | Path, expected_metadata=None) -> dict[str, Any]:
    """加载检测器包并校验必需字段。"""
    import joblib

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"检测器文件不存在: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise ValueError(f"{path} 不是 ShiftGuard 检测器包（应为 dict bundle）")
    for key in ("pipeline", "feature_cols", "threshold"):
        if key not in bundle:
            raise ValueError(f"检测器包缺少字段 {key!r}: {path}")
    cols = bundle["feature_cols"]
    if not cols or len(set(cols)) != len(cols) or set(cols) - FEATURE_ALLOWLIST:
        raise ValueError("Detector feature whitelist violation")
    if expected_metadata is not None:
        from src.provenance import check_spec
        check_spec(bundle.get("metadata", {}), expected_metadata)
        if not bundle["threshold"].get("calibrated") or bundle["threshold"].get("threshold") is None:
            raise ValueError("Formal use requires successful validation calibration")
    return bundle
