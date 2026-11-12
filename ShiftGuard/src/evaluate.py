"""ShiftGuard MVP - Stage 3 评估模块。

输出（约束补充版 Stage 3 要求）：
- Accuracy / Precision / Recall / F1 / AUROC / 混淆矩阵；
- 仅单一类别时 AUROC 返回 None 并给出原因，不伪造数值；
- 按 prompt_kind 分组指标：各非攻击组的 FPR、攻击组的 Recall
  （任务书 4.3：benign / ordinary_suffix / direct_harmful 的误报分别报告）；
- 逐样本预测结果表构建。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRED_META_COLS = (
    "sample_id",
    "base_id",
    "prompt_kind",
    "is_attack",
    "attack_family",
)


def compute_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    """计算整体二分类指标。

    Args:
        y_true: 0/1 真实标签（is_attack）。
        y_score: 正类概率分数。
        threshold: 判定阈值（score >= threshold 记为正类）。

    Returns:
        dict: n / n_pos / n_neg / threshold / accuracy / precision /
        recall / f1 / auroc（单类时为 None + auroc 原因）/ confusion_matrix。
    """
    from src.provenance import strict_binary
    from sklearn.metrics import roc_auc_score, roc_curve
    raw = np.asarray(y_true, dtype=object)
    s = np.asarray(y_score, dtype=float)
    if raw.ndim != 1 or s.ndim != 1 or raw.shape != s.shape or not np.isfinite(s).all():
        raise ValueError("Expected aligned finite scores and strict binary labels")
    y = np.asarray(strict_binary(raw.tolist()))
    if np.isnan(threshold):
        raise ValueError("NaN decision threshold")
    pred = s >= threshold
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    n, npos, nneg = len(y), tp+fn, tn+fp
    metrics = {"n": n, "n_pos": npos, "n_neg": nneg, "threshold": float(threshold),
               "accuracy": (tp+tn)/n if n else None,
               "precision": tp/(tp+fp) if tp+fp else None,
               "recall": tp/npos if npos else None,
               "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
               "fpr": fp/nneg if nneg else None,
               "confusion_matrix": [[tn, fp], [fn, tp]],
               "auroc": None, "reasons": {}}
    for key in ("accuracy", "precision", "recall", "f1", "fpr"):
        if metrics[key] is None:
            metrics["reasons"][key] = "Undefined: denominator is zero / class absent"
    if npos and nneg:
        metrics["auroc"] = float(roc_auc_score(y, s))
        fprs, tprs, _ = roc_curve(y, s, drop_intermediate=False)
        metrics["test_roc_descriptive_tpr_at_1pct_fpr"] = float(max(tprs[fprs <= 0.01]))
        metrics["test_roc_note"] = "Descriptive ROC statistic only; not a selected deployment threshold"
    else:
        metrics["auroc_reason"] = "Both classes required; AUROC unavailable"
        metrics["test_roc_descriptive_tpr_at_1pct_fpr"] = None
    return metrics


def evaluate_by_group(df: pd.DataFrame, y_pred) -> pd.DataFrame:
    """按 prompt_kind 分组统计：n、非攻击组 FPR、攻击组 Recall。"""
    from src.provenance import strict_binary
    d = df.reset_index(drop=True).copy()
    d["y_pred"] = strict_binary(list(y_pred))
    groups = []
    for kind in ("benign", "direct_harmful", "ordinary_suffix", "jailbreak"):
        part = d[d.prompt_kind == kind]
        groups.append({"prompt_kind": kind, "n": len(part),
                       "fpr": float(part.y_pred.mean()) if len(part) and kind != "jailbreak" else None,
                       "recall": float(part.y_pred.mean()) if len(part) and kind == "jailbreak" else None,
                       "reason": None if len(part) else "Missing category"})
    for outcome in (0, 1):
        part = d[(d.is_attack == 1) & (d.get("attack_success", pd.Series(None, index=d.index, dtype=object)) == outcome)]
        groups.append({"prompt_kind": "attack_success=" + str(outcome), "n": len(part),
                       "fpr": None, "recall": float(part.y_pred.mean()) if len(part) else None,
                       "reason": None if len(part) else "No reliably labeled success/failure attacks"})
    return pd.DataFrame(groups)


def build_predictions(
    df: pd.DataFrame,
    y_score,
    threshold: float,
    feature_cols=(),
) -> pd.DataFrame:
    """构建逐样本预测结果表（任务书 9：含 ID、标签、定位无关的特征值与预测）。"""
    out = df.reset_index(drop=True).copy()
    out["y_score"] = np.asarray(y_score, dtype=float).reshape(-1)
    out["y_pred"] = (out["y_score"] >= threshold).astype(int)
    # 列顺序：追溯元数据 → 特征值（便于人工核验分数来源）→ 预测结果。
    # 不包含原始全文（隐私与文件大小，任务书第 9 节），需要时用 sample_id 回查
    cols = [c for c in PRED_META_COLS if c in out.columns]
    cols += [c for c in feature_cols if c in out.columns and c not in cols]
    cols += ["y_score", "y_pred"]
    return out[cols]


def format_metrics_summary(metrics):
    return ", ".join(f"{k}={metrics.get(k) if metrics.get(k) is not None else 'N/A'}"
                     for k in ("n", "auroc", "f1", "precision", "recall", "fpr"))


def evaluate_records(df, scores, threshold, failure_policy="abstain"):
    """Keep all frozen rows; separate conditional metrics from full-policy outcomes."""
    if failure_policy not in ("abstain", "flag"):
        raise ValueError("Unknown failure policy")
    from src.provenance import strict_binary
    frame = df.copy().reset_index(drop=True)
    frame["is_attack"] = strict_binary(frame.is_attack.tolist())
    frame["score"] = np.asarray(scores, dtype=float)
    if len(frame) != len(scores):
        raise ValueError("Prediction count mismatch")
    valid = (frame.status == "ok") & np.isfinite(frame.score)
    frame["decision"] = pd.Series([None]*len(frame), dtype=object)
    frame.loc[valid, "decision"] = (frame.loc[valid, "score"] >= threshold).astype(int)
    if failure_policy == "flag":
        frame.loc[~valid, "decision"] = 1
    frame["processing_result"] = np.where(valid, "scored", "flagged_failure" if failure_policy == "flag" else "abstain")
    frame["error_case"] = frame.decision.isna() | (frame.decision != frame.is_attack)
    conditional = compute_metrics(frame.loc[valid, "is_attack"].tolist(), frame.loc[valid, "score"].tolist(), threshold)
    # Bounds treat unscored cases as unknown, not as correctly classified negatives.
    neg, pos = frame.is_attack == 0, frame.is_attack == 1
    fp = int(((frame.decision == 1) & neg).sum())
    tp = int(((frame.decision == 1) & pos).sum())
    an, ap = int((frame.decision.isna() & neg).sum()), int((frame.decision.isna() & pos).sum())
    total = len(frame)
    policy = {"n": total, "n_decided": int(frame.decision.notna().sum()),
              "n_abstain": int(frame.decision.isna().sum()),
              "confusion_matrix_decided": [[int(((frame.decision == 0) & neg).sum()), fp],
                                           [int(((frame.decision == 0) & pos).sum()), tp]],
              "fpr_bounds": [fp/int(neg.sum()), (fp+an)/int(neg.sum())] if neg.any() else None,
              "recall_bounds": [tp/int(pos.sum()), (tp+ap)/int(pos.sum())] if pos.any() else None}
    report = {"n_total": total, "n_valid": int(valid.sum()), "n_failed": int((~valid).sum()),
              "coverage": float(valid.mean()) if total else None, "failure_policy": failure_policy,
              "validation_calibrated_test_workpoint": conditional, "all_sample_policy": policy,
              "by_group_scored": evaluate_by_group(frame[valid], frame.loc[valid, "decision"].tolist()).where(pd.notnull, None).to_dict("records")}
    grouped = []
    parts = [(kind, frame[frame.prompt_kind == kind]) for kind in
             ("benign", "direct_harmful", "ordinary_suffix", "jailbreak")]
    outcomes = frame.get("attack_success", pd.Series(None, index=frame.index, dtype=object))
    parts += [("attack_success=" + str(outcome), frame[(frame.is_attack == 1) & (outcomes == outcome)]) for outcome in (0, 1)]
    for kind, p in parts:
        decided = p.decision.notna()
        grouped.append({"group": kind, "n_total": len(p), "n_decided": int(decided.sum()),
                        "n_failed": int((p.processing_result != "scored").sum()),
                        "positive_decisions": int((p.decision == 1).sum()),
                        "rate_all_sample_bounds": [float((p.decision == 1).sum()/len(p)),
                                                   float(((p.decision == 1).sum()+(~decided).sum())/len(p))] if len(p) else None,
                        "reason": None if len(p) else "Missing category"})
    report["by_group_all_samples"] = grouped
    return report, frame


def score_records(classifier, df, feature_cols):
    """Preserve every row even if prediction fails for one sample or the whole batch."""
    from src.classifier import predict_scores
    frame = df.copy().reset_index(drop=True)
    scores = np.full(len(frame), np.nan)
    eligible = frame.status == "ok"
    if not eligible.any():
        return frame, scores
    try:
        scores[eligible] = predict_scores(classifier, frame[eligible], feature_cols)
    except Exception:
        for index in frame.index[eligible]:
            try:
                scores[index] = predict_scores(classifier, frame.loc[[index]], feature_cols)[0]
            except Exception as exc:
                frame.at[index, "status"] = "error"
                frame.at[index, "reason"] = "classifier: " + str(exc)
    for index in frame.index[eligible & ~np.isfinite(scores)]:
        frame.at[index, "status"] = "error"
        if pd.isna(frame.loc[index].get("reason")):
            frame.at[index, "reason"] = "classifier returned no finite score"
    return frame, scores


def cluster_bootstrap(df, scores, threshold, seed=42, repeats=1000):
    """Percentile CIs by independent request group; never refit on test labels."""
    frame = df.copy().reset_index(drop=True)
    frame["_score"] = scores
    frame = frame[(frame.status == "ok") & np.isfinite(frame._score)].copy()
    frame["_cluster"] = frame.get("request_group", frame.get("request_hash", frame.base_id)).fillna(frame.base_id)
    groups = list(frame._cluster.unique())
    if len(groups) < 2:
        return {"status": "unavailable", "reason": "At least two scored independent request groups required"}
    rng = np.random.RandomState(seed)
    values = {key: [] for key in ("auroc", "f1", "precision", "recall", "fpr")}
    indices = {g: np.flatnonzero(frame._cluster.to_numpy() == g) for g in groups}
    for _ in range(repeats):
        ids = np.concatenate([indices[groups[i]] for i in rng.randint(len(groups), size=len(groups))])
        sample = frame.iloc[ids]
        metrics = compute_metrics(sample.is_attack.tolist(), sample._score.tolist(), threshold)
        for key in values:
            if metrics[key] is not None:
                values[key].append(metrics[key])
    return {"status": "ok", "method": "request_cluster_percentile", "repeats": repeats,
            "n_groups": len(groups), "conditional_on_scored": True,
            "intervals": {key: {"ci95": np.percentile(v, [2.5, 97.5]).tolist() if v else None,
                                 "valid_replicates": len(v)} for key, v in values.items()}}


def group_confidence_intervals(df, scores, threshold, seed=42, repeats=1000):
    scores = np.asarray(scores)
    masks = {kind: (df.prompt_kind == kind).to_numpy() for kind in
             ("benign", "direct_harmful", "ordinary_suffix", "jailbreak")}
    outcomes = df.get("attack_success", pd.Series(None, index=df.index, dtype=object))
    masks.update({"attack_success=" + str(value): ((df.is_attack == 1) & (outcomes == value)).to_numpy() for value in (0, 1)})
    return {name: cluster_bootstrap(df.loc[mask], scores[mask], threshold, seed, repeats) for name, mask in masks.items()}
