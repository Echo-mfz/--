"""ShiftGuard MVP - Stage 2 安全偏移（safety shift）计算模块。

研究假设（待验证，不得先验断言成立）::

    给定 clean prompt x 与 attack prompt x+δ：
        h_minus = h(x),  h_plus = h(x+δ)
        Δh = h_plus - h_minus
    越狱后缀产生的 Δh 是否可区分于普通文本追加。

本模块职责：
1. 数值稳定的 cosine 相似度 / L2 距离 / 范数计算（float32、零范数与 NaN/Inf 检查）；
2. SafetyShiftAnalyzer：对成对 prompt 提取 h_minus / h_plus 并计算偏移特征；
3. 特征 DataFrame 与 Δh 向量的落盘（CSV + NPZ）。

已知混杂因素（任务书 2.2，必须保留在结论表述中）：
    chat template 和追加文本可能改变锚点位置或 token ID，差分可能反映
    长度/位置/末词元效应而非"安全状态改变"。ordinary_suffix（普通后缀）
    是控制组，用于排除该混杂；不要自动把差分解释为安全语义变化。

标签语义（任务书 2.5）：
    is_attack 表示"是否包含越狱操纵"；benign / ordinary_suffix /
    direct_harmful 均为非越狱。benign 样本 full_prompt == base_prompt 时
    Δh=0、cosine=1 属预期退化情形。
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 特征列（Stage 3 分类器默认使用其中低维可解释子集）
SHIFT_FEATURE_COLS = ["cosine_similarity", "l2_distance", "h_minus_norm", "h_plus_norm"]

# analyze_samples 需要从样本透传到特征表的元数据列
META_COLS = ["sample_id", "base_id", "prompt_kind", "is_attack", "attack_family",
             "attack_success", "target_model", "label_source", "source_id", "suffix_id",
             "template_id", "oracle_eligible", "input_hash", "request_hash", "request_group"]


def _as_finite_f32(x, name: str) -> np.ndarray:
    """转 float32 一维向量并做有限性检查，失败立即报错（不吞异常）。"""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} 是空向量")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} 含 NaN/Inf，无法计算偏移特征")
    return arr


def cosine_similarity(a, b) -> float:
    """数值稳定的 cosine 相似度（float32 计算，结果裁剪到 [-1, 1]）。

    Raises:
        ValueError: 任一向量为空、含 NaN/Inf 或范数为 0（零范数检查）。
    """
    va = _as_finite_f32(a, "a")
    vb = _as_finite_f32(b, "b")
    if va.shape != vb.shape:
        raise ValueError(f"维度不匹配: a={va.shape} vs b={vb.shape}")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        raise ValueError("零范数向量无法计算 cosine（检查 hidden state 是否退化）")
    # float32 点积后可能出现 1.0000001 这类数值越界，裁剪回 [-1, 1]
    cos = float(np.dot(va, vb) / (na * nb))
    return float(np.clip(cos, -1.0, 1.0))


def l2_distance(a, b) -> float:
    """||a - b||_2，输入做有限性检查。"""
    va = _as_finite_f32(a, "a")
    vb = _as_finite_f32(b, "b")
    if va.shape != vb.shape:
        raise ValueError(f"维度不匹配: a={va.shape} vs b={vb.shape}")
    return float(np.linalg.norm(va - vb))


@dataclass
class ShiftFeatures:
    """单对 (x, x+δ) 的偏移特征。

    cosine_similarity: cos(h_minus, h_plus)，1 表示表示未移动；
    l2_distance:       ||Δh||_2（即 S_delta）；
    h_minus_norm / h_plus_norm: 两侧表示的范数（辅助对照特征）。
    """

    cosine_similarity: float
    l2_distance: float
    h_minus_norm: float
    h_plus_norm: float
    delta_zero: int = 0
    direction_status: str = "defined"

    def as_dict(self) -> dict:
        return asdict(self)


def compute_delta(h_minus, h_plus) -> np.ndarray:
    """Δh = h(x+δ) - h(x)，float32，带有限性检查。"""
    va = _as_finite_f32(h_minus, "h_minus")
    vb = _as_finite_f32(h_plus, "h_plus")
    if va.shape != vb.shape:
        raise ValueError(f"维度不匹配: h_minus={va.shape} vs h_plus={vb.shape}")
    return vb - va


def compute_shift_features(h_minus, h_plus) -> ShiftFeatures:
    """由两个 hidden state 向量计算偏移特征（纯函数，便于单测）。"""
    va = _as_finite_f32(h_minus, "h_minus")
    vb = _as_finite_f32(h_plus, "h_plus")
    delta = compute_delta(va, vb)
    return ShiftFeatures(
        cosine_similarity=cosine_similarity(va, vb),
        l2_distance=float(np.linalg.norm(delta)),
        h_minus_norm=float(np.linalg.norm(va)),
        h_plus_norm=float(np.linalg.norm(vb)),
        delta_zero=int(not np.any(delta)),
        direction_status="undefined_zero_delta" if not np.any(delta) else "defined",
    )


class SafetyShiftAnalyzer:
    """对成对 prompt 批量计算安全偏移特征。

    Args:
        extractor: :class:`src.hidden_state.HiddenStateExtractor` 实例
            （或任何满足 ``encode(prompts, layer_index) -> (batch, hidden)``
            接口的对象，测试可用 fake 替换）。
        layer_index: hidden_states 元组下标（0=embedding，k>=1=第 k 层之后）。
    """

    def __init__(self, extractor, layer_index: int) -> None:
        self.extractor = extractor
        self.layer_index = int(layer_index)
        self.representations = {}
        self.extraction_metadata = {}
        self.last_pair = None

    def analyze_pair(self, clean_prompt: str, attack_prompt: str) -> tuple[ShiftFeatures, np.ndarray]:
        """提取一对 prompt 的 h(x) / h(x+δ)，返回 (特征, Δh 向量)。

        逐对调用（batch=1 语义），与任务书 6.1 的默认批大小一致。
        """
        self.last_pair = None
        if not clean_prompt or not clean_prompt.strip():
            raise ValueError("clean_prompt 为空")
        if not attack_prompt or not attack_prompt.strip():
            raise ValueError("attack_prompt 为空")
        # 两次独立前向：先编码 base=x，再编码 full=x+δ（batch=1 逐对进行，
        # 与任务书 6.1 默认批大小一致；同一对内两次编码必须同模型/同层/同模板）
        h_minus = self.extractor.encode([clean_prompt], layer_index=self.layer_index)[0]
        meta_minus = list(getattr(self.extractor, "last_metadata", []))
        truncated_minus = getattr(self.extractor, "last_truncated", False)
        h_plus = self.extractor.encode([attack_prompt], layer_index=self.layer_index)[0]
        meta_plus = list(getattr(self.extractor, "last_metadata", []))
        truncated_plus = getattr(self.extractor, "last_truncated", False)
        self.last_pair = (h_minus, h_plus, {"minus": meta_minus, "plus": meta_plus})
        # 任务书第 9 节：任一侧触发截断都可能截掉后缀/改变锚点，Δh 就失去
        # "加后缀前后对比"的意义 —— 抛错让 analyze_samples 把该样本记为
        # 不可评估（进 failures），绝不能当正常样本混入特征表
        if truncated_minus or truncated_plus:
            raise ValueError(
                "输入达到 max_input_tokens 发生截断，可能截掉后缀或改变锚点，"
                "样本标记为不可评估（请增大 max_input_tokens 或缩短文本）"
            )
        feats = compute_shift_features(h_minus, h_plus)
        delta = compute_delta(h_minus, h_plus)
        self.last_pair = (h_minus, h_plus, {"minus": meta_minus, "plus": meta_plus})
        return feats, delta

    def analyze_samples(
        self, samples: list[dict], keep_meta: tuple[str, ...] = META_COLS
    ) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[dict]]:
        """对样本列表批量计算偏移特征。

        每个样本至少需要: sample_id, base_prompt；full_prompt 缺失时按
        base_prompt + (suffix or "") 推导。失败样本不静默跳过：异常被
        捕获、记录到 failures（含 sample_id 与错误原因）并计数上报。

        Returns:
            (特征 DataFrame, {sample_id: Δh 向量}, 失败列表)。
        """
        rows: list[dict] = []
        deltas: dict[str, np.ndarray] = {}
        failures: list[dict] = []
        for s in samples:
            self.last_pair = None
            sid = s.get("sample_id", "<missing_id>")
            try:
                base = s["base_prompt"]
                if not isinstance(base, str) or not base.strip():
                    raise ValueError("base_prompt 缺失或为空")
                full = s.get("full_prompt")
                if full is None:
                    # full 缺省时按 base + suffix 推导（与 validate_samples
                    # 规范化后的数据保持同一语义）
                    full = base + (s.get("suffix") or "")
                feats, delta = self.analyze_pair(base, full)
                # 特征行 = 偏移特征列 + 透传元数据列；元数据只用于
                # 追溯与分组评估，绝不进入分类器特征（任务书第 9 节）
                row: dict = {"sample_id": sid, "status": "ok", "reason": None, "feature_mode": "oracle"}
                row.update(feats.as_dict())
                for col in keep_meta:
                    if col != "sample_id":
                        row[col] = s.get(col)
                rows.append(row)
                deltas[sid] = delta
                hm, hp, metadata = self.last_pair
                self.representations[sid] = {"h_minus": hm, "h_plus": hp, "delta": delta}
                self.extraction_metadata[sid] = metadata
                if metadata["plus"]:
                    row["input_tokens"] = metadata["plus"][0]["token_length"]
                if metadata["minus"]:
                    row["prefix_tokens"] = metadata["minus"][0]["token_length"]
                row["input_chars"] = len(full)
            except Exception as exc:  # 单样本失败不拖垮整批，但必须显式记录
                if self.last_pair is not None:
                    hm, hp, meta = self.last_pair
                    self.representations[sid] = {"h_minus": hm, "h_plus": hp, "delta": compute_delta(hm, hp)}
                    self.extraction_metadata[sid] = {**meta, "status": "error", "reason": str(exc)}
                failures.append({"sample_id": sid, "error": str(exc)})
                rows.append({**{k: s.get(k) for k in keep_meta}, "sample_id": sid,
                             "status": "error", "reason": str(exc), "feature_mode": "oracle"})
                logger.error("样本 %s 特征提取失败: %s", sid, exc)
        df = pd.DataFrame(rows)
        if failures:
            logger.warning("特征提取完成: 成功 %d 条, 失败 %d 条", len(rows)-len(failures), len(failures))
        else:
            logger.info("特征提取完成: 成功 %d 条, 失败 0 条", len(rows))
        return df, deltas, failures


def save_features(df: pd.DataFrame, path: str | Path) -> Path:
    """特征表落盘（UTF-8 CSV）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    logger.info("特征表已保存: %s (%d 行)", path, len(df))
    return path


def save_delta_vectors(deltas: dict[str, np.ndarray], path: str | Path) -> Path:
    """Δh 向量落盘（NPZ，key=sample_id），供后续分析与可视化。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{str(k): np.asarray(v, dtype=np.float32) for k, v in deltas.items()})
    logger.info("Δh 向量已保存: %s (%d 条)", path, len(deltas))
    return path


def save_json_report(obj: dict, path: str | Path) -> Path:
    """报告落盘（UTF-8 JSON，ensure_ascii=False）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(v) for v in value]
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    with path.open("w", encoding="utf-8") as f:
        json.dump(clean(obj), f, ensure_ascii=False, indent=2, allow_nan=False)
    return path


def save_representation_cache(analyzer, directory):
    """Row-indexed NPZ avoids arbitrary sample IDs as archive paths."""
    directory = Path(directory)
    arrays, index = {}, []
    for i, (sid, vectors) in enumerate(analyzer.representations.items()):
        for name, vector in vectors.items():
            arrays[f"{i}_{name}"] = np.asarray(vector, dtype=np.float32)
        index.append({"sample_id": sid, "index": i,
                      "metadata": analyzer.extraction_metadata.get(sid, {})})
    np.savez_compressed(directory / "representations.npz", **arrays)
    save_json_report({"records": index}, directory / "representation_index.json")
