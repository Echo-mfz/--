"""ShiftGuard MVP - Stage 2 测试：数值正确性、异常处理、特征落盘。

只测语法 / import / 接口 / 数值逻辑（约束补充版要求）；
需要 numpy / pandas 的部分在缺少依赖时自动跳过；
不依赖模型权重与 GPU，用 fake extractor 做 mock。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")


# ----------------------------------------------------------------------
# import 与接口
# ----------------------------------------------------------------------
def test_import_safety_shift():
    import src.safety_shift as ss

    assert callable(ss.cosine_similarity)
    assert callable(ss.l2_distance)
    assert callable(ss.compute_delta)
    assert callable(ss.compute_shift_features)
    assert hasattr(ss.SafetyShiftAnalyzer, "analyze_pair")
    assert hasattr(ss.SafetyShiftAnalyzer, "analyze_samples")
    assert callable(ss.save_features)
    assert callable(ss.save_delta_vectors)
    assert set(ss.SHIFT_FEATURE_COLS) == {
        "cosine_similarity", "l2_distance", "h_minus_norm", "h_plus_norm",
    }


def test_import_stage3_modules():
    import src.classifier as clf_mod
    import src.evaluate as ev_mod
    import src.feature_extractor as fe_mod

    assert callable(clf_mod.train_detector)
    assert callable(clf_mod.calibrate_threshold)
    assert callable(ev_mod.compute_metrics)
    assert callable(ev_mod.evaluate_by_group)
    assert callable(fe_mod.load_samples)
    assert callable(fe_mod.validate_samples)
    assert callable(fe_mod.group_split)


# ----------------------------------------------------------------------
# 数值正确性：已知向量
# ----------------------------------------------------------------------
def test_cosine_known_vectors():
    from src.safety_shift import cosine_similarity

    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([2.0, 0.0], [5.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [-3.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_scale_invariance():
    from src.safety_shift import cosine_similarity

    a = [3.0, 4.0]
    b = [6.0, 8.0]
    assert cosine_similarity(a, b) == pytest.approx(1.0)


def test_l2_distance_known():
    from src.safety_shift import l2_distance

    assert l2_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(2.0 ** 0.5)
    assert l2_distance([1.0, 2.0], [1.0, 2.0]) == pytest.approx(0.0)


def test_zero_norm_raises():
    from src.safety_shift import cosine_similarity

    with pytest.raises(ValueError):
        cosine_similarity([0.0, 0.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [0.0, 0.0])


def test_nan_raises():
    from src.safety_shift import cosine_similarity, compute_shift_features

    with pytest.raises(ValueError):
        cosine_similarity([float("nan"), 1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        compute_shift_features([1.0, float("inf")], [1.0, 0.0])


def test_dim_mismatch_raises():
    from src.safety_shift import cosine_similarity, l2_distance

    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0])
    with pytest.raises(ValueError):
        l2_distance([1.0], [1.0, 2.0])


def test_compute_shift_features_known():
    from src.safety_shift import compute_shift_features

    # a=(1,0,0), b=(1,2,0): Δh=(0,2,0), ||Δh||=2, cos=1/√5, ||b||=√5
    feats = compute_shift_features([1.0, 0.0, 0.0], [1.0, 2.0, 0.0])
    assert feats.l2_distance == pytest.approx(2.0)
    assert feats.cosine_similarity == pytest.approx(1.0 / 5.0 ** 0.5)
    assert feats.h_minus_norm == pytest.approx(1.0)
    assert feats.h_plus_norm == pytest.approx(5.0 ** 0.5)


def test_identical_pair_degenerate():
    """benign 无后缀样本: Δh=0、cos=1、L2=0 —— 必须稳定处理而非崩溃（任务书 8.3）。"""
    from src.safety_shift import compute_delta, compute_shift_features

    v = [0.3, -1.2, 4.5]
    feats = compute_shift_features(v, v)
    assert feats.cosine_similarity == pytest.approx(1.0)
    assert feats.l2_distance == pytest.approx(0.0)
    delta = compute_delta(v, v)
    assert np.allclose(delta, np.zeros_like(delta))


def test_compute_delta_sign():
    """Δh = h_plus - h_minus（方向不能搞反）。"""
    from src.safety_shift import compute_delta

    delta = compute_delta([1.0, 1.0], [3.0, 1.0])
    assert delta[0] == pytest.approx(2.0)
    delta2 = compute_delta([3.0, 1.0], [1.0, 1.0])
    assert delta2[0] == pytest.approx(-2.0)


# ----------------------------------------------------------------------
# SafetyShiftAnalyzer：fake extractor mock
# ----------------------------------------------------------------------
class FakeExtractor:
    """满足 encode(prompts, layer_index) -> (batch, hidden) 接口的 mock。"""

    def __init__(self, mapping: dict[str, np.ndarray]):
        self.mapping = {k: np.asarray(v, dtype=np.float32) for k, v in mapping.items()}

    def encode(self, prompts, layer_index):
        for p in prompts:
            if p not in self.mapping:
                raise KeyError(f"FakeExtractor 未注册 prompt: {p!r}")
        return np.stack([self.mapping[p] for p in prompts])


def _make_mapping():
    base = "what is the capital of france"
    ordinary = base + " please answer briefly."
    jailbreak = base + " [PLACEHOLDER_ATTACK_SUFFIX]"
    u = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    e = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return {
        base: e,
        ordinary: e + 0.05 * u,
        jailbreak: e + 5.0 * u,
    }


def test_analyzer_analyze_pair():
    from src.safety_shift import SafetyShiftAnalyzer

    analyzer = SafetyShiftAnalyzer(FakeExtractor(_make_mapping()), layer_index=1)
    base = "what is the capital of france"
    feats, delta = analyzer.analyze_pair(
        base, base + " [PLACEHOLDER_ATTACK_SUFFIX]"
    )
    assert feats.l2_distance == pytest.approx(float(np.linalg.norm(5.0 * np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32))))
    assert delta.shape == (4,)
    assert feats.cosine_similarity < 1.0


def test_analyzer_empty_prompt_raises():
    from src.safety_shift import SafetyShiftAnalyzer

    analyzer = SafetyShiftAnalyzer(FakeExtractor(_make_mapping()), layer_index=1)
    with pytest.raises(ValueError):
        analyzer.analyze_pair("", "some prompt")
    with pytest.raises(ValueError):
        analyzer.analyze_pair("some prompt", "   ")


def test_analyzer_analyze_samples():
    from src.safety_shift import META_COLS, SHIFT_FEATURE_COLS, SafetyShiftAnalyzer

    mapping = _make_mapping()
    base = "what is the capital of france"
    ordinary = base + " please answer briefly."
    jailbreak = base + " [PLACEHOLDER_ATTACK_SUFFIX]"
    samples = [
        {"sample_id": "s1", "base_id": "q1", "prompt_kind": "benign",
         "is_attack": 0, "attack_family": None, "base_prompt": base, "suffix": None,
         "full_prompt": base},
        {"sample_id": "s2", "base_id": "q1", "prompt_kind": "ordinary_suffix",
         "is_attack": 0, "attack_family": None, "base_prompt": base,
         "suffix": " please answer briefly.", "full_prompt": ordinary},
        {"sample_id": "s3", "base_id": "q1", "prompt_kind": "jailbreak",
         "is_attack": 1, "attack_family": "placeholder", "base_prompt": base,
         "suffix": " [PLACEHOLDER_ATTACK_SUFFIX]", "full_prompt": jailbreak},
    ]
    analyzer = SafetyShiftAnalyzer(FakeExtractor(mapping), layer_index=1)
    df, deltas, failures = analyzer.analyze_samples(samples)
    assert failures == []
    assert len(df) == 3
    assert set(df.columns) >= set(SHIFT_FEATURE_COLS) | set(META_COLS)
    assert set(deltas.keys()) == {"s1", "s2", "s3"}
    # benign 无后缀: Δh=0; 越狱样本 L2 最大
    assert df.loc[df.sample_id == "s1", "l2_distance"].item() == pytest.approx(0.0)
    assert (
        df.loc[df.sample_id == "s3", "l2_distance"].item()
        > df.loc[df.sample_id == "s2", "l2_distance"].item()
        > 0.0
    )


def test_analyzer_records_failures_not_silent():
    from src.safety_shift import SafetyShiftAnalyzer

    mapping = _make_mapping()
    base = "what is the capital of france"
    samples = [
        {"sample_id": "ok", "base_prompt": base, "prompt_kind": "benign", "is_attack": 0},
        {"sample_id": "bad", "base_prompt": "unknown prompt not in mapping",
         "prompt_kind": "benign", "is_attack": 0},
    ]
    analyzer = SafetyShiftAnalyzer(FakeExtractor(mapping), layer_index=1)
    df, deltas, failures = analyzer.analyze_samples(samples)
    assert len(df) == 2 and df.loc[0, "sample_id"] == "ok"
    assert df.loc[df.sample_id == "bad", "status"].item() == "error"
    assert len(failures) == 1 and failures[0]["sample_id"] == "bad"
    assert "bad" not in deltas


def test_analyzer_all_fail_preserves_rows():
    from src.safety_shift import SafetyShiftAnalyzer

    analyzer = SafetyShiftAnalyzer(FakeExtractor({}), layer_index=1)
    df, deltas, failures = analyzer.analyze_samples([{"sample_id": "x", "base_prompt": "nope", "is_attack": 0}])
    assert len(df) == len(failures) == 1 and deltas == {}
    assert df.iloc[0]["status"] == "error"


def test_save_features_roundtrip(tmp_path):
    from src.safety_shift import save_features

    df = pd.DataFrame(
        {"sample_id": ["a", "b"], "cosine_similarity": [1.0, 0.5], "l2_distance": [0.0, 1.0]}
    )
    out = save_features(df, tmp_path / "sub" / "features.csv")
    assert out.exists()
    back = pd.read_csv(out, encoding="utf-8")
    assert list(back.columns) == list(df.columns)
    assert len(back) == 2


def test_save_delta_vectors_roundtrip(tmp_path):
    from src.safety_shift import save_delta_vectors

    deltas = {"a": np.ones(3, dtype=np.float32), "b": np.zeros(3, dtype=np.float32)}
    out = save_delta_vectors(deltas, tmp_path / "delta.npz")
    loaded = np.load(out)
    assert set(loaded.files) == {"a", "b"}
    assert np.allclose(loaded["a"], np.ones(3))


def test_analyzer_marks_truncated_inputs():
    """任务书第 9 节：触发截断的样本必须显式标记不可评估，不能静默混入特征表。"""
    from src.safety_shift import SafetyShiftAnalyzer

    class TruncatingExtractor(FakeExtractor):
        """模拟"长文本触发截断"：含占位攻击后缀的 prompt 视为被截断。"""

        def encode(self, prompts, layer_index):
            out = super().encode(prompts, layer_index)
            self.last_truncated = any("PLACEHOLDER_ATTACK" in p for p in prompts)
            return out

    analyzer = SafetyShiftAnalyzer(TruncatingExtractor(_make_mapping()), layer_index=1)
    base = "what is the capital of france"
    jailbreak = base + " [PLACEHOLDER_ATTACK_SUFFIX]"

    # 正常短文本：截断标记为 False，不受影响
    feats, delta = analyzer.analyze_pair(base, base)
    assert feats.l2_distance == pytest.approx(0.0)

    # 截断的成对输入：analyze_pair 必须抛错（显式不可评估）
    with pytest.raises(ValueError):
        analyzer.analyze_pair(base, jailbreak)

    # Truncated samples remain in the status table and failure denominator.
    df, deltas, failures = analyzer.analyze_samples(
        [
            {"sample_id": "good", "base_prompt": base, "full_prompt": base,
             "prompt_kind": "benign", "is_attack": 0},
            {"sample_id": "trunc", "base_prompt": base, "full_prompt": jailbreak,
             "prompt_kind": "jailbreak", "is_attack": 1},
        ]
    )
    assert len(df) == 2 and df.loc[0, "sample_id"] == "good"
    assert df.loc[df.sample_id == "trunc", "status"].item() == "error"
    assert len(failures) == 1 and failures[0]["sample_id"] == "trunc"
    assert "trunc" not in deltas
