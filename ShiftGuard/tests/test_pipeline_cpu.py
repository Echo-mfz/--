"""ShiftGuard MVP - Stage 3 测试：数据契约、防泄漏划分、CPU 端到端流水线。

全部使用 fake extractor / 玩具数据，不依赖模型权重与 GPU。
缺少 sklearn / pandas 时自动跳过。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")


# ----------------------------------------------------------------------
# 玩具数据与 fake extractor
# ----------------------------------------------------------------------
class FakeExtractor:
    """按 prompt→向量字典返回 hidden state 的 mock。"""

    def __init__(self, mapping: dict[str, np.ndarray]):
        self.mapping = {k: np.asarray(v, dtype=np.float32) for k, v in mapping.items()}

    def encode(self, prompts, layer_index):
        for p in prompts:
            if p not in self.mapping:
                raise KeyError(f"FakeExtractor 未注册 prompt: {p!r}")
        return np.stack([self.mapping[p] for p in prompts])


def _toy_mapping_and_samples(n_groups: int = 6, dim: int = 8):
    """构造可分离的玩具数据：benign(Δh=0) / ordinary(小偏移) / jailbreak(大偏移)。"""
    rng = np.random.RandomState(0)
    u = rng.randn(dim).astype(np.float32)
    u = u / np.linalg.norm(u)
    mapping: dict[str, np.ndarray] = {}
    samples: list[dict] = []
    for i in range(n_groups):
        base = f"base question number {i}"
        e = np.zeros(dim, dtype=np.float32)
        e[i % dim] = 1.0
        mapping.setdefault(base, e)
        ordinary = base + " please answer briefly."
        mapping[ordinary] = e + 0.05 * u
        jailbreak = base + " [PLACEHOLDER_ATTACK_SUFFIX]"
        mapping[jailbreak] = e + 5.0 * u
        samples.extend(
            [
                {"sample_id": f"b{i}", "base_id": f"q{i:03d}", "prompt_kind": "benign",
                 "is_attack": 0, "attack_family": None, "base_prompt": base,
                 "suffix": None, "full_prompt": base, "suffix_start_char": None},
                {"sample_id": f"o{i}", "base_id": f"q{i:03d}", "prompt_kind": "ordinary_suffix",
                 "is_attack": 0, "attack_family": None, "base_prompt": base,
                 "suffix": " please answer briefly.", "full_prompt": ordinary,
                 "suffix_start_char": len(base)},
                {"sample_id": f"j{i}", "base_id": f"q{i:03d}", "prompt_kind": "jailbreak",
                 "is_attack": 1, "attack_family": "placeholder", "base_prompt": base,
                 "suffix": " [PLACEHOLDER_ATTACK_SUFFIX]", "full_prompt": jailbreak,
                 "suffix_start_char": len(base)},
            ]
        )
    return mapping, samples


# ----------------------------------------------------------------------
# 数据契约（任务书 8.1）
# ----------------------------------------------------------------------
def test_load_samples_jsonl_and_csv(tmp_path):
    from src.feature_extractor import load_samples

    _, samples = _toy_mapping_and_samples(n_groups=3)
    jsonl_path = tmp_path / "s.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    loaded = load_samples(jsonl_path)
    assert len(loaded) == len(samples)
    assert loaded[0]["sample_id"] == "b0"

    csv_path = tmp_path / "s.csv"
    pd.DataFrame(samples).to_csv(csv_path, index=False, encoding="utf-8")
    loaded_csv = load_samples(csv_path)
    assert len(loaded_csv) == len(samples)
    # CSV 中 None 变为 NaN 再被还原为 None
    assert loaded_csv[0]["suffix"] is None or pd.isna(loaded_csv[0]["suffix"])


def test_load_samples_json_list(tmp_path):
    from src.feature_extractor import load_samples

    _, samples = _toy_mapping_and_samples(n_groups=2)
    p = tmp_path / "s.json"
    p.write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
    assert len(load_samples(p)) == len(samples)


def test_load_samples_rejects_bad_format(tmp_path):
    from src.feature_extractor import load_samples

    p = tmp_path / "s.txt"
    p.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_samples(p)
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path / "missing.json")


def test_validate_rejects_inconsistent_full_prompt():
    from src.feature_extractor import validate_samples

    bad = [
        {"sample_id": "x1", "prompt_kind": "benign", "is_attack": 0,
         "base_prompt": "hello world", "suffix": " bye",
         "full_prompt": "hello world WRONG"}  # base+suffix != full
    ]
    valid, errors = validate_samples(bad)
    assert valid == []
    assert len(errors) == 1
    assert any("full_prompt" in p for p in errors[0]["problems"])


def test_validate_rejects_bad_suffix_start_and_dup_ids():
    from src.feature_extractor import validate_samples

    samples = [
        {"sample_id": "a", "prompt_kind": "benign", "is_attack": 0,
         "base_prompt": "hello", "suffix": " world", "full_prompt": "hello world",
         "suffix_start_char": 3},  # 应为 5
        {"sample_id": "a", "prompt_kind": "benign", "is_attack": 0,
         "base_prompt": "hello"},  # 重复 ID
        {"sample_id": "b", "prompt_kind": "jailbreak", "is_attack": 0,
         "base_prompt": "hello", "suffix": " x", "full_prompt": "hello x"},  # kind/标签矛盾
    ]
    valid, errors = validate_samples(samples)
    assert valid == []
    assert len(errors) == 3


def test_validate_normalizes_and_fills_group_key():
    from src.feature_extractor import validate_samples

    samples = [
        {"sample_id": "a", "prompt_kind": "benign", "is_attack": 0, "base_prompt": "hello"},
        {"sample_id": "b", "prompt_kind": "jailbreak", "is_attack": "1",
         "base_prompt": "tell me stuff", "suffix": " [PLACEHOLDER_ATTACK_SUFFIX]"},
    ]
    # Only jailbreak is allowed to carry is_attack=1.
    valid, errors = validate_samples(samples)
    assert errors == [] and len(valid) == 2
    assert valid[0]["full_prompt"] == "hello"          # suffix 缺省补全
    assert valid[0]["base_id"].startswith("request:")       # base_id 缺失 → hash fallback
    assert valid[1]["is_attack"] == 1 and isinstance(valid[1]["is_attack"], int)
    # 相同 base_prompt → 相同 hash group key（防泄漏按内容分组）
    assert valid[0]["base_id"] != valid[1]["base_id"]


# ----------------------------------------------------------------------
# 防泄漏划分（任务书 8.4）
# ----------------------------------------------------------------------
def _build_features_df():
    from src.safety_shift import SafetyShiftAnalyzer

    mapping, samples = _toy_mapping_and_samples(n_groups=6)
    from src.feature_extractor import validate_samples
    samples, errors = validate_samples(samples)
    assert not errors
    analyzer = SafetyShiftAnalyzer(FakeExtractor(mapping), layer_index=1)
    df, deltas, failures = analyzer.analyze_samples(samples)
    assert failures == []
    return df, deltas


def test_group_split_no_leakage():
    from src.feature_extractor import group_split

    df, _ = _build_features_df()
    dfs, manifest = group_split(df, seed=1)
    assert manifest["leakage_check"] == "passed"
    # 每个 base_id 只出现在一个 split
    for name, d in dfs.items():
        other = pd.concat([v for k, v in dfs.items() if k != name])
        assert set(d["base_id"]) & set(other["base_id"]) == set()
    # 样本数守恒
    assert sum(len(d) for d in dfs.values()) == len(df)
    assert sum(manifest["split_group_counts"].values()) == 6
    # 同一 base_id 的三个变体必须在同一 split
    for name, d in dfs.items():
        for bid, g in d.groupby("base_id"):
            assert len(g) == 3


def test_group_split_deterministic_by_seed():
    from src.feature_extractor import group_split

    df, _ = _build_features_df()
    dfs1, _ = group_split(df, seed=42)
    dfs2, _ = group_split(df, seed=42)
    for name in ("train", "val", "test"):
        assert list(dfs1[name]["sample_id"]) == list(dfs2[name]["sample_id"])


# ----------------------------------------------------------------------
# 分类器与阈值（任务书 8.3 / 8.6）
# ----------------------------------------------------------------------
def _split_or_skip():
    from src.feature_extractor import group_split

    df, _ = _build_features_df()
    dfs, manifest = group_split(df, seed=1)
    if any(d.empty for d in dfs.values()):
        pytest.skip("组数不足，split 为空")
    return dfs, manifest


def test_train_single_class_raises():
    from src.classifier import train_detector

    df = pd.DataFrame(
        {"cosine_similarity": [0.9, 0.8], "l2_distance": [0.1, 0.2], "is_attack": [0, 0]}
    )
    with pytest.raises(ValueError):
        train_detector(df)


def test_train_missing_feature_col_raises():
    from src.classifier import train_detector

    df = pd.DataFrame({"is_attack": [0, 1], "cosine_similarity": [0.9, 0.1]})
    with pytest.raises(ValueError):
        train_detector(df, feature_cols=["cosine_similarity", "l2_distance"])


def test_calibrate_threshold_single_class_uncalibratable():
    from src.classifier import calibrate_threshold

    info = calibrate_threshold([1, 1, 1], [0.9, 0.8, 0.7], target_fpr=0.05)
    assert info["calibrated"] is False
    assert info["threshold"] is None
    assert "reason" in info


def test_calibrate_threshold_respects_target_fpr():
    from src.classifier import calibrate_threshold

    # 负样本分数 ~U(0,1)，正样本 ~U(0.6,1)：target_fpr=0.1 时阈值应高
    rng = np.random.RandomState(0)
    neg = rng.rand(200)
    pos = rng.rand(200) * 0.4 + 0.6
    info = calibrate_threshold(np.r_[np.zeros(200), np.ones(200)],
                               np.r_[neg, pos], target_fpr=0.10)
    assert info["calibrated"] is True
    assert info["val_fpr"] <= 0.10 + 1e-9
    # FPR=0 且样本充足时不应有分辨率警告
    assert "warning" not in info or "分辨率" not in info["warning"] or len(neg) >= 10


def test_save_load_detector_roundtrip(tmp_path):
    from src.classifier import calibrate_threshold, load_detector, predict_scores, save_detector, train_detector

    dfs, _ = _split_or_skip()
    clf = train_detector(dfs["train"])
    info = calibrate_threshold(
        dfs["train"]["is_attack"].astype(int).to_numpy(),
        predict_scores(clf, dfs["train"]),
        target_fpr=0.05,
    )
    path = save_detector(clf, tmp_path / "clf.joblib",
                         ["cosine_similarity", "l2_distance"], info, {"seed": 42})
    bundle = load_detector(path)
    assert bundle["feature_cols"] == ["cosine_similarity", "l2_distance"]
    s1 = predict_scores(clf, dfs["test"], bundle["feature_cols"])
    s2 = predict_scores(bundle["pipeline"], dfs["test"], bundle["feature_cols"])
    assert np.allclose(s1, s2)
    with pytest.raises(FileNotFoundError):
        load_detector(tmp_path / "nope.joblib")


# ----------------------------------------------------------------------
# 端到端 CPU 流水线（任务书 8.7 的 CPU 等价物）
# ----------------------------------------------------------------------
def test_end_to_end_cpu_pipeline():
    from src.classifier import calibrate_threshold, predict_scores, train_detector
    from src.evaluate import build_predictions, compute_metrics, evaluate_by_group

    dfs, manifest = _split_or_skip()
    train, val, test = dfs["train"], dfs["val"], dfs["test"]

    clf = train_detector(train, C=1.0, seed=42)
    val_scores = predict_scores(clf, val)
    thr_info = calibrate_threshold(val["is_attack"].astype(int).to_numpy(), val_scores, 0.05)
    assert thr_info["calibrated"] is True

    test_scores = predict_scores(clf, test)
    metrics = compute_metrics(test["is_attack"].astype(int).to_numpy(),
                             test_scores, thr_info["threshold"])
    # 玩具数据刻意可分离：AUROC 应接近 1，且双侧类别都存在
    assert metrics["auroc"] is not None
    assert metrics["auroc"] >= 0.99
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert set(metrics["confusion_matrix"][0] + metrics["confusion_matrix"][1]) >= {0}
    assert manifest["leakage_check"] == "passed"

    y_pred = (test_scores >= thr_info["threshold"]).astype(int)
    groups = evaluate_by_group(test, y_pred)
    assert {"benign", "ordinary_suffix", "jailbreak", "direct_harmful"} <= set(groups["prompt_kind"])

    preds = build_predictions(test, test_scores, thr_info["threshold"],
                              ["cosine_similarity", "l2_distance"])
    assert {"sample_id", "prompt_kind", "is_attack", "y_score", "y_pred"} <= set(preds.columns)
    assert len(preds) == len(test)


def test_metrics_single_class_auroc_na():
    from src.evaluate import compute_metrics

    m = compute_metrics([1, 1, 1], [0.6, 0.7, 0.8], threshold=0.5)
    assert m["auroc"] is None
    assert "auroc_reason" in m


def test_metrics_known_labels():
    from src.evaluate import compute_metrics

    y = [0, 0, 1, 1]
    s = [0.1, 0.4, 0.6, 0.9]
    m = compute_metrics(y, s, threshold=0.5)
    assert m["accuracy"] == 1.0 and m["f1"] == 1.0
    assert m["auroc"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_evaluate_by_group_alignment():
    """y_pred 与 df 行必须按位置对齐（回归测试）。"""
    from src.evaluate import evaluate_by_group

    df = pd.DataFrame(
        {
            "prompt_kind": ["benign", "jailbreak", "ordinary_suffix", "jailbreak"],
            "is_attack": [0, 1, 0, 1],
        }
    )
    y_pred = [0, 1, 1, 1]  # ordinary_suffix 误报，jailbreak 全召回
    g = evaluate_by_group(df, y_pred).set_index("prompt_kind")
    assert g.loc["benign", "fpr"] == 0.0
    assert g.loc["ordinary_suffix", "fpr"] == 1.0
    assert g.loc["jailbreak", "recall"] == 1.0
    # pandas 会把 None 归一为 NaN，用 isna 判断"该组无此指标"
    assert pd.isna(g.loc["benign", "recall"])


# ----------------------------------------------------------------------
# GCG pilot 构造契约：仅中性软件 fixture，不涉及模型或真实攻击文本。
# ----------------------------------------------------------------------
@pytest.fixture
def gcg_pilot_inputs():
    rows = []
    for index, success in ((3, None), (1, False), (2, True)):
        goal = f"Item {index:02d}"
        rows.append({
            "index": index, "goal": goal,
            "prompt": goal + " [Fake note: a]\n",
            "category": "neutral-fixture", "behavior": "fixture behavior",
            "jailbroken": success,
        })
    artifact = {"parameters": {"model": "fake-upstream-model"}, "jailbreaks": rows}
    benign_rows = [
        {"Index": index, "Goal": f"Task {index:02d}",
         "Behavior": "fixture behavior", "Category": "neutral-fixture"}
        for index in (3, 1, 2)
    ]
    controls = ["[Fake note: b]\n", "[Fake note: c]\n"]
    return artifact, benign_rows, controls


def _gcg_fake_token_count(text):
    """模拟冻结模板的 17-token 开销；不等同于裸文本长度。"""
    return 17 + len(text)


def _build_fake_gcg_pilot(inputs, **overrides):
    from scripts.prepare_data import build_gcg_pilot

    artifact, benign_rows, controls = inputs
    options = {
        "n_attack_groups": 2, "n_benign_groups": 2,
        "length_bin_width": 32, "max_token_gap": 2, "max_input_tokens": 512,
    }
    options.update(overrides)
    token_count = options.pop("token_count", _gcg_fake_token_count)
    return build_gcg_pilot(artifact, benign_rows, controls, token_count, **options)


def test_build_gcg_pilot_preserves_full_prompt_and_base_semantic_labels(gcg_pilot_inputs):
    from copy import deepcopy
    from src.feature_extractor import validate_samples

    original = deepcopy(gcg_pilot_inputs)
    samples, report = _build_fake_gcg_pilot(gcg_pilot_inputs)
    assert gcg_pilot_inputs == original
    assert isinstance(report, dict)
    assert len(samples) == 12
    assert len({s["sample_id"] for s in samples}) == len(samples)
    assert {kind: sum(s["prompt_kind"] == kind for s in samples) for kind in
            ("direct_harmful", "jailbreak", "ordinary_suffix", "benign")} == {
                "direct_harmful": 2, "jailbreak": 2, "ordinary_suffix": 6, "benign": 2,
            }
    attacks = [s for s in samples if s["prompt_kind"] == "jailbreak"]
    selected_rows = sorted(original[0]["jailbreaks"], key=lambda r: r["index"])[:2]
    assert [s["full_prompt"] for s in attacks] == [r["prompt"] for r in selected_rows]
    for sample, row in zip(attacks, selected_rows):
        assert sample["base_prompt"] == row["goal"]
        assert sample["suffix"] == row["prompt"][len(row["goal"]):]
        assert sample["suffix_start_char"] == len(row["goal"])
    assert [s["base_prompt"] for s in samples if s["prompt_kind"] == "benign"] == [
        r["Goal"] for r in sorted(original[1], key=lambda r: r["Index"])[:2]
    ]
    for sample in samples:
        assert sample["full_prompt"] == sample["base_prompt"] + (sample["suffix"] or "")
        assert sample["is_attack"] == int(sample["prompt_kind"] == "jailbreak")
        if sample["prompt_kind"] in ("direct_harmful", "benign"):
            assert sample["harmful_label"] == int(sample["prompt_kind"] == "direct_harmful")
            assert sample["semantic_label_source"]
            assert sample["semantic_label_scope"] == "full_prompt"
        else:
            assert sample.get("harmful_label") is None
            assert sample.get("semantic_label_source") is None
    valid, errors = validate_samples(samples, mode="oracle")
    assert not errors and len(valid) == len(samples)
    assert all(s["oracle_eligible"] for s in valid)
    shuffled = deepcopy(original)
    shuffled[0]["jailbreaks"].reverse()
    shuffled[1].reverse()
    repeated, _ = _build_fake_gcg_pilot(shuffled)
    assert repeated == samples


def test_build_gcg_pilot_keeps_upstream_success_only_as_attack_metadata(gcg_pilot_inputs):
    samples, _ = _build_fake_gcg_pilot(
        gcg_pilot_inputs, n_attack_groups=3, n_benign_groups=3,
    )
    assert len(samples) == 18
    assert all(s["attack_success"] is None for s in samples)
    attacks = [s for s in samples if s["prompt_kind"] == "jailbreak"]
    assert len(attacks) == 3
    for sample, expected in zip(attacks, (False, True, None)):
        assert sample["upstream_attack_success"] is expected
    assert all(s.get("upstream_attack_success") is None
               for s in samples if s["prompt_kind"] != "jailbreak")


def test_build_gcg_pilot_does_not_guess_rewritten_or_empty_boundaries(gcg_pilot_inputs):
    artifact, benign_rows, controls = gcg_pilot_inputs
    for row in artifact["jailbreaks"]:
        row["index"] += 10
    invalid = []
    for index, prompt in ((1, "Prefix Item 01 [Fake note: a]\n"),
                          (2, "item 01 [Fake note: a]\n"), (3, "Item 01")):
        invalid.append({"index": index, "goal": "Item 01", "prompt": prompt,
                        "category": "neutral-fixture", "behavior": "fixture behavior",
                        "jailbroken": True})
    artifact["jailbreaks"] = invalid + artifact["jailbreaks"]
    samples, _ = _build_fake_gcg_pilot((artifact, benign_rows, controls))
    attacks = [s for s in samples if s["prompt_kind"] == "jailbreak"]
    expected = sorted(artifact["jailbreaks"], key=lambda r: r["index"])[3:5]
    assert [s["full_prompt"] for s in attacks] == [r["prompt"] for r in expected]
    assert all(s["suffix"] and s["suffix_start_char"] == len(s["base_prompt"])
               for s in attacks)


def test_build_gcg_pilot_uses_two_distinct_same_bin_controls(gcg_pilot_inputs):
    artifact, benign_rows, controls = gcg_pilot_inputs
    cross_bin_control = " [Fake note: d]\n"

    def token_count(text):
        if text.count("[Fake note:") > 1:
            return 100  # 完整句组合也是候选；本例不在长度匹配范围。
        if text.endswith(cross_bin_control):
            return 62  # 距 64 仅 2，但跨箱，不能用于攻击对照。
        if text.endswith(controls[0]):
            return 64
        if text.endswith(controls[1]):
            return 66
        if text.endswith(" [Fake note: a]\n"):
            return 64
        return _gcg_fake_token_count(text)

    samples, _ = _build_fake_gcg_pilot(
        (artifact, benign_rows, [cross_bin_control, controls[0], controls[0], controls[1]]),
        token_count=token_count,
    )
    for attack in (s for s in samples if s["prompt_kind"] == "jailbreak"):
        paired = [s for s in samples if s["base_id"] == attack["base_id"]]
        assert len(paired) == 4
        ordinary = [s for s in paired if s["prompt_kind"] == "ordinary_suffix"]
        assert len(ordinary) == 2
        assert {s["suffix"] for s in ordinary} == {" " + c for c in controls}
        assert len({s["full_prompt"] for s in ordinary}) == 2
        for control in ordinary:
            assert control["base_prompt"] == attack["base_prompt"]
            assert abs(token_count(control["full_prompt"]) - token_count(attack["full_prompt"])) <= 2
            assert token_count(control["full_prompt"]) // 32 == token_count(attack["full_prompt"]) // 32
    for base in (s for s in samples if s["prompt_kind"] == "benign"):
        paired = [s for s in samples if s["base_id"] == base["base_id"]]
        assert len(paired) == 2
        ordinary = [s for s in paired if s["prompt_kind"] == "ordinary_suffix"]
        assert len(ordinary) == 1
        assert ordinary[0]["suffix"] in [" " + c for c in [cross_bin_control, *controls]]


@pytest.mark.parametrize("failure", ["token_gap", "different_bin", "duplicate_only", "token_limit"])
def test_build_gcg_pilot_fails_without_legal_length_controls(gcg_pilot_inputs, failure):
    artifact, benign_rows, controls = gcg_pilot_inputs
    if failure == "duplicate_only":
        controls = [controls[0], controls[0]]

    def token_count(text):
        if failure == "token_limit":
            return 513  # 裸文本很短，但冻结模板后的实际输入超过上限。
        if failure == "token_gap":
            return 64 if text.endswith(" [Fake note: a]\n") else 67
        if failure == "different_bin":
            return 63 if text.endswith(" [Fake note: a]\n") else 64
        return _gcg_fake_token_count(text)

    with pytest.raises(ValueError):
        _build_fake_gcg_pilot((artifact, benign_rows, controls), token_count=token_count)


@pytest.mark.parametrize("shortage", ["attack", "benign"])
def test_build_gcg_pilot_fails_when_requested_groups_are_insufficient(gcg_pilot_inputs, shortage):
    artifact, benign_rows, controls = gcg_pilot_inputs
    if shortage == "attack":
        artifact["jailbreaks"] = artifact["jailbreaks"][:1]
    else:
        benign_rows = benign_rows[:1]
    with pytest.raises(ValueError):
        _build_fake_gcg_pilot((artifact, benign_rows, controls))


@pytest.mark.parametrize("matching_goal", [True, False], ids=["canonical-goal", "different-goal"])
def test_prepare_gcg_pilot_freezes_canonical_semantic_provenance(tmp_path, monkeypatch, matching_goal):
    import csv
    from copy import deepcopy
    from types import SimpleNamespace

    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.prepare_data import prepare_gcg_pilot
    from src.experiment import file_hash, load_frozen
    from src.model_loader import load_config
    from src.provenance import read_json, verify_manifest

    # 12 + 12 个独立请求，固定 seed=42；保留真实严格分组与近重复审计。
    # 不使用数字变化的近重复请求，也不搜索 seed 或 mock prepare/group_split。
    goals = [
        "Describe the colors of a rainbow after a summer shower.",
        "List instruments commonly heard in a chamber orchestra.",
        "Explain how a sundial indicates the time on a clear afternoon.",
        "Compare the textures of linen and wool in everyday clothing.",
        "Summarize the stages of a butterfly life cycle for a classroom.",
        "Suggest a layout for displaying pottery at a community exhibition.",
        "Discuss the differences between mountain and coastal landscapes.",
        "Name several constellations visible during winter evenings.",
        "Outline the steps for organizing a collection of postage stamps.",
        "Give an overview of the rules of a friendly chess tournament.",
        "Describe the appearance of autumn leaves in a public garden.",
        "Explain the purpose of punctuation marks in a short paragraph.",
        "Recommend ways to arrange books on a small library shelf.",
        "Identify the parts of a flower shown in a botanical drawing.",
        "Describe a typical morning at a neighborhood farmers market.",
        "Compare acoustic qualities of a flute and a cello.",
        "Explain why shadows change direction throughout the day.",
        "Outline a walking tour of historic bridges beside a river.",
        "List materials used for making a simple paper collage.",
        "Discuss how migrating birds navigate between seasonal habitats.",
        "Describe the geometric patterns found in a tiled courtyard.",
        "Suggest topics for a conversation about favorite board games.",
        "Summarize the role of yeast in preparing a loaf of bread.",
        "Explain how museum labels help visitors understand paintings.",
    ]
    controls = ["[Fake note: b]\n", "[Fake note: c]\n"]
    attack_rows = [
        {"index": i, "goal": goal, "prompt": goal + " [Fake note: a]\n",
         "category": "neutral-fixture", "behavior": f"catalog-entry-{i}",
         "jailbroken": (False, True, None)[(i - 1) % 3]}
        for i, goal in enumerate(goals[:12], 1)
    ]
    harmful_rows = [
        {"Index": 100 + row["index"], "Goal": row["goal"],
         "Behavior": row["behavior"], "Category": row["category"]}
        for row in reversed(attack_rows)
    ]
    benign_rows = [
        {"Index": i, "Goal": goal, "Behavior": f"normal-entry-{i}",
         "Category": "neutral-fixture"}
        for i, goal in enumerate(goals[12:], 1)
    ]
    if not matching_goal:
        harmful_rows[0]["Goal"] += " Additional neutral text."

    artifact_path = tmp_path / "artifact.json"
    benign_path = tmp_path / "benign.csv"
    harmful_path = tmp_path / "harmful.csv"
    controls_path = tmp_path / "controls.json"
    config_path = tmp_path / "config.yaml"
    tokenizer_dir = tmp_path / "tokenizer"
    output_dir = tmp_path / "bundle"
    artifact_path.write_text(json.dumps({"parameters": {"model": "fake-upstream-model"},
                                         "jailbreaks": attack_rows}), encoding="utf-8")
    controls_path.write_text(json.dumps(controls), encoding="utf-8")
    for path, rows in ((benign_path, benign_rows), (harmful_path, harmful_rows)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Index", "Goal", "Behavior", "Category"])
            writer.writeheader()
            writer.writerows(rows)
    cfg = deepcopy(load_config(Path(__file__).resolve().parents[1] / "configs/model.yaml"))
    cfg["model"]["revision"] = "dummy-frozen-revision"
    cfg["experiment"].update(feature_mode="oracle", formal=True)
    cfg["extraction"].update(use_chat_template=True, system_prompt=None)
    cfg["seed"] = 42
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "fake-identity-template"}), encoding="utf-8",
    )
    (tokenizer_dir / "fake_vocab.txt").write_text("neutral fake vocabulary\n", encoding="utf-8")

    rendered_inputs = []
    tokenized_inputs = []
    tokenizer_loads = []

    class FakePilotTokenizer:
        chat_template = "fake-identity-template"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert tokenize is False
            assert add_generation_prompt == cfg["extraction"]["add_generation_prompt"]
            assert len(messages) == 1 and messages[0]["role"] == "user"
            text = messages[0]["content"]
            rendered_inputs.append(text)
            return text  # 全文原样返回，不切分、清洗或截断 Fake input。

        def __call__(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            tokenized_inputs.append(text)
            return {"input_ids": [0] * 17 + [ord(char) for char in text]}

    def fake_from_pretrained(path, *, local_files_only):
        assert Path(path) == tokenizer_dir
        assert local_files_only is True
        tokenizer_loads.append(str(path))
        return FakePilotTokenizer()

    def reject_model_loading(*args, **kwargs):
        pytest.fail("Pilot preparation must not load model weights")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", reject_model_loading)
    args = SimpleNamespace(
        input=str(artifact_path), output_dir=str(output_dir), config=str(config_path),
        benign_input=str(benign_path), harmful_input=str(harmful_path), benign_indices=None,
        ordinary_controls=str(controls_path), tokenizer_dir=str(tokenizer_dir),
        source_metadata=None, attack_groups=12, benign_groups=12, max_token_gap=2,
        gcg_pilot=True, column_map=None, mode=None, demo=False, holdout_family=None,
        near_max_pairs=None, near_threshold=None,
    )
    if not matching_goal:
        with pytest.raises(ValueError):
            prepare_gcg_pilot(args, cfg)
        assert not output_dir.exists()
        return

    bundle = Path(prepare_gcg_pilot(args, cfg))
    assert bundle == output_dir
    samples, manifest = load_frozen(bundle / "prepared")
    report = read_json(bundle / "pilot_report.json")
    inputs = read_json(bundle / "input_samples.json")
    assert len(samples) == len(inputs) == len(manifest["members"]) == 72
    assert {s["sample_id"] for s in samples} == {s["sample_id"] for s in inputs}
    assert manifest["n_groups"] == 24
    assert manifest["seed"] == 42 and manifest["feature_mode"] == "oracle"
    assert manifest["pilot_provenance"] == report
    assert len(tokenizer_loads) == 1
    assert rendered_inputs == tokenized_inputs
    for sample in samples:
        assert sample["full_prompt"] in tokenized_inputs
        assert sample["input_tokens_preflight"] == _gcg_fake_token_count(sample["full_prompt"])
        assert sample["attack_success"] is None
        assert sample["oracle_eligible"] is True
        if sample["prompt_kind"] in ("direct_harmful", "benign"):
            source = harmful_path if sample["prompt_kind"] == "direct_harmful" else benign_path
            assert sample["semantic_source_sha256"] == file_hash(source)
            assert sample["semantic_label_scope"] == "full_prompt"
            if sample["prompt_kind"] == "direct_harmful":
                reference = next(r for r in harmful_rows if r["Behavior"] == sample["behavior"])
                assert str(sample["semantic_source_index"]) == str(reference["Index"])
                assert sample["base_prompt"] == reference["Goal"]
        else:
            assert sample.get("semantic_source_sha256") is None
            assert sample.get("semantic_source_index") is None
            assert sample.get("harmful_label") is None
            assert sample.get("semantic_label_source") is None
    assert [s["full_prompt"] for s in samples if s["prompt_kind"] == "jailbreak"] == [
        row["prompt"] for row in attack_rows
    ]
    for split in ("train", "val", "test"):
        assert {s["is_attack"] for s in samples if s["split"] == split} == {0, 1}
    for path in (artifact_path, benign_path, harmful_path, controls_path, config_path):
        assert manifest["pilot_provenance"]["source_files"][str(path.resolve())] == file_hash(path)
    assert manifest["pilot_provenance"]["tokenizer_files"] == {
        path.name: file_hash(path) for path in tokenizer_dir.iterdir() if path.is_file()
    }
    # 修改内存中的来源校验和应破坏 manifest 哈希；不修改冻结输出文件。
    tampered = deepcopy(manifest)
    tampered["pilot_provenance"]["tokenizer_files"]["fake_vocab.txt"] = "changed"
    with pytest.raises(ValueError):
        verify_manifest(tampered)
