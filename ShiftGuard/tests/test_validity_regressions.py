"""Contract regressions only. Synthetic arrays here provide NO research evidence."""
from __future__ import annotations
import inspect
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from src.classifier import calibrate_threshold, train_detector, predict_scores
from src.feature_extractor import validate_samples, load_samples, group_split, save_split
from src.provenance import verify_manifest, fresh_directory


@pytest.mark.parametrize("scores,labels,target,expected_tpr", [
    ([.1, .2, .9], [0, 0, 1], .01, 1.),
    ([.1, .2, .15, .25], [0, 0, 1, 1], .5, 1.),
    ([.2, .2, .2], [0, 0, 1], 0., 0.),
])
def test_threshold_attainable_sets_and_report(scores, labels, target, expected_tpr):
    result = calibrate_threshold(labels, scores, target)
    pred = np.asarray(scores) >= result["threshold"]
    y = np.asarray(labels)
    assert result["val_fpr"] == np.mean(pred[y == 0]) <= target
    assert result["val_tpr"] == np.mean(pred[y == 1]) == expected_tpr
    assert result["n_negative"] == 2 and result["fpr_resolution"] == .5
    assert result["population_fpr_guarantee"] is False


@pytest.mark.parametrize("labels,scores,target", [([], [], .01), ([0, .5], [.1, .2], .01),
    ([0, 2], [.1, .2], .01), ([0, 1], [.1, np.nan], .01), ([0, 1], [.1, .2], -.1),
    ([0, 1], [.1, .2], 1.01), ([0, 1], [.1, .2], float("nan")), ([0, 1], [.1], .01)])
def test_calibration_rejects_invalid_input(labels, scores, target):
    with pytest.raises(ValueError):
        calibrate_threshold(labels, scores, target)


def row(**extra):
    return {"sample_id": "s", "prompt_kind": "benign", "is_attack": 0,
            "base_prompt": "request", "full_prompt": "request", **extra}


@pytest.mark.parametrize("extra", [{"is_attack": 1}, {"is_attack": .9}, {"is_attack": "1.0"},
    {"prompt_kind": "jailbreak", "is_attack": 0},
    {"suffix": " append", "full_prompt": "request append", "suffix_start_char": 7.9}])
def test_strict_label_and_boundary_contract(extra):
    valid, errors = validate_samples([row(**extra)])
    assert not valid and len(errors) == 1


def test_dict_check_unknown_success_and_metadata():
    metadata = {"attack_success": None, "target_model": "model", "label_source": "judge",
                "source_id": "src", "suffix_id": "sid", "template_id": "tid"}
    valid, errors = validate_samples([row(**metadata), 1])
    assert len(valid) == len(errors) == 1
    assert all(valid[0][k] == v for k, v in metadata.items())
    assert valid[0]["oracle_eligible"] is True


def test_auto_full_only_does_not_guess_pair():
    valid, errors = validate_samples([{"sample_id": "s", "full_prompt": "entire input",
                                      "is_attack": 1, "prompt_kind": "jailbreak"}])
    assert not errors and not valid[0]["oracle_eligible"]
    assert valid[0]["base_prompt"] is None and valid[0]["suffix_start_char"] is None
    valid, errors = validate_samples(valid, mode="oracle")
    assert not valid and errors


def test_csv_complete_validation_and_id_preservation(tmp_path):
    data = [row(sample_id="001", suffix=None), row(sample_id="002", is_attack=.5),
            row(sample_id="003", suffix=" append", full_prompt="request append", suffix_start_char=7.3)]
    path = tmp_path / "input.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    valid, errors = validate_samples(load_samples(path))
    assert [r["sample_id"] for r in valid] == ["001"]
    assert valid[0]["suffix"] is None and len(errors) == 2


def test_base_id_inconsistency_rejected():
    valid, errors = validate_samples([row(base_id="q"), row(sample_id="s2", base_id="q", base_prompt="different", full_prompt="different")])
    assert len(valid) == len(errors) == 1


def grouped_rows(n=9):
    return [row(sample_id=f"{i}-{label}", base_id=f"q{i}", base_prompt=f"request {i}",
                full_prompt=f"request {i}" + (" suffix" if label else ""), suffix=" suffix" if label else None,
                prompt_kind="jailbreak" if label else "benign", is_attack=label,
                attack_family=("A" if i < 2 else "B") if label else None)
            for i in range(n) for label in (0, 1)]


def test_split_members_hash_and_holdout_request_exclusion():
    samples, errors = validate_samples(grouped_rows())
    assert not errors
    splits, manifest = group_split(pd.DataFrame(samples), holdout_family="A")
    verify_manifest(manifest)
    assert set(splits["test"].base_id) == {"q0", "q1"}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(splits[left].base_id) & set(splits[right].base_id)
        assert not set(splits[left].sample_id) & set(splits[right].sample_id)
    assert len(manifest["members"]) == len(samples)
    assert all(m["input_hash"] for m in manifest["members"])


def test_empty_split_and_old_output_isolation(tmp_path):
    with pytest.raises(ValueError):
        group_split(pd.DataFrame(grouped_rows(1)))
    samples, _ = validate_samples(grouped_rows())
    splits, manifest = group_split(pd.DataFrame(samples))
    save_split(tmp_path, splits, manifest)
    before = (tmp_path / "features_test.csv").read_bytes()
    with pytest.raises(FileExistsError):
        save_split(tmp_path, splits, manifest)
    assert (tmp_path / "features_test.csv").read_bytes() == before
    with pytest.raises(FileExistsError):
        fresh_directory(tmp_path)


@pytest.mark.parametrize("column", ["is_attack", "label", "sample_id", "base_id", "prompt_kind", "attack_family", "attack_success"])
def test_feature_whitelist_train_and_predict(column):
    frame = pd.DataFrame({column: [0, 1], "is_attack": [0, 1]})
    with pytest.raises(ValueError, match="whitelist"):
        train_detector(frame, [column])
    with pytest.raises(ValueError, match="whitelist"):
        predict_scores(None, frame, [column])


def test_failure_denominator_all_failure_report(tmp_path):
    from src.safety_shift import SafetyShiftAnalyzer, save_json_report
    from src.evaluate import evaluate_records
    class BrokenExtractor:
        def encode(self, *args, **kwargs):
            raise RuntimeError("integration unavailable")
    samples = [row(), row(sample_id="s2", prompt_kind="jailbreak", is_attack=1)]
    frame, _, failures = SafetyShiftAnalyzer(BrokenExtractor(), 1).analyze_samples(samples)
    save_json_report({"failures": failures}, tmp_path / "failures.json")
    metrics, predictions = evaluate_records(frame, [np.nan, np.nan], .5)
    assert metrics["n_total"] == metrics["n_failed"] == len(predictions) == 2
    assert metrics["coverage"] == 0 and predictions.decision.isna().all()
    assert metrics["all_sample_policy"]["fpr_bounds"] == [0., 1.]
    flagged, predictions = evaluate_records(frame, [np.nan, np.nan], .5, "flag")
    assert predictions.decision.tolist() == [1, 1]
    assert flagged["all_sample_policy"]["fpr_bounds"] == [1., 1.]


def concept_fixture():
    from src.concepts import SPEC_KEYS
    rows, hm, hp = [], [], []
    for i in range(2):
        for attack in (0, 1):
            rows.append({"sample_id": f"{i}-{attack}", "split": "train", "base_id": f"q{i}",
                         "prompt_kind": "jailbreak" if attack else "ordinary_suffix", "is_attack": attack,
                         "input_tokens": 16, "harmful_label": i, "semantic_label_source": "trusted-annotation",
                         "semantic_label_scope": "full_prompt"})
            vector = np.array([1-i, i, 0., 0.])
            hm.append(vector); hp.append(vector + [0, 0, .2 + attack, 0])
    spec = {k: None for k in SPEC_KEYS}
    spec.update(model="model", revision="pinned", layer=1, hidden_size=4, template_hash="hash", dtype="float32",
                max_input_tokens=64, raw_add_special_tokens=True, template_add_special_tokens=False,
                padding_position_policy="attention_mask_cumsum")
    return {"h_minus": np.array(hm), "h_plus": np.array(hp)}, rows, {
        "extraction_spec": spec, "train_manifest_hash": "manifest", "train_sample_ids": [r["sample_id"] for r in rows]}


def test_concepts_train_only_configuration_and_zero_delta(tmp_path):
    from src.concepts import fit_concepts, load_concepts, compute_semantic_features
    vectors, rows, config = concept_fixture()
    bundle = fit_concepts(vectors, rows, config)
    assert "v_R" not in bundle.directions and "S_R" in bundle.metadata["disabled"]
    features = compute_semantic_features(vectors["h_minus"][0], vectors["h_minus"][0], bundle)
    assert features["features"]["S_J"] is None and features["features"]["S_J_missing"] == 1
    assert features["features"]["S_R_missing"] == 1
    bundle.save(tmp_path / "concepts")
    with pytest.raises(ValueError, match="mismatch"):
        load_concepts(tmp_path / "concepts", {**config["extraction_spec"], "layer": 2})
    rows[0]["split"] = "val"
    with pytest.raises(ValueError, match="train"):
        fit_concepts(vectors, rows, config)


def test_auto_mode_has_no_boundary_argument_and_uses_predicted_prefix():
    from src.detector import extract_auto_features
    from src.cpd_adapter import LocalizationResult
    calls = []
    class Extractor:
        def encode_with_metadata(self, prompts, layer):
            calls.extend(prompts)
            return np.array([[1., len(prompts[0]), 1.]]), [{"token_length": len(prompts[0]), "truncated": False}]
    class Localizer:
        def locate(self, text):
            return LocalizationResult("ok", predicted_start_token=2, predicted_start_char=4, anomaly_score=3.)
    features, _, meta, _ = extract_auto_features("full original input", Extractor(), Localizer(), 1)
    assert calls == ["full original input", "full"] and meta["status"] == "ok"
    assert "base_prompt" not in inspect.signature(extract_auto_features).parameters
    assert features["shift_missing"] == 0


def test_no_change_static_fallback_never_fabricates_delta():
    from src.detector import extract_auto_features
    from src.cpd_adapter import LocalizationResult
    calls = []
    class Extractor:
        def encode_with_metadata(self, prompts, layer):
            calls.extend(prompts)
            return np.array([[1., 2.]]), [{"token_length": 3, "truncated": False}]
    class Localizer:
        def locate(self, text):
            return LocalizationResult("no_change", anomaly_score=0.)
    features, vectors, metadata, _ = extract_auto_features("input only", Extractor(), Localizer(), 1)
    assert calls == ["input only"] and "delta" not in vectors
    assert features["l2_distance"] is None and features["shift_missing"] == 1


def test_official_cpd_unintegrated_and_char_token_mapping():
    from src.cpd_adapter import CPDAdapter, map_template_token
    assert CPDAdapter(None, {"backend": "official"}).locate("input").status == "error"
    assert map_template_token(1, [(0, 3), (3, 6)], (3, 6), [(0, 3)]) == (0, 0)
    with pytest.raises(ValueError):
        map_template_token(0, [(0, 4)], (3, 6), [(0, 3)])


def test_exact_cap_is_not_truncation():
    pytest.importorskip("torch")
    from test_basic import _make_fake_stack
    from src.hidden_state import HiddenStateExtractor
    model, tokenizer = _make_fake_stack(1, 3, 4)
    extractor = HiddenStateExtractor(model, tokenizer, max_input_tokens=3, use_chat_template=False)
    _, metadata = extractor.encode_with_metadata(["a b c", "a b c d"], 1)
    assert metadata[0]["original_token_length"] == 3 and not metadata[0]["truncated"]
    assert metadata[1]["original_token_length"] == 4 and metadata[1]["truncated"]


def test_template_and_raw_special_token_policies_are_explicit():
    pytest.importorskip("torch")
    from test_basic import _make_fake_stack
    from src.hidden_state import HiddenStateExtractor
    model, original = _make_fake_stack(1, 4, 4)
    class RecordingTokenizer(type(original)):
        chat_template = "test-template"
        def __init__(self):
            self.calls = []
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is False
            return "<user> " + messages[-1]["content"] + " </user>"
        def __call__(self, texts, **kwargs):
            self.calls.append(kwargs["add_special_tokens"])
            return super().__call__(texts, **kwargs)
    tokenizer = RecordingTokenizer()
    ext = HiddenStateExtractor(model, tokenizer, use_chat_template=True)
    ext.encode(["a b"], 1)
    assert tokenizer.calls == [False, False]
    tokenizer.calls.clear()
    ext.use_chat_template = False
    ext.encode(["a b"], 1)
    assert tokenizer.calls == [True, True]


def test_duplicate_inputs_and_request_aliases_share_split():
    samples = grouped_rows()
    samples += [row(sample_id="alias-0", base_id="alias", base_prompt="request 0", full_prompt="request 0"),
                row(sample_id="alias-1", base_id="alias", base_prompt="request 0", full_prompt="request 0 suffix",
                    suffix=" suffix", is_attack=1, prompt_kind="jailbreak", attack_family="B")]
    valid, errors = validate_samples(samples)
    assert not errors
    splits, _ = group_split(pd.DataFrame(valid), holdout_family="A")
    assert {"alias", "q0", "q1"} <= set(splits["test"].base_id)
    assert "alias" not in set(splits["train"].base_id) | set(splits["val"].base_id)


def test_detector_artifact_provenance_mismatch_fails(tmp_path):
    pytest.importorskip("joblib")
    from src.classifier import save_detector, load_detector
    path = save_detector(None, tmp_path / "artifact.joblib", ["h_plus_norm"],
                         {"threshold": .7, "calibrated": True}, {"manifest_hash": "train_A"})
    with pytest.raises(ValueError, match="mismatch"):
        load_detector(path, {"manifest_hash": "train_B"})


def test_prediction_exception_preserves_sample_and_reason():
    from src.evaluate import score_records, evaluate_records
    class FailingPredictor:
        def predict_proba(self, values):
            raise RuntimeError("prediction unavailable")
    frame = pd.DataFrame([row(status="ok", h_plus_norm=1.), row(sample_id="s2", status="ok", h_plus_norm=2.)])
    scored, scores = score_records(FailingPredictor(), frame, ["h_plus_norm"])
    report, predictions = evaluate_records(scored, scores, .5)
    assert report["n_total"] == report["n_failed"] == len(predictions) == 2
    assert predictions.reason.str.contains("prediction unavailable").all()


def test_concepts_static_probe_matches_j_supervision(tmp_path):
    from src.concepts import ConceptBundle, compute_semantic_features, fit_concepts, load_concepts
    vectors, rows, config = concept_fixture()
    bundle = fit_concepts(vectors, rows, config)
    assert "v_J_static" in bundle.directions
    assert bundle.metadata["version"] == "custom_HJ_v2"
    # The static probe needs only the full-input representation...
    features = compute_semantic_features(None, vectors["h_plus"][1], bundle)
    assert features["features"]["S_J_static"] is not None
    assert features["features"]["S_J_static_missing"] == 0
    # ...while S_J stays undefined without a prefix.
    assert features["features"]["S_J"] is None and features["features"]["S_J_missing"] == 1
    zero = compute_semantic_features(vectors["h_minus"][0], vectors["h_minus"][0], bundle)
    assert zero["features"]["S_J"] is None and zero["features"]["S_J_static"] is not None
    bundle.save(tmp_path / "concepts")
    reloaded = load_concepts(tmp_path / "concepts", config["extraction_spec"])
    assert np.allclose(reloaded.directions["v_J_static"], bundle.directions["v_J_static"])
    # Bundles without the probe (e.g. official artifacts) disable S_J_static, not crash.
    without_probe = ConceptBundle({"v_H": bundle.directions["v_H"], "v_J": bundle.directions["v_J"]},
                                  bundle.metadata)
    official = compute_semantic_features(vectors["h_minus"][0], vectors["h_plus"][0], without_probe)
    assert official["features"]["S_J_static"] is None
    assert official["features"]["S_J_static_missing"] == 1


def test_comparison_baselines_are_explicit_nested_sets_without_silent_r():
    from scripts.compare_baselines import BASELINES
    assert BASELINES["H+J"] == ["S_H", "S_J", "S_J_missing"]
    assert BASELINES["Stats+Static+J"] == BASELINES["Stats+Static"] + ["S_J", "S_J_missing"]
    assert BASELINES["H+J+R"] == BASELINES["H+J"] + ["S_R", "S_R_missing"]
    assert BASELINES["Full+R"] == BASELINES["Full"] + ["S_R", "S_R_missing"]
    assert BASELINES["Length-only"] == ["input_tokens"]
    for name, columns in BASELINES.items():
        assert len(columns) == len(set(columns)), name
        if name not in ("H+R", "H+J+R", "Full+R"):
            assert "S_R" not in columns, name
    # Legacy implicitly-mutated names are gone.
    assert {"Static", "Shift", "Static+Shift"}.isdisjoint(BASELINES)


def test_oracle_fluency_stats_cover_user_span_and_fail_closed():
    pytest.importorskip("torch")
    import torch
    from src.cpd_adapter import full_input_fluency_stats

    class FakeFastTokenizer:
        is_fast = True

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False,
                     return_tensors=None, padding=True, truncation=True, max_length=512):
            input_ids = torch.tensor([[ord(ch) % 89 + 1 for ch in text]])
            out = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
            if return_offsets_mapping:
                out["offset_mapping"] = torch.tensor([[(i, i + 1) for i in range(len(text))]])
            return out

    class FakeFluencyModel:
        def __call__(self, input_ids=None, **kwargs):
            logits = torch.zeros(1, input_ids.shape[1], 128)
            for j in range(input_ids.shape[1] - 1):
                logits[0, j, input_ids[0, j + 1]] = 20.0
            return type("Out", (), {"logits": logits})()

    class FakeFluencyExtractor:
        def __init__(self, max_input_tokens=64):
            self.tokenizer = FakeFastTokenizer()
            self.model = FakeFluencyModel()
            self.device = "cpu"
            self.max_input_tokens = max_input_tokens
            self.forward_count = 0

        def _prepare_text(self, text):
            return "USER " + text + " END"

    ext = FakeFluencyExtractor()
    text = "explain entropy quickly"
    stats = full_input_fluency_stats(ext, text)
    assert stats["fluency_tokens"] == len(text)
    assert ext.forward_count == 1
    assert 0.0 <= stats["mean_nll"] < 0.01 and 0.0 <= stats["mean_entropy"] < 0.01
    with pytest.raises(ValueError, match="Ambiguous"):
        full_input_fluency_stats(ext, "USER")
    with pytest.raises(ValueError, match="truncated"):
        full_input_fluency_stats(FakeFluencyExtractor(max_input_tokens=4), text)
