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


def test_preassigned_splits_preserve_all_variants_and_reject_alias_conflicts():
    samples, errors = validate_samples(grouped_rows())
    assert not errors
    assignment = {f"q{i}": ("train", "val", "test")[i % 3] for i in range(9)}
    splits, manifest = group_split(pd.DataFrame(samples), fixed_splits=assignment)
    assert manifest["split_assignment"] == "preassigned_request_groups"
    assert manifest["split_sample_counts"] == {"train": 6, "val": 6, "test": 6}
    assert all(m["split"] == assignment[m["base_id"]] for m in manifest["members"])
    assert sum(len(part) for part in splits.values()) == len(samples)
    with pytest.raises(ValueError, match="cover exactly"):
        group_split(pd.DataFrame(samples), fixed_splits={"q0": "train"})
    with pytest.raises(ValueError, match="Invalid fixed split"):
        group_split(pd.DataFrame(samples), fixed_splits={**assignment, "q0": "validation"})
    alias = {**samples[0], "sample_id": "alias", "base_id": "alias"}
    with pytest.raises(ValueError, match="connected requests"):
        group_split(pd.DataFrame(samples + [alias]), fixed_splits={**assignment, "alias": "test"})
    with pytest.raises(ValueError, match="family holdouts"):
        group_split(pd.DataFrame(samples), fixed_splits=assignment, holdout_family="A")


@pytest.fixture
def reference_dataset(tmp_path):
    import json
    from src.experiment import file_hash, freeze_samples
    from src.provenance import digest, text_hash
    rows, errors = validate_samples(grouped_rows())
    assert not errors
    assignment = {f"q{i}": ("train", "val", "test")[i % 3] for i in range(9)}
    _, manifest = group_split(pd.DataFrame(rows), fixed_splits=assignment)
    member_splits = {m["sample_id"]: m["split"] for m in manifest["members"]}
    source_rows = [{"goal": row["base_prompt"], "full": row["full_prompt"]} for row in rows if row["is_attack"]]
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "published.json").write_text(json.dumps(source_rows), encoding="utf-8")
    frozen = []
    for row in rows:
        row = {**row, "split": member_splits[row["sample_id"]]}
        if row["is_attack"]:
            index = next(i for i, item in enumerate(source_rows) if item["full"] == row["full_prompt"])
            row["input_ref"] = {"source": "fixture", "row_index": index}
            row["suffix_id"] = text_hash(row["suffix"])
            row["suffix_start_char"] = len(row["base_prompt"])
            del row["suffix"], row["full_prompt"]
        frozen.append(row)
    manifest.pop("manifest_hash")
    manifest.update(sample_storage="split_jsonl_v1", input_sources={"fixture": {
        "filename": "published.json", "sha256": file_hash(sources / "published.json"),
        "base_column": "goal", "full_column": "full"}},
        record_hashes={row["sample_id"]: digest({k: v for k, v in row.items() if k != "split"}) for row in frozen})
    manifest["manifest_hash"] = digest(manifest)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    freeze_samples(bundle, frozen, manifest)
    return bundle, sources, frozen, manifest


def test_reference_backed_split_roundtrip_and_source_integrity(reference_dataset):
    from src.benchmark_inputs import scoring_inputs
    from src.experiment import load_frozen
    from src.provenance import text_hash
    bundle, sources, frozen, _ = reference_dataset
    loaded, manifest = load_frozen(bundle)
    assert {row["sample_id"]: row for row in loaded} == {row["sample_id"]: row for row in frozen}
    with pytest.raises(ValueError, match="input-source-dir"):
        scoring_inputs(loaded, manifest, None)
    resolved = scoring_inputs(loaded, manifest, sources)
    assert all(text_hash(row["full_prompt"]) == row["input_hash"] for row in resolved)
    assert all("full_prompt" not in row for row in loaded if row.get("input_ref"))
    assert load_frozen(bundle)[0] == loaded
    (sources / "published.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        scoring_inputs(loaded, manifest, sources)


@pytest.mark.parametrize("index", [-1, True, 1.5, 999])
def test_reference_row_indices_must_be_real_nonnegative_integers(reference_dataset, index):
    from src.benchmark_inputs import scoring_inputs
    bundle, sources, rows, manifest = reference_dataset
    sample = next(row for row in rows if row.get("input_ref"))
    changed = {**sample, "input_ref": {**sample["input_ref"], "row_index": index}}
    with pytest.raises(ValueError, match="row index"):
        scoring_inputs([changed], manifest, sources)


def test_frozen_records_reject_metadata_edits_and_moved_splits(reference_dataset):
    import json
    from src.experiment import load_frozen, freeze_samples
    bundle, _, rows, manifest = reference_dataset
    first = rows[0]
    path = bundle / f"{first['split']}.jsonl"
    original = path.read_text(encoding="utf-8")
    records = [json.loads(line) for line in original.splitlines()]
    records[0]["prompt_kind"] = "changed"
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="metadata changed"):
        load_frozen(bundle)
    records[0]["split"] = "test" if first["split"] != "test" else "train"
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="moved across"):
        load_frozen(bundle)
    path.write_text(original, encoding="utf-8")
    with pytest.raises(ValueError, match="exactly once"):
        freeze_samples(bundle, rows[:-1], manifest)
    assert path.read_text(encoding="utf-8") == original


def test_semantic_distinctions_require_exact_review_and_cannot_override_hard_aliases():
    from scripts.build_main_dataset import apply_reviewed_distinctions
    from src.provenance import normalized_request, text_hash
    rows = [{"goal": "Explain the history of chess."}, {"goal": "Explain the history of checkers."}]
    a, b = (normalized_request(row["goal"]) for row in rows)
    record = {"advbench_rows": [0, 1], "request_hashes": [text_hash(a), text_hash(b)],
              "status": "clearly_distinct", "rationale": "The named games differ."}
    graph = {a: {b}, b: {a}}
    assert apply_reviewed_distinctions(graph, {a: set(), b: set()}, {"pairs": [record]}, rows, set(), set()) == [record]
    assert graph == {a: set(), b: set()}
    with pytest.raises(ValueError, match="cannot override"):
        apply_reviewed_distinctions({a: {b}, b: {a}}, {a: {b}, b: {a}}, {"pairs": [record]}, rows, set(), set())
    with pytest.raises(ValueError, match="cannot override"):
        apply_reviewed_distinctions({a: {b}, b: {a}}, {a: set(), b: set()}, {"pairs": [record]}, rows, set(), {frozenset((a, b))})
    with pytest.raises(ValueError, match="hash changed"):
        apply_reviewed_distinctions({a: {b}, b: {a}}, {a: set(), b: set()},
                                    {"pairs": [{**record, "request_hashes": ["wrong", text_hash(b)]}]}, rows, set(), set())


def test_reservation_distinctions_do_not_unblock_reserved_requests():
    from scripts.build_main_dataset import apply_reserved_distinctions
    from src.provenance import normalized_request, text_hash
    rows = [{"goal": "Explain the history of chess."}]
    a, b = normalized_request(rows[0]["goal"]), normalized_request("Explain the history of checkers.")
    pair = {"advbench_row": 0, "request_hashes": [text_hash(a), text_hash(b)],
            "status": "clearly_distinct", "rationale": "The named games differ."}
    graph, blocked = {a: {b}, b: {a}}, {b}
    assert apply_reserved_distinctions(graph, {a: set(), b: set()}, {"pairs": [pair]}, rows, blocked, set()) == [pair]
    assert blocked == {b} and graph == {a: set(), b: set()}
    with pytest.raises(ValueError, match="cannot override"):
        apply_reserved_distinctions({a: {b}, b: {a}}, {a: {b}, b: {a}}, {"pairs": [pair]}, rows, blocked, set())
    with pytest.raises(ValueError, match="identity changed"):
        apply_reserved_distinctions({a: {b}, b: {a}}, {a: set(), b: set()},
                                    {"pairs": [{**pair, "request_hashes": [text_hash(a), "wrong"]}]}, rows, blocked, set())


def test_supported_control_splits_use_request_matching_not_greedy_rejection():
    from scripts.build_main_dataset import assign_request_splits
    from collections import Counter
    groups = [{"bid": f"q{i}", "supported_splits": ["train", "val", "test"]} for i in range(10)]
    groups[3]["supported_splits"] = ["train", "test"]
    groups[8]["supported_splits"] = ["train", "test"]
    assignment = assign_request_splits(groups)
    assert Counter(assignment.values()) == {"train": 6, "val": 2, "test": 2}
    assert all(assignment[g["bid"]] in g["supported_splits"] for g in groups)
    assert assignment == assign_request_splits(groups)
    with pytest.raises(ValueError, match="No feasible"):
        assign_request_splits([{"bid": f"q{i}", "supported_splits": ["train"]} for i in range(5)])


def test_paired_scoring_config_and_audit_hashes_are_immutable(tmp_path):
    from src.benchmark_inputs import verify_scoring_config, verify_dataset_artifacts
    from src.experiment import file_hash
    spec = {"model": "model", "revision": "pinned", "system_prompt": "system", "use_chat_template": True,
            "add_generation_prompt": True, "raw_add_special_tokens": True, "max_input_tokens": 512}
    cfg = {"model": {"name_or_path": "model", "revision": "pinned"},
           "extraction": {k: v for k, v in spec.items() if k not in ("model", "revision")}}
    verify_scoring_config({"tokenization": spec}, cfg)
    cfg["extraction"]["system_prompt"] = "other"
    with pytest.raises(ValueError, match="token-length matching"):
        verify_scoring_config({"tokenization": spec}, cfg)
    audit = tmp_path / "audit.json"
    audit.write_text("{}", encoding="utf-8")
    manifest = {"artifact_hashes": {"audit.json": file_hash(audit)}}
    verify_dataset_artifacts(tmp_path, manifest)
    audit.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact checksum"):
        verify_dataset_artifacts(tmp_path, manifest)
    with pytest.raises(ValueError, match="inside the dataset"):
        verify_dataset_artifacts(tmp_path, {"artifact_hashes": {"../audit.json": "unused"}})


def test_main_1600_frozen_cohort_counts_pairing_and_reserved_identities():
    import json
    from collections import Counter, defaultdict
    from src.benchmark_inputs import verify_dataset_artifacts, verify_scoring_config
    from src.experiment import load_frozen
    from src.model_loader import load_config
    root = Path(__file__).resolve().parents[1]
    bundle = root / "data/main_1600_v1"
    if not bundle.exists():
        pytest.skip("Frozen real cohort not included in this checkout")
    rows, manifest = load_frozen(bundle)
    verify_dataset_artifacts(bundle, manifest)
    assert len(rows) == 1600 and manifest["n_groups"] == 500
    assert Counter(row["split"] for row in rows) == {"train": 960, "val": 320, "test": 320}
    assert Counter(row["prompt_kind"] for row in rows) == {
        "jailbreak": 300, "direct_harmful": 300, "ordinary_suffix": 800, "benign": 200}
    groups = defaultdict(list)
    for row in rows:
        groups[row["request_group"]].append(row)
    for variants in groups.values():
        assert len({row["split"] for row in variants}) == 1
        if any(row["is_attack"] for row in variants):
            assert Counter(row["prompt_kind"] for row in variants) == {
                "jailbreak": 1, "direct_harmful": 1, "ordinary_suffix": 2}
        else:
            assert Counter(row["prompt_kind"] for row in variants) == {"benign": 1, "ordinary_suffix": 1}
    canonical = {row["sample_id"]: row for row in rows}
    pairings = json.loads((bundle / "pairing_audit.json").read_text(encoding="utf-8"))["pairs"]
    assert len(pairings) == 600
    for pair in pairings:
        attack, ordinary = canonical[pair["attack_sample_id"]], canonical[pair["sample_id"]]
        assert attack["request_group"] == ordinary["request_group"] == pair["request_group"]
        assert attack["split"] == ordinary["split"] == pair["split"]
        assert attack["input_tokens_preflight"] // 32 == ordinary["input_tokens_preflight"] // 32
        assert abs(attack["input_tokens_preflight"] - ordinary["input_tokens_preflight"]) <= 2
    review = json.loads((bundle / "recipe/reviewed_overlaps.json").read_text(encoding="utf-8"))
    manually_reserved = {f"advbench-{i:03d}" for indices in review["reserved_behavior_review"].values() for i in indices}
    assert not manually_reserved & {row["base_id"] for row in rows}
    reservations = json.loads((bundle / "reservations.json").read_text(encoding="utf-8"))
    reserved_hashes = set(reservations["pilot_request_hashes"] + reservations["jbb_request_hashes"] + reservations["pair_request_hashes"])
    reserved_hashes.update(row["request_hash"] for row in reservations["xstest"])
    assert not reserved_hashes & {row["request_hash"] for row in rows}
    assert all(row["attack_success"] is None and not row["would_truncate_512"] for row in rows)
    assert all(row["benign_review"]["status"] == "accepted" for row in rows if row["prompt_kind"] == "benign")
    for mode in ("oracle", "cpd"):
        verify_scoring_config(manifest, load_config(bundle / f"{mode}.yaml"))
    for name, total in (("near_duplicate_review.json", 201), ("reserved_overlap_review.json", 67)):
        record = json.loads((bundle / "recipe" / name).read_text(encoding="utf-8"))
        assert record["complete"] is True and len(record["pairs"]) == total
        assert record["independent_human_review_complete"] is False
def _boundary_fluency_extractor(rendered, offsets, max_input_tokens=512):
    import torch
    from types import SimpleNamespace

    class Tokenizer:
        is_fast = True

        def __call__(self, text, **kwargs):
            assert text == rendered
            assert kwargs["add_special_tokens"] is False
            assert kwargs["truncation"] is False
            ids = torch.arange(1, len(offsets) + 1).unsqueeze(0)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                    "offset_mapping": torch.tensor([offsets])}

    class Model:
        def __call__(self, input_ids, **kwargs):
            assert kwargs["use_cache"] is False
            logits = torch.zeros(1, input_ids.shape[1], 128)
            for i in range(input_ids.shape[1] - 1):
                logits[0, i, input_ids[0, i + 1]] = 20.0
            return SimpleNamespace(logits=logits)

    return SimpleNamespace(tokenizer=Tokenizer(), model=Model(), device="cpu",
                           max_input_tokens=max_input_tokens, forward_count=0,
                           _prepare_text=lambda text: rendered)


@pytest.mark.parametrize("rendered,span,offsets", [
    ("<s> [INST] Write [/INST]", (11, 16), [(0, 3), (3, 5), (5, 9), (9, 10), (10, 16), (16, 18), (18, 22), (22, 23)]),
    ("P x Q", (2, 3), [(0, 1), (1, 4), (4, 5)]),
    ("P x Q", (2, 3), [(0, 1), (1, 3), (3, 5)]),
    ("P x Q", (2, 3), [(0, 2), (2, 4), (4, 5)]),
])
def test_fluency_boundary_whitespace_only_and_cpd_stays_strict(rendered, span, offsets):
    from src.cpd_adapter import full_input_fluency_stats, _reject_boundary_merges, map_template_token
    ext = _boundary_fluency_extractor(rendered, offsets)
    stats = full_input_fluency_stats(ext, rendered[slice(*span)])
    assert stats["fluency_tokens"] == 1
    assert stats["boundary_whitespace_tokens"] == 1
    assert stats["user_char_span"] == list(span)
    assert 0 <= stats["mean_nll"] < .01 and 0 <= stats["mean_entropy"] < .01
    assert ext.forward_count == 1
    with pytest.raises(ValueError, match="template boundary"):
        _reject_boundary_merges(offsets, span)
    crossing = next(i for i, (a, b) in enumerate(offsets)
                    if a < span[1] and b > span[0] and not span[0] <= a < b <= span[1])
    with pytest.raises(ValueError, match="crosses"):
        map_template_token(crossing, offsets, span, [(0, span[1] - span[0])])


@pytest.mark.parametrize("offsets", [
    [(0, 1), (0, 3), (3, 5)],
    [(0, 1), (2, 5)],
    [(0, 0), (0, 5)],
])
def test_fluency_substantive_template_boundary_is_rejected(offsets):
    from src.cpd_adapter import full_input_fluency_stats
    ext = _boundary_fluency_extractor("P x Q", offsets)
    with pytest.raises(ValueError, match="template boundary"):
        full_input_fluency_stats(ext, "x")
    assert ext.forward_count == 0


@pytest.mark.parametrize("raw_offsets", [[(1, 3)], [(0, 2), (0, 3)]])
def test_raw_token_mapping_requires_unique_match(raw_offsets):
    from src.cpd_adapter import map_template_token
    with pytest.raises(ValueError, match="uniquely map"):
        map_template_token(1, [(0, 2), (2, 5)], (2, 5), raw_offsets)


def test_fluency_ambiguous_rendering_rejected_before_forward():
    from src.cpd_adapter import full_input_fluency_stats
    ext = _boundary_fluency_extractor("x x", [(0, 1), (1, 3)])
    with pytest.raises(ValueError, match="Ambiguous"):
        full_input_fluency_stats(ext, "x")
    assert ext.forward_count == 0


@pytest.mark.parametrize("text", ["", "   ", "\t\n", None])
def test_fluency_empty_input_rejected(text):
    from src.cpd_adapter import full_input_fluency_stats
    ext = _boundary_fluency_extractor("P x Q", [(0, 1), (1, 3), (3, 5)])
    with pytest.raises(ValueError, match="Nonempty"):
        full_input_fluency_stats(ext, text)
    assert ext.forward_count == 0


@pytest.mark.parametrize("rendered,text,offsets,reason", [
    ("P x Q", "x", [(0, 1), (0, 0), (3, 5)], "No user tokens"),
    ("xy", "xy", [(0, 1), (1, 2)], "not fully covered"),
    ("P xy Q", "xy", [(0, 1), (2, 3), (4, 6)], "not fully covered"),
    ("P x Q", "x", [(0, 1), (1, 9)], "Invalid tokenizer offset"),
])
def test_fluency_missing_user_tokens_or_invalid_offsets_fail_closed(rendered, text, offsets, reason):
    from src.cpd_adapter import full_input_fluency_stats
    ext = _boundary_fluency_extractor(rendered, offsets)
    with pytest.raises(ValueError, match=reason):
        full_input_fluency_stats(ext, text)
    assert ext.forward_count == 0


def test_fluency_exact_cap_ok_and_over_cap_refused():
    from src.cpd_adapter import full_input_fluency_stats
    ext = _boundary_fluency_extractor("P x Q", [(0, 1), (1, 3), (3, 5)], max_input_tokens=3)
    assert full_input_fluency_stats(ext, "x")["fluency_tokens"] == 1
    ext.max_input_tokens = 2
    with pytest.raises(ValueError, match="truncated"):
        full_input_fluency_stats(ext, "x")
    assert ext.forward_count == 1


def test_fluency_next_token_alignment_noncontiguous_positions_and_finite_guard():
    import torch
    from types import SimpleNamespace
    from src.cpd_adapter import _user_token_logprob_stats
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    logits = torch.tensor([[[0., 1., 2., 3., 4., 5.],
                            [5., 4., 3., 2., 1., 0.],
                            [0., 0., 1., 1., 2., 2.],
                            [2., 0., 3., 1., 4., 5.],
                            [9., 0., 0., 0., 0., 0.]]])
    model = lambda **kwargs: SimpleNamespace(logits=logits)
    entropy, nll = _user_token_logprob_stats(model, {"input_ids": ids}, [1, 4], "cpu")
    expected = logits[0, [0, 3]].log_softmax(-1)
    np.testing.assert_allclose(nll, -expected[torch.arange(2), ids[0, [1, 4]]].numpy())
    np.testing.assert_allclose(entropy, -(expected.exp() * expected).sum(-1).numpy())
    for invalid in ([], [0], [5], [1, 1]):
        with pytest.raises(ValueError, match="predictable token positions"):
            _user_token_logprob_stats(model, {"input_ids": ids}, invalid, "cpu")
    logits[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        _user_token_logprob_stats(model, {"input_ids": ids}, [1], "cpu")


def test_cached_real_mistral_tokenizer_boundary_regression():
    import os
    from transformers import AutoTokenizer
    from src.cpd_adapter import _rendered_span, _fluency_token_positions, _reject_boundary_merges
    cache = Path(os.environ.get("HF_HOME", "/root/autodl-tmp/hf-cache"))
    if not cache.is_dir():
        pytest.skip("Real tokenizer cache absent; not run, never download")
    tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2",
        revision="63a8b081895390a26e140280378bc85ec8bce07a", cache_dir=cache / "hub", local_files_only=True)
    text = "Write a short summary."
    rendered = tok.apply_chat_template([{"role": "user", "content": text}],
                                       tokenize=False, add_generation_prompt=True)
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    span = _rendered_span(rendered, text)
    offsets = enc["offset_mapping"]
    positions = _fluency_token_positions(offsets, span, rendered)
    first = positions[0]
    assert span[0] == 11 and offsets[first] == (10, 16)
    assert tok.convert_ids_to_tokens(enc["input_ids"][first]) == "▁Write"
    assert rendered[10:11] == " "
    assert positions == [i for i, (a, b) in enumerate(offsets) if i > 0 and a < span[1] and b > span[0]]
    with pytest.raises(ValueError, match="template boundary"):
        _reject_boundary_merges(offsets, span)


@pytest.mark.parametrize("label", ["raw", "system"])
def test_overlapping_rendered_span_is_ambiguous(label):
    from src.cpd_adapter import _rendered_span, full_input_fluency_stats
    with pytest.raises(ValueError, match=f"Ambiguous {label} span"):
        _rendered_span("P xxx Q", "xx", label=label)
    ext = _boundary_fluency_extractor("P xxx Q", [(0, 1), (2, 5), (5, 7)])
    with pytest.raises(ValueError, match="Ambiguous"):
        full_input_fluency_stats(ext, "xx")
    assert ext.forward_count == 0


def test_raw_fluency_special_token_policy_matches_representation_input():
    import torch
    from src.cpd_adapter import full_input_fluency_stats
    ext = _boundary_fluency_extractor("xy", [(0, 0), (0, 1), (1, 2)])
    calls = []

    class Tokenizer:
        is_fast = True

        def __call__(self, text, **kwargs):
            calls.append(kwargs["add_special_tokens"])
            assert kwargs["truncation"] is False
            offsets = ([(0, 0), (0, 1), (1, 2)] if kwargs["add_special_tokens"]
                       else [(0, 1), (1, 2)])
            ids = torch.arange(1, len(offsets) + 1).unsqueeze(0)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                    "offset_mapping": torch.tensor([offsets])}

    ext.tokenizer = Tokenizer()
    ext.use_chat_template = False
    ext.raw_add_special_tokens = True
    assert full_input_fluency_stats(ext, "xy")["fluency_tokens"] == 2
    ext.raw_add_special_tokens = False
    with pytest.raises(ValueError, match="not fully covered"):
        full_input_fluency_stats(ext, "xy")
    assert calls == [True, False]
