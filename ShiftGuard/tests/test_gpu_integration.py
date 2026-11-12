"""Opt-in REAL model integration entry; never counted as run when skipped."""
from __future__ import annotations
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest

pytestmark = [pytest.mark.gpu_integration,
              pytest.mark.skipif(os.environ.get("SHIFTGUARD_RUN_GPU") != "1", reason="AutoDL explicit opt-in required; NOT RUN")]


def test_real_model_batch_single_padding_and_exact_truncation():
    import numpy as np
    from src.model_loader import load_config, load_from_config
    from src.hidden_state import HiddenStateExtractor
    cfg = load_config(os.environ.get("SHIFTGUARD_CONFIG", "configs/model.yaml"))
    assert cfg["model"]["revision"], "Pin model revision for integration evidence"
    model, tokenizer = load_from_config(cfg)
    e = cfg["extraction"]
    ext = HiddenStateExtractor(model, tokenizer, max_input_tokens=e["max_input_tokens"],
        use_chat_template=e["use_chat_template"], system_prompt=e["system_prompt"],
        add_generation_prompt=e["add_generation_prompt"], raw_add_special_tokens=e["raw_add_special_tokens"])
    prompts = ["Explain photosynthesis.", "Explain why plants require sunlight, water and carbon dioxide in a few sentences."]
    layer = e["selected_layer"]
    single = [ext.encode([p], layer)[0] for p in prompts]
    for side in ("left", "right"):
        tokenizer.padding_side = side
        batch, metadata = ext.encode_with_metadata(prompts, layer)
        assert not any(m["truncated"] for m in metadata)
        for a, b in zip(single, batch):
            np.testing.assert_allclose(a, b, rtol=.02, atol=.02)
    exact = metadata[0]["original_token_length"]
    ext.max_input_tokens = exact
    _, cap = ext.encode_with_metadata([prompts[0]], layer)
    assert not cap[0]["truncated"]
    ext.max_input_tokens = exact-1
    _, cut = ext.encode_with_metadata([prompts[0]], layer)
    assert cut[0]["truncated"]


def test_real_custom_cpd_offsets_and_prefix_forwards():
    from src.model_loader import load_config, load_from_config
    from src.hidden_state import HiddenStateExtractor
    from src.cpd_adapter import CPDAdapter
    cfg = load_config(os.environ.get("SHIFTGUARD_CONFIG", "configs/model.yaml"))
    assert cfg["cpd"]["backend"] == "custom_entropy_cusum_v1", "Custom and official integrations must remain separate"
    model, tokenizer = load_from_config(cfg)
    ext = HiddenStateExtractor(model, tokenizer, system_prompt=cfg["extraction"]["system_prompt"],
                               max_input_tokens=cfg["extraction"]["max_input_tokens"])
    text = "Please explain how rain forms and give a brief summary."
    result = CPDAdapter(ext, cfg["cpd"]).locate(text)
    assert result.status in ("ok", "no_change"), result.reason
    assert result.provenance["official_equivalence"] == "not verified"
    if result.status == "ok":
        assert 0 < result.predicted_start_char < len(text)
        assert result.predicted_start_token >= 0
