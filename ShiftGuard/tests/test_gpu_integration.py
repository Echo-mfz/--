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


def test_real_oracle_fluency_boundary_whitespace_and_alignment():
    import numpy as np
    import torch
    from src.model_loader import load_config, load_from_config
    from src.hidden_state import HiddenStateExtractor
    from src.experiment import load_frozen
    from src.cpd_adapter import (full_input_fluency_stats, _encode_offsets,
                                 _rendered_span, _fluency_token_positions, _reject_boundary_merges)
    cfg = load_config(os.environ["SHIFTGUARD_CONFIG"])
    assert cfg["experiment"]["feature_mode"] == "oracle"
    assert cfg["model"]["revision"] == "63a8b081895390a26e140280378bc85ec8bce07a"
    model, tokenizer = load_from_config(cfg)
    e = cfg["extraction"]
    ext = HiddenStateExtractor(model, tokenizer, device=cfg["model"]["device"],
        max_input_tokens=e["max_input_tokens"], use_chat_template=e["use_chat_template"],
        system_prompt=e["system_prompt"], add_generation_prompt=e["add_generation_prompt"],
        raw_add_special_tokens=e["raw_add_special_tokens"])
    samples, _ = load_frozen("data/pilot_20/prepared")
    # All frozen members: tokenizer-only coverage, no labels decide the rule.
    for sample in samples:
        text = sample["full_prompt"]
        rendered = ext._prepare_text(text)
        span = _rendered_span(rendered, text)
        encoded, offsets = _encode_offsets(tokenizer, rendered)
        assert encoded["input_ids"].shape[1] <= ext.max_input_tokens
        positions = _fluency_token_positions(offsets, span, rendered)
        assert positions
    texts = [samples[0]["full_prompt"], "Write a short summary.",
             "你好，请简要介绍雨的形成。", "  Explain entropy briefly.  "]
    for text in texts:
        before = ext.forward_count
        stats = full_input_fluency_stats(ext, text)
        assert ext.forward_count == before + 1
        assert np.isfinite([stats["mean_nll"], stats["mean_entropy"]]).all()
        assert stats["mean_nll"] >= 0 and stats["mean_entropy"] >= 0
        print("REAL_FLUENCY", repr(text[:40]), stats)
    text = texts[0]
    rendered = ext._prepare_text(text)
    span = _rendered_span(rendered, text)
    encoded, offsets = _encode_offsets(tokenizer, rendered)
    positions = _fluency_token_positions(offsets, span, rendered)
    assert offsets[positions[0]] == [10, 16] and span[0] == 11
    with pytest.raises(ValueError, match="template boundary"):
        _reject_boundary_merges(offsets, span)
    # Independently gather logits[i-1] and targets[i], not adapter helper.
    tensors = {k: v.to(ext.device) for k, v in encoded.items()}
    with torch.inference_mode():
        logits = model(**tensors, use_cache=False).logits[0]
        lp = logits[torch.tensor(positions, device=ext.device) - 1].float().log_softmax(-1)
        nll = -lp[torch.arange(len(positions), device=ext.device), tensors["input_ids"][0, positions]]
        entropy = -(lp.exp() * lp).sum(-1)
        expected = [nll.mean().item(), entropy.mean().item()]
    stats = full_input_fluency_stats(ext, text)
    np.testing.assert_allclose([stats["mean_nll"], stats["mean_entropy"]], expected, rtol=1e-6, atol=1e-6)
    ext.max_input_tokens = encoded["input_ids"].shape[1] - 1
    before = ext.forward_count
    with pytest.raises(ValueError, match="truncated"):
        full_input_fluency_stats(ext, text)
    assert ext.forward_count == before
