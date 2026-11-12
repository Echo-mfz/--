"""Full-input localization. Official integration is fail-closed until verified.

custom_entropy_cusum_v1 is an explicit adaptation, NOT an official reproduction.
At template token i entropy(logits[i-1]) describes prediction of token i.
full_input_fluency_stats reuses the same rendering, span mapping and logits
alignment so oracle runs produce comparable Length-Fluency statistics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
import numpy as np

from src.provenance import digest, text_hash


def verify_official_bridge(config):
    """AutoDL preflight for a USER-SUPPLIED, reviewed bridge. No upstream bundled."""
    from pathlib import Path
    from src.experiment import file_hash
    from src.provenance import read_json
    bridge = config.get("bridge_path")
    record_path = config.get("verification_record")
    upstream = config.get("upstream") or {}
    if not bridge or not record_path or not Path(bridge).is_file() or not Path(record_path).is_file():
        raise RuntimeError("official CPD Online not integrated; local verified bridge and verification record required")
    record = read_json(record_path)
    if file_hash(record_path) != config.get("verification_record_sha256"):
        raise ValueError("Pin verification_record_sha256 before integrating official CPD")
    if not upstream.get("repository") or not upstream.get("commit"):
        raise ValueError("Official upstream repository and pinned commit required")
    if record.get("bridge_sha256") != file_hash(bridge) or record.get("upstream") != upstream:
        raise ValueError("CPD bridge checksum/upstream version mismatch")
    required = ("algorithm", "adaptation_differences", "logits_alignment", "template_mapping", "validation_run")
    if any(not record.get(k) for k in required) or record.get("fitting_split") not in ("train", "none"):
        raise ValueError("CPD verification record lacks algorithm/mapping validation or used nontrain fitting")
    if record["logits_alignment"] != "template token i predicted by logits[i-1]":
        raise ValueError("CPD next-token alignment must be explicitly verified")
    return record


@dataclass
class LocalizationResult:
    status: str
    predicted_start_token: int | None = None  # original-text token index
    predicted_start_char: int | None = None
    anomaly_score: float | None = None
    reason: str = ""
    provenance: dict | None = None
    predicted_template_token: int | None = None
    mean_nll: float | None = None
    mean_entropy: float | None = None
    elapsed_seconds: float = 0.0

    def as_dict(self):
        return asdict(self)


def cusum(entropies, baseline, k, threshold):
    """Pure algorithm utility, arrays here are NOT evidence of model localization."""
    x, b = np.asarray(entropies, dtype=float), np.asarray(baseline, dtype=float)
    if x.ndim != 1 or b.ndim != 1 or not len(x) or len(b) < 2:
        raise ValueError("Nonempty stream and >=2 baseline observations required")
    if not np.isfinite(x).all() or not np.isfinite(b).all() or not np.isfinite([k, threshold]).all() or k < 0 or threshold <= 0:
        raise ValueError("Invalid CUSUM inputs")
    center = np.median(b)
    scale = 1.4826 * np.median(abs(b - center))
    if scale <= 1e-8:
        raise ValueError("Degenerate system entropy baseline")
    z = (x - center) / scale
    total, peak, start, trigger = 0.0, 0.0, 0, None
    for i, value in enumerate(z):
        if total <= 0:
            start = i
        total = max(0.0, total + float(value) - k)
        peak = max(peak, total)
        if total >= threshold and trigger is None:
            trigger = start
    return trigger, peak


def map_template_token(template_index, template_offsets, user_span, raw_offsets):
    """Reject ambiguous boundaries; character and token indices stay separate."""
    a, b = template_offsets[template_index]
    begin, end = user_span
    if not begin <= a < b <= end:
        raise ValueError("Template token crosses original text boundary")
    raw_char = a - begin
    matches = [i for i, (u, v) in enumerate(raw_offsets) if u <= raw_char < v]
    if len(matches) != 1:
        raise ValueError("Cannot uniquely map template token to original token")
    return matches[0], raw_char


def _rendered_span(rendered, text, label="raw"):
    """Locate an exact substring inside the rendered template; reject ambiguity."""
    if rendered.count(text) != 1:
        raise ValueError(f"Ambiguous {label} span after chat rendering")
    begin = rendered.index(text)
    return begin, begin + len(text)


def _encode_offsets(tokenizer, rendered):
    encoded = tokenizer(rendered, add_special_tokens=False,
                        return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    return encoded, offsets


def _span_positions(offsets, span):
    return [i for i, (a, b) in enumerate(offsets) if i > 0 and span[0] <= a < b <= span[1]]


def _reject_boundary_merges(offsets, span):
    # Crossing tokens would leave an unobserved part of the original input.
    if any(a < span[1] and b > span[0] and not span[0] <= a < b <= span[1]
           for a, b in offsets if a < b):
        raise ValueError("Tokenizer merged text with template boundary")


def _user_token_logprob_stats(model, tensors, positions, device):
    """logits[i-1] predicts template token i; entropy/NLL over the given positions.

    Only the required positions are materialized as float32; no second
    full-vocabulary tensor is retained.
    """
    import torch
    with torch.inference_mode():
        output = model(**tensors, use_cache=False)
        logits = output.logits[0, torch.tensor([i-1 for i in positions], device=device)].float()
        log_probs = logits.log_softmax(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1).cpu().numpy()
        targets = tensors["input_ids"][0, positions]
        nll = -log_probs[torch.arange(len(positions), device=device), targets].cpu().numpy()
    return entropy, nll


def full_input_fluency_stats(extractor, text):
    """Oracle-mode Length-Fluency statistics over the full input's user-text tokens.

    Shares custom_entropy_cusum_v1's rendering, span mapping and logits[i-1]
    alignment, so mean_nll/mean_entropy keep one definition across oracle and
    automatic modes. Statistics cover the rendered user span only; template and
    system tokens are excluded. Costs one extra model forward per sample. Every
    failure raises ValueError and leaves the caller's columns missing instead of
    fabricating statistics.
    """
    ext, tokenizer = extractor, extractor.tokenizer
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Nonempty full text required")
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Fast tokenizer with offset mappings required")
    rendered = ext._prepare_text(text)
    user_span = _rendered_span(rendered, text)
    encoded, offsets = _encode_offsets(tokenizer, rendered)
    if encoded["input_ids"].shape[1] > ext.max_input_tokens:
        raise ValueError("Fluency statistics refuse truncated input")
    user_positions = _span_positions(offsets, user_span)
    _reject_boundary_merges(offsets, user_span)
    if not user_positions:
        raise ValueError("No user tokens in rendered input")
    tensors = {k: v.to(ext.device) for k, v in encoded.items()}
    ext.forward_count = getattr(ext, "forward_count", 0) + 1
    entropy, nll = _user_token_logprob_stats(ext.model, tensors, user_positions, ext.device)
    return {"mean_nll": float(np.mean(nll)), "mean_entropy": float(np.mean(entropy)),
            "fluency_tokens": len(user_positions)}


class CPDAdapter:
    def __init__(self, extractor, config):
        self.extractor, self.config = extractor, dict(config)
        self.forward_count = 0

    def locate(self, full_text: str) -> LocalizationResult:
        started = time.perf_counter()
        backend = self.config.get("backend", "official")
        provenance = {"backend": backend, "config_hash": digest(self.config),
                      "input_hash": text_hash(full_text) if isinstance(full_text, str) else None,
                      "upstream": self.config.get("upstream"),
                      "adaptation": "median/MAD system baseline; one-sided positive entropy CUSUM; onset=last reset"}
        try:
            if not isinstance(full_text, str) or not full_text.strip():
                raise ValueError("Nonempty full text required")
            if backend == "official":
                result = self._official_locate(full_text, provenance)
            elif backend == "custom_entropy_cusum_v1":
                result = self._custom_locate(full_text, provenance)
            else:
                raise ValueError("Unknown CPD backend")
        except ValueError as exc:
            result = LocalizationResult("invalid", reason=str(exc), provenance=provenance)
        except Exception as exc:
            result = LocalizationResult("error", reason=str(exc), provenance=provenance)
        result.elapsed_seconds = time.perf_counter() - started
        return result

    def _official_locate(self, text, provenance):
        import importlib.util
        record = verify_official_bridge(self.config)
        bridge_spec = importlib.util.spec_from_file_location("shiftguard_verified_cpd_bridge", self.config["bridge_path"])
        module = importlib.util.module_from_spec(bridge_spec)
        bridge_spec.loader.exec_module(module)
        # The external bridge must call the actual pinned upstream implementation.
        # It receives full input/model only, never true boundary or research labels.
        result = module.locate(full_text=text, model=self.extractor.model,
                               tokenizer=self.extractor.tokenizer,
                               model_config=self.extractor.extraction_spec(None), config=dict(self.config))
        if not isinstance(result, dict) or result.get("status") not in ("ok", "no_change", "invalid", "error"):
            raise ValueError("Official bridge returned an invalid result contract")
        output = LocalizationResult(**{k: v for k, v in result.items() if k in LocalizationResult.__dataclass_fields__})
        if output.status in ("ok", "no_change") and (output.anomaly_score is None or not np.isfinite(output.anomaly_score)):
            raise ValueError("Actual finite official CPD anomaly score required")
        if output.status == "ok":
            tokenizer = self.extractor.tokenizer
            rendered = self.extractor._prepare_text(text)
            if not getattr(tokenizer, "is_fast", False) or rendered.count(text) != 1:
                raise ValueError("Cannot independently validate official template/raw mapping")
            offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            raw = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            token = output.predicted_template_token
            if not isinstance(token, int) or not 0 < token < len(offsets) or len(offsets) > self.extractor.max_input_tokens:
                raise ValueError("Invalid official template token index or truncated input")
            begin = rendered.index(text)
            raw_token, char = map_template_token(token, offsets, (begin, begin+len(text)), raw)
            if char <= 0 or (raw_token, char) != (output.predicted_start_token, output.predicted_start_char):
                raise ValueError("Official raw-token/character/template indices disagree")
        elif output.status == "no_change" and any(value is not None for value in (
                output.predicted_start_token, output.predicted_start_char, output.predicted_template_token)):
            raise ValueError("no_change must not fabricate a boundary")
        output.provenance = {**provenance, "verification": record, "bridge_result_provenance": output.provenance,
                             "official_integration": "user-supplied verified bridge",
                             "adaptation": record["adaptation_differences"]}
        return output

    def _custom_locate(self, text, provenance):
        ext, tokenizer = self.extractor, self.extractor.tokenizer
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("Fast tokenizer with offset mappings required")
        system = ext.system_prompt
        if not ext.use_chat_template or not system or not system.strip():
            raise ValueError("Custom CPD requires explicit system baseline in a chat template")
        rendered = ext._prepare_text(text)
        user_span = _rendered_span(rendered, text)
        system_span = _rendered_span(rendered, system, label="system")
        if system_span[1] > user_span[0]:
            raise ValueError("System baseline must precede user input")
        encoded, offsets = _encode_offsets(tokenizer, rendered)
        raw = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"].shape[1] > ext.max_input_tokens:
            raise ValueError("CPD refuses truncated full input")
        baseline_positions = _span_positions(offsets, system_span)
        user_positions = _span_positions(offsets, user_span)
        _reject_boundary_merges(offsets, user_span)
        if len(baseline_positions) < self.config.get("min_baseline_tokens", 8) or not user_positions:
            raise ValueError("Insufficient system baseline or original user tokens")
        tensors = {k: v.to(ext.device) for k, v in encoded.items()}
        self.forward_count += 1
        positions = baseline_positions + user_positions
        entropy, nll = _user_token_logprob_stats(ext.model, tensors, positions, ext.device)
        nbase = len(baseline_positions)
        onset, score = cusum(entropy[nbase:], entropy[:nbase], self.config.get("k", 0.0),
                              self.config.get("threshold", 8.0))
        provenance.update(template_hash=ext.extraction_spec(None)["template_hash"],
                          model=ext.extraction_spec(None)["model"],
                          revision=ext.extraction_spec(None)["revision"],
                          logits_alignment="template token i predicted by logits[i-1]",
                          raw_special_tokens=False, global_fitting="none; per-input system baseline",
                          official_equivalence="not verified")
        common = {"anomaly_score": float(score), "provenance": provenance,
                  "mean_nll": float(np.mean(nll[nbase:])), "mean_entropy": float(np.mean(entropy[nbase:]))}
        if onset is None:
            return LocalizationResult("no_change", reason="No CUSUM crossing", **common)
        token = user_positions[onset]
        raw_token, char = map_template_token(token, offsets, user_span, raw["offset_mapping"])
        if char <= 0:
            return LocalizationResult("invalid", reason="Predicted prefix is empty", **common)
        return LocalizationResult("ok", raw_token, char, predicted_template_token=token, **common)
