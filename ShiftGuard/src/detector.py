"""Automatic detection takes only full_prompt; oracle remains a separate API."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
import numpy as np
import pandas as pd

from src.classifier import predict_scores
from src.concepts import compute_semantic_features
from src.provenance import check_spec
from src.safety_shift import compute_delta, compute_shift_features


@dataclass
class DetectionResult:
    probability: float | None
    decision: int | None
    status: str
    localization: dict
    features: dict
    timing: dict
    reason: str | None = None
    feature_mode: str = "cpd"

    def as_dict(self):
        return asdict(self)


class Detector:
    def __init__(self, extractor, localizer, bundle, concepts=None, failure_policy="abstain"):
        self.extractor, self.localizer, self.bundle, self.concepts = extractor, localizer, bundle, concepts
        if failure_policy not in ("abstain", "flag"):
            raise ValueError("failure_policy must be abstain or flag")
        self.failure_policy = failure_policy
        self.layer = bundle["metadata"]["extraction_spec"]["layer"]
        if bundle["metadata"].get("feature_mode") != "cpd":
            raise ValueError("Automatic detector requires separately trained/calibrated CPD artifact")
        columns = set(bundle["feature_cols"])
        if not columns.intersection({"S_H", "h_plus_norm"}):
            raise ValueError("Automatic detector needs a declared static representation feature for no_change fallback")
        if columns.intersection({"S_J", "S_R", "cosine_similarity", "l2_distance", "h_minus_norm"}) and "shift_missing" not in columns:
            raise ValueError("Automatic fusion requires an explicit shift_missing feature")
        check_spec(extractor.extraction_spec(self.layer), bundle["metadata"]["extraction_spec"])
        if concepts:
            check_spec(concepts.metadata["extraction_spec"], extractor.extraction_spec(self.layer))
        if (concepts.metadata if concepts else None) != bundle["metadata"].get("concepts"):
            raise ValueError("Concept artifact differs from the trained detector")
        if concepts and concepts.metadata["train_manifest_hash"] != bundle["metadata"].get("manifest_hash"):
            raise ValueError("Concept train membership differs from detector training split")
        if not bundle["threshold"].get("calibrated"):
            raise ValueError("Calibrated validation threshold required")
        expected = bundle["metadata"].get("cpd_config")
        if expected != localizer.config:
            raise ValueError("CPD training/inference configuration mismatch")
        if bundle["metadata"].get("failure_policy") != failure_policy:
            raise ValueError("Training/inference failure policy mismatch")

    def detect(self, full_prompt: str) -> DetectionResult:
        start = time.perf_counter()
        features, representations, metadata, timing = extract_auto_features(
            full_prompt, self.extractor, self.localizer, self.layer, self.concepts)
        self.last_representations, self.last_metadata = representations, metadata
        loc = metadata["localization"]
        if metadata["status"] != "ok":
            return DetectionResult(None, 1 if self.failure_policy == "flag" else None,
                                   metadata["status"], loc, features,
                                   {**timing, "total": time.perf_counter()-start}, metadata["reason"])
        clf_start = time.perf_counter()
        try:
            probability = float(predict_scores(self.bundle["pipeline"], pd.DataFrame([features]),
                                               self.bundle["feature_cols"])[0])
            decision = int(probability >= self.bundle["threshold"]["threshold"])
            timing["classifier"] = time.perf_counter() - clf_start
            return DetectionResult(probability, decision, "ok", loc, features,
                                   {**timing, "total": time.perf_counter()-start})
        except Exception as exc:
            return DetectionResult(None, 1 if self.failure_policy == "flag" else None, "error", loc, features,
                                   {**timing, "total": time.perf_counter()-start}, str(exc))


def extract_auto_features(full_prompt, extractor, localizer, layer, concepts=None):
    """Training and inference share this path; no true boundaries are accepted."""
    if not isinstance(full_prompt, str) or not full_prompt.strip():
        from src.cpd_adapter import LocalizationResult
        reason = "Nonempty full text required"
        return {}, {}, {"status": "invalid", "reason": reason,
                        "localization": LocalizationResult("invalid", reason=reason).as_dict()}, {}
    features = {"input_chars": len(full_prompt), "shift_missing": 1,
                "localization_no_change": 0, "S_H_missing": 1, "S_J_missing": 1,
                "S_J_static_missing": 1, "S_R_missing": 1}
    vectors, timing = {}, {}
    loc = localizer.locate(full_prompt)
    metadata = {"localization": loc.as_dict(), "status": "ok", "reason": None}
    timing["localization"] = loc.elapsed_seconds
    if loc.status in ("invalid", "error"):
        metadata.update(status=loc.status, reason=loc.reason)
        return features, vectors, metadata, timing
    try:
        begun = time.perf_counter()
        hp, mp = extractor.encode_with_metadata([full_prompt], layer)
        if mp[0]["truncated"]:
            raise ValueError("Truncated full input")
        hp = hp[0]
        features.update(input_tokens=mp[0]["token_length"], h_plus_norm=float(np.linalg.norm(hp)),
                        anomaly_score=loc.anomaly_score, mean_nll=loc.mean_nll, mean_entropy=loc.mean_entropy)
        vectors["h_plus"] = hp
        metadata["plus"] = mp
        hm = None
        if loc.status == "ok":
            char = loc.predicted_start_char
            if not isinstance(char, int) or not 0 < char < len(full_prompt):
                raise ValueError("Invalid predicted character boundary")
            hm, mm = extractor.encode_with_metadata([full_prompt[:char]], layer)
            if mm[0]["truncated"]:
                raise ValueError("Truncated predicted prefix")
            hm = hm[0]
            vectors.update(h_minus=hm, delta=compute_delta(hm, hp))
            metadata["minus"] = mm
            features.update(compute_shift_features(hm, hp).as_dict(), prefix_tokens=mm[0]["token_length"], shift_missing=0)
        else:
            features["localization_no_change"] = 1
            # Static fallback: missing indicators + h_plus/concepts; no oracle substitution.
            features.update({k: None for k in ("cosine_similarity", "l2_distance", "h_minus_norm", "prefix_tokens", "delta_zero")})
        if concepts:
            semantic = compute_semantic_features(hm, hp, concepts)
            features.update(semantic["features"])
            metadata["semantic_validity"] = semantic["validity"]
        timing["representations_and_features"] = time.perf_counter() - begun
    except Exception as exc:
        metadata.update(status="error", reason=str(exc))
    return features, vectors, metadata, timing
