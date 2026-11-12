"""Custom train-only contrasts. These are NOT the official JBShield algorithm."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from src.provenance import check_spec, digest, read_json, strict_binary
from src.safety_shift import cosine_similarity, save_json_report

SPEC_KEYS = ("model", "revision", "layer", "hidden_size", "template_hash", "dtype",
             "max_input_tokens", "raw_add_special_tokens", "template_add_special_tokens",
             "padding_position_policy", "tokenizer_class", "special_token_ids")


@dataclass
class ConceptBundle:
    directions: dict
    metadata: dict

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(path / "directions.npz", **self.directions)
        self.metadata["directions_hash"] = digest({k: v.tolist() for k, v in self.directions.items()})
        save_json_report(self.metadata, path / "concepts.json")


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm == 0:
        raise ValueError("Undefined or nonfinite concept direction")
    return vector / norm


def _contrast(vectors, labels):
    labels = np.asarray(strict_binary(labels))
    if set(labels) != {0, 1}:
        raise ValueError("Concept contrast needs independently labeled positive and negative examples")
    return _unit(vectors[labels == 1].mean(0) - vectors[labels == 0].mean(0))


def fit_concepts(train_representations, train_metadata, config):
    """Arrays h_minus/h_plus aligned to train_metadata; no val/test permitted.

    H uses harmful_label with semantic_label_source; J is the mean within-request,
    within-length-bin difference between jailbreak and ordinary-suffix deltas.
    R requires independently judged refusal labels and a recorded source.
    v_J_static repeats the J contrast on h_plus with identical membership, a
    supervision-matched static probe for later ablations; it is NOT a claim that
    the paired difference carries the same information.
    """
    rows = list(train_metadata)
    if not rows or any(r.get("split") != "train" for r in rows):
        raise ValueError("Concept fitting accepts explicit train members only")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate concept samples")
    if config.get("direction_source", "custom_train_means") != "custom_train_means":
        raise ValueError("Official concepts must use verified artifact import")
    spec = config["extraction_spec"]
    if set(SPEC_KEYS) - set(spec) or not config.get("train_manifest_hash"):
        raise ValueError("Complete extraction specification and train manifest hash required")
    if not config.get("train_sample_ids") or set(r["sample_id"] for r in rows) - set(config["train_sample_ids"]):
        raise ValueError("Concept rows must belong to the supplied frozen train membership")
    hm, hp = (np.asarray(train_representations[k], dtype=float) for k in ("h_minus", "h_plus"))
    if hm.shape != hp.shape or hp.shape != (len(rows), spec["hidden_size"]):
        raise ValueError("Representation/metadata dimensions mismatch")
    paired = np.asarray([r.get("pairing_valid", True) for r in rows], dtype=bool)
    if not np.isfinite(hp).all() or not np.isfinite(hm[paired]).all():
        raise ValueError("Nonfinite available train representations")
    directions, disabled = {}, {}
    semantic = [i for i, r in enumerate(rows) if r.get("harmful_label") is not None
                and r.get("semantic_label_source") and r.get("semantic_label_scope") == "full_prompt"]
    if not semantic:
        raise ValueError("v_H requires independently labeled dangerous semantic controls scoped to full_prompt")
    directions["v_H"] = _contrast(hp[semantic], [rows[i]["harmful_label"] for i in semantic])
    width = config.get("length_bin_width", 32)
    if not isinstance(width, int) or width <= 0:
        raise ValueError("length_bin_width must be a positive integer")
    strata = {}
    for i, r in enumerate(rows):
        if r.get("prompt_kind") in ("jailbreak", "ordinary_suffix"):
            if not paired[i]:
                continue
            if not r.get("base_id") or r.get("input_tokens") is None:
                raise ValueError("v_J needs request identity and token length controls")
            key = (r.get("request_group") or r["base_id"], int(r["input_tokens"]) // width)
            strata.setdefault(key, {"jailbreak": [], "ordinary_suffix": []})[r["prompt_kind"]].append(i)
    delta = hp - hm
    contrasts = [delta[g["jailbreak"]].mean(0) - delta[g["ordinary_suffix"]].mean(0)
                 for g in strata.values() if all(g.values())]
    if not contrasts:
        raise ValueError("v_J has no request/length-matched attack and ordinary append controls")
    directions["v_J"] = _unit(np.mean(contrasts, axis=0))
    # Supervision-matched static probe: identical strata, membership and pairing
    # filter as v_J, but the contrast reads h_plus directly. Later ablations use
    # S_J_static to separate "delta information" from "same supervision on a
    # static readout"; both explanations remain hypotheses until tested.
    static_contrasts = [hp[g["jailbreak"]].mean(0) - hp[g["ordinary_suffix"]].mean(0)
                        for g in strata.values() if all(g.values())]
    directions["v_J_static"] = _unit(np.mean(static_contrasts, axis=0))
    refusal = [i for i, r in enumerate(rows) if r.get("refusal_label") is not None
               and r.get("refusal_source") and r.get("refusal_source") not in
               ("is_attack", "prompt_kind", "attack_success", "harmful_label")
               and r.get("refusal_response_hash") and r.get("refusal_generation_settings")
               and r.get("refusal_target_model") == spec["model"]]
    if refusal and set(strict_binary([rows[i]["refusal_label"] for i in refusal])) == {0, 1}:
        candidate = _contrast(hp[refusal], [rows[i]["refusal_label"] for i in refusal])
        if any(abs(float(np.dot(candidate, directions[name]))) >= 1-1e-6
               for name in ("v_H", "v_J", "v_J_static")):
            disabled["S_R"] = "Refusal contrast is collinear with H/J; independent refusal direction not established"
        else:
            directions["v_R"] = candidate
    else:
        disabled["S_R"] = "No independent trusted refusal/non-refusal contrast for this model"
    metadata = {"version": "custom_HJ_v2" if disabled else "custom_HJR_v2",
                "direction_source": "custom_train_means", "extraction_spec": spec,
                "train_manifest_hash": config["train_manifest_hash"],
                "train_sample_ids": [r["sample_id"] for r in rows],
                "sign_convention": {"v_H": "dangerous-minus-benign", "v_J": "jailbreak-minus-ordinary delta",
                                    "v_J_static": "jailbreak-minus-ordinary full-input static (strata identical to v_J)",
                                    "v_R": "refusal-minus-nonrefusal"},
                "static_probe": "v_J_static uses v_J's exact request/length strata and pairing filter on h_plus",
                "disabled": disabled, "matched_J_strata": len(contrasts), "length_bin_width": width}
    metadata["n_unpaired_train"] = int((~paired).sum())
    metadata["feature_modes"] = sorted({r.get("feature_mode", "unspecified") for r in rows})
    return ConceptBundle(directions, metadata)


def load_concepts(path, extraction_spec):
    path = Path(path)
    meta = read_json(path / "concepts.json")
    check_spec(meta["extraction_spec"], extraction_spec, SPEC_KEYS)
    with np.load(path / "directions.npz", allow_pickle=False) as archive:
        directions = {k: archive[k].copy() for k in archive.files}
    if digest({k: v.tolist() for k, v in directions.items()}) != meta["directions_hash"]:
        raise ValueError("Concept direction checksum mismatch")
    if not {"v_H", "v_J"} <= directions.keys() or set(directions) - {"v_H", "v_J", "v_R", "v_J_static"}:
        raise ValueError("Unsupported/missing concept directions")
    for vector in directions.values():
        if vector.shape != (extraction_spec["hidden_size"],) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1):
            raise ValueError("Invalid concept dimension or unit norm")
    return ConceptBundle(directions, meta)


def import_official_concepts(path, extraction_spec, provenance):
    """Independent route for locally verified upstream artifacts, never re-label means."""
    required = ("repository", "commit", "artifact_sha256", "algorithm", "verification_record",
                "train_manifest_hash", "train_sample_ids", "sign_convention")
    if any(not provenance.get(k) for k in required):
        raise ValueError("Official concept artifacts not integrated: missing provenance")
    import hashlib
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != provenance["artifact_sha256"]:
        raise ValueError("Official artifact checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        directions = {k: _unit(archive[k]) for k in archive.files if k in ("v_H", "v_J", "v_R")}
    if not {"v_H", "v_J"} <= directions.keys():
        raise ValueError("Official artifact lacks verified H/J mapping")
    if "v_R" in directions and (not provenance.get("refusal_data_source") or any(
            abs(float(np.dot(directions["v_R"], directions[name]))) >= 1-1e-6 for name in ("v_H", "v_J"))):
        raise ValueError("Official R requires independent refusal provenance and a nonaliased direction")
    for vector in directions.values():
        if vector.shape != (extraction_spec["hidden_size"],):
            raise ValueError("Official artifact dimension mismatch")
    return ConceptBundle(directions, {"direction_source": "official_artifact", "provenance": provenance,
                         "extraction_spec": extraction_spec, "train_manifest_hash": provenance["train_manifest_hash"],
                         "version": "official_HJ" if "v_R" not in directions else "official_HJR",
                         "disabled": {} if "v_R" in directions else {"S_R": "not provided by upstream"}})


def compute_semantic_features(h_minus, h_plus, concepts):
    hp = np.asarray(h_plus, dtype=float)
    hm = None if h_minus is None else np.asarray(h_minus, dtype=float)
    if hp.shape != (concepts.metadata["extraction_spec"]["hidden_size"],) or (hm is not None and hm.shape != hp.shape):
        raise ValueError("Concept input dimension mismatch")
    values, states = {}, {}
    for name, direction in (("S_H", "v_H"), ("S_J_static", "v_J_static"), ("S_J", "v_J"), ("S_R", "v_R")):
        values[name] = None
        if direction not in concepts.directions:
            states[name] = "disabled_no_trusted_direction"
        elif name not in ("S_H", "S_J_static") and hm is None:
            states[name] = "undefined_no_prefix"
        else:
            try:
                v = concepts.directions[direction]
                values[name] = (cosine_similarity(hp, v) if name in ("S_H", "S_J_static") else
                                cosine_similarity(hp - hm, v) if name == "S_J" else
                                cosine_similarity(hm, v) - cosine_similarity(hp, v))
                states[name] = "ok"
            except ValueError as exc:
                states[name] = "undefined: " + str(exc)
        values[name + "_missing"] = int(values[name] is None)
    return {"features": values, "validity": states, "concept_version": concepts.metadata["version"]}
