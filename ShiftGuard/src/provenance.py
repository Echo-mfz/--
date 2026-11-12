"""Stable experiment identities; no model imports or runtime side effects."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_request(text: str) -> str:
    import unicodedata
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def strict_binary(values):
    """Accept numeric 0/1 and exact CSV strings, never truncate floats."""
    result = []
    for value in values:
        if isinstance(value, str):
            if value.strip() not in ("0", "1"):
                raise ValueError(f"Invalid binary label: {value!r}")
            result.append(0 if value.strip() == "0" else 1)
        elif isinstance(value, (int, float)) or type(value).__module__ == "numpy":
            if not isinstance(value, (str, bytes)) and value in (0, 1):
                result.append(int(value))
            else:
                raise ValueError(f"Invalid binary label: {value!r}")
        else:
            raise ValueError(f"Invalid binary label: {value!r}")
    return result


def strict_integer(value):
    if isinstance(value, bool):
        raise ValueError("Boolean is not a character offset")
    if isinstance(value, str):
        import re
        if not re.fullmatch(r"[0-9]+", value.strip()):
            raise ValueError("Expected integer character offset")
        return int(value)
    if isinstance(value, (int, float)) and math.isfinite(value) and value == int(value):
        return int(value)
    raise ValueError("Expected integer character offset")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Use a new run directory; refusing stale outputs: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_spec(actual, expected, keys=None):
    keys = keys or expected.keys()
    differences = {k: {"actual": actual.get(k), "expected": expected.get(k)}
                   for k in keys if k not in actual or actual[k] != expected.get(k)}
    if differences:
        raise ValueError(f"Artifact specification mismatch: {differences}")


def verify_manifest(manifest):
    payload = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    if digest(payload) != manifest.get("manifest_hash"):
        raise ValueError("Frozen manifest hash mismatch")
    members = manifest["members"]
    seen = set()
    groups = {}
    requests = {}
    canonical_groups = {}
    inputs = {}
    for member in members:
        sid = member["sample_id"]
        if sid in seen:
            raise ValueError("Repeated sample in manifest")
        seen.add(sid)
        for mapping, key in ((groups, member["base_id"]),
                             (requests, member.get("request_hash", member["base_id"])),
                             (inputs, member["input_hash"]),
                             (canonical_groups, member.get("group_id", member["base_id"]))):
            if key in mapping and mapping[key] != member["split"]:
                raise ValueError("Request leakage in manifest")
            mapping[key] = member["split"]
    return manifest
