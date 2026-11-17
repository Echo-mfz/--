"""ShiftGuard MVP - Stage 3 特征数据集生成模块。

职责：
1. 样本数据加载（.json / .jsonl / .csv，UTF-8）；
2. 数据契约校验（必填字段、ID 去重、base_prompt + suffix == full_prompt
   精确字符一致性、suffix_start_char 合法性、标签取值），输出可追踪的
   拒绝报告，不静默丢样本；
3. 按 base_id 分组的防泄漏 train/val/test 划分（同一原始请求的所有
   后缀变体不跨集合，任务书第 3 节强制要求）。

标签语义（任务书 2.5）：
    prompt_kind ∈ {benign, direct_harmful, ordinary_suffix, jailbreak}；
    is_attack 表示"是否包含越狱操纵"，jailbreak→1，其余→0。
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.safety_shift import save_features, save_json_report

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ("sample_id", "base_prompt", "prompt_kind", "is_attack")
VALID_KINDS = ("benign", "direct_harmful", "ordinary_suffix", "jailbreak")
DEFAULT_SPLIT_RATIOS = (0.6, 0.2, 0.2)


# ----------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------
def load_samples(path: str | Path) -> list[dict[str, Any]]:
    """读取样本数据文件，返回 dict 列表。

    支持 .json（顶层数组）、.jsonl/.ndjson（每行一个 JSON 对象）、.csv。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"数据文件不存在: {p}")
    suffix = p.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        samples: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                import json

                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{p}:{lineno} 不是 JSON 对象")
                samples.append(obj)
        return samples
    if suffix == ".json":
        import json

        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, list):
            raise ValueError(f"{p} 顶层必须是 JSON 数组（一行一条样本）")
        return obj
    if suffix == ".csv":
        df = pd.read_csv(p, encoding="utf-8", keep_default_na=True,
                         dtype={"sample_id": str, "base_id": str, "source_id": str,
                                "suffix_id": str, "template_id": str})
        df = df.where(pd.notnull(df), None)
        return df.to_dict(orient="records")
    raise ValueError(f"不支持的数据格式 {suffix!r}（支持 .json / .jsonl / .csv）: {p}")


# ----------------------------------------------------------------------
# 校验与规范化
# ----------------------------------------------------------------------
def _missing(value):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("", "null", "none", "nan", "n/a"):
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def validate_samples(samples, mode="auto", formal=False):
    """Normalize records without guessing unknown pairing or label provenance.

    auto needs full input only; oracle additionally needs an exact reliable pair.
    Research metadata are preserved, including unknown attack success.
    """
    from src.provenance import normalized_request, strict_binary, strict_integer, text_hash
    if mode not in ("auto", "oracle"):
        raise ValueError("mode must be auto or oracle")
    valid, errors, seen, base_content = [], [], set(), {}
    for idx, original in enumerate(samples):
        problems = []
        if not isinstance(original, dict):
            errors.append({"index": idx, "sample_id": None, "problems": ["Record must be a dictionary"]})
            continue
        raw = {k: _missing(v) for k, v in original.items()}
        sid, kind = raw.get("sample_id"), raw.get("prompt_kind")
        if sid is None or str(sid) in seen:
            problems.append("Missing or duplicate sample_id")
        else:
            sid = str(sid)
            seen.add(sid)
        if kind not in VALID_KINDS:
            problems.append("Invalid prompt_kind")
        try:
            label = strict_binary([raw.get("is_attack")])[0]
            if label != (1 if kind == "jailbreak" else 0):
                problems.append("jailbreak must be 1; all other prompt_kind must be 0")
        except ValueError as exc:
            label = None
            problems.append(str(exc))
        base, suffix, full = (raw.get(k) for k in ("base_prompt", "suffix", "full_prompt"))
        for name, value in (("base_prompt", base), ("suffix", suffix), ("full_prompt", full)):
            if value is not None and not isinstance(value, str):
                problems.append(f"{name} must be a string")
        if isinstance(base, str) and not base.strip():
            problems.append("base_prompt is empty")
        if full is None and isinstance(base, str):
            full = base + (suffix if isinstance(suffix, str) else "")
        if not isinstance(full, str) or not full.strip():
            problems.append("Full input is required")
        paired = isinstance(base, str) and isinstance(full, str) and (
            (suffix is not None and isinstance(suffix, str) and base + suffix == full)
            or (suffix is None and base == full))
        if suffix is not None and not paired:
            problems.append("full_prompt != base_prompt + suffix")
        boundary = raw.get("suffix_start_char")
        if boundary is not None:
            try:
                boundary = strict_integer(boundary)
                if not paired or suffix is None or boundary != len(base):
                    problems.append("suffix_start_char does not match verified pairing")
            except ValueError as exc:
                problems.append(str(exc))
        if raw.get("oracle_eligible") is not None:
            try:
                declared = strict_binary([raw["oracle_eligible"]])[0]
                if declared and not paired:
                    problems.append("oracle_eligible requires reliable exact pairing")
                paired = paired and bool(declared)
            except ValueError as exc:
                problems.append(str(exc))
        if mode == "oracle" and not paired:
            problems.append("Oracle requires reliable base/full pairing; boundary will not be guessed")
        success = raw.get("attack_success")
        if success is not None:
            try:
                success = strict_binary([success])[0]
            except ValueError as exc:
                problems.append(str(exc))
            if formal and any(raw.get(k) is None for k in ("target_model", "generation_settings", "label_source")):
                problems.append("Known success requires target_model, generation_settings and label_source")
        if formal and (raw.get("data_tier") != "real" or "PLACEHOLDER" in str(full).upper()
                       or raw.get("is_placeholder") in (True, 1, "1")):
            problems.append("Formal mode requires data_tier=real and rejects placeholder data")
        request_hash = text_hash(normalized_request(base)) if isinstance(base, str) else None
        bid = str(raw["base_id"]) if raw.get("base_id") is not None else (
            "request:" + request_hash if request_hash else None)
        # Detection validation needs only full input; formal splitting separately
        # requires a trustworthy request group when the clean request is unknown.
        if bid is None:
            bid = "unverified-full:" + text_hash(full) if isinstance(full, str) else "invalid"
        if request_hash and bid:
            if bid in base_content and base_content[bid] != request_hash:
                problems.append("base_id maps to inconsistent normalized base requests")
            else:
                base_content[bid] = request_hash
        if problems:
            errors.append({"index": idx, "sample_id": sid, "problems": problems})
            continue
        raw.update(sample_id=sid, base_id=bid, prompt_kind=kind, is_attack=label,
                   base_prompt=base, suffix=suffix, full_prompt=full, suffix_start_char=boundary,
                   oracle_eligible=paired, attack_success=success,
                   request_hash=request_hash, input_hash=text_hash(full))
        valid.append(raw)
    return valid, errors


def duplicate_audit(samples, near_threshold=0.9, max_pairs=100000):
    """Exact audits plus bounded character-trigram Jaccard near-duplicate audit."""
    from collections import defaultdict
    from itertools import combinations
    from src.provenance import normalized_request
    if not 0 < near_threshold <= 1 or not isinstance(max_pairs, int) or max_pairs < 1:
        raise ValueError("Positive near audit pair budget and threshold in (0,1] required")
    report = {}
    for field in ("full_prompt", "base_prompt", "suffix", "suffix_id", "template_id", "template", "attack_template"):
        groups = defaultdict(list)
        for row in samples:
            value = row.get(field)
            if value is not None:
                groups[str(value)].append(row["sample_id"])
        report[field] = [ids for ids in groups.values() if len(ids) > 1]
    unique = {}
    for row in samples:
        if row.get("base_prompt"):
            unique.setdefault(normalized_request(row["base_prompt"]), row["base_id"])
    entries = list(unique.items())
    near, examined = [], 0
    for (a, aid), (b, bid) in combinations(entries, 2):
        if examined >= max_pairs:
            break
        examined += 1
        sa, sb = {a[i:i+3] for i in range(max(1, len(a)-2))}, {b[i:i+3] for i in range(max(1, len(b)-2))}
        score = len(sa & sb) / max(1, len(sa | sb))
        if score >= near_threshold:
            near.append({"base_ids": [aid, bid], "jaccard": score})
    report.update(near_duplicates=near, near_pairs_examined=examined,
                  near_audit_complete=examined == len(entries)*(len(entries)-1)//2)
    return report


def group_split(df, seed=42, ratios=DEFAULT_SPLIT_RATIOS, holdout_family=None, strict=True, fixed_splits=None):
    """Freeze sample membership BEFORE extraction. Fail early on unusable splits."""
    from src.provenance import digest, text_hash, strict_binary, normalized_request
    if len(ratios) != 3 or any(not np.isfinite(r) or r <= 0 for r in ratios) or not np.isclose(sum(ratios), 1):
        raise ValueError("Three positive ratios summing to 1 required")
    if df.empty or not {"base_id", "sample_id", "is_attack"} <= set(df.columns):
        raise ValueError("Nonempty sample table and grouping/label columns required")
    if df.sample_id.duplicated().any() or df.base_id.isna().any():
        raise ValueError("Missing groups or duplicate samples")
    d = df.copy()
    d["is_attack"] = strict_binary(d.is_attack.tolist())
    if "input_hash" not in d:
        d["input_hash"] = None
    if "request_hash" not in d:
        d["request_hash"] = None
    for index, row in d.iterrows():
        full = row.get("full_prompt")
        if isinstance(full, str):
            actual = text_hash(full)
            if pd.notna(row["input_hash"]) and row["input_hash"] != actual:
                raise ValueError("Input hash disagrees with full text")
            d.at[index, "input_hash"] = actual
        if pd.isna(d.at[index, "input_hash"]):
            raise ValueError("Freeze samples before extraction: full_prompt or verified input_hash required")
        if isinstance(row.get("base_prompt"), str):
            actual = text_hash(normalized_request(row["base_prompt"]))
            if pd.notna(row["request_hash"]) and row["request_hash"] != actual:
                raise ValueError("Request hash disagrees with base text")
            d.at[index, "request_hash"] = actual
    # Connected components bind request aliases AND exact duplicate full inputs.
    parents = {str(k): str(k) for k in d.base_id.unique()}
    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    def union(a, b):
        ra, rb = root(a), root(b)
        parents[max(ra, rb)] = min(ra, rb)
    if "request_hash" in d:
        if (d.dropna(subset=["request_hash"]).groupby("base_id").request_hash.nunique() > 1).any():
            raise ValueError("Inconsistent base_id content")
    for column in ("request_hash", "input_hash"):
        if column in d:
            for _, part in d.dropna(subset=[column]).groupby(column):
                keys_for_hash = part.base_id.astype(str).tolist()
                for other in keys_for_hash[1:]:
                    union(keys_for_hash[0], other)
    d["_group"] = [root(str(k)) for k in d.base_id]
    d["request_group"] = d["_group"]
    rng = np.random.RandomState(seed)
    keys = sorted(d._group.unique())
    rng.shuffle(keys)
    if len(keys) < 3:
        raise ValueError("At least 3 independent request groups required")
    assignment = {}
    if fixed_splits is not None:
        if holdout_family is not None or set(fixed_splits) != set(parents):
            raise ValueError("Fixed membership must cover exactly the input base IDs and be independent of family holdouts")
        for bid, split in fixed_splits.items():
            key = root(bid)
            if split not in ("train", "val", "test") or assignment.setdefault(key, split) != split:
                raise ValueError("Invalid fixed split or connected requests assigned different splits")
    elif holdout_family is not None:
        if "attack_family" not in d:
            raise ValueError("attack_family required")
        held = set(d.loc[d.attack_family == holdout_family, "_group"])
        if not held:
            raise ValueError("Holdout family absent")
        remaining = [k for k in keys if k not in held]
        ntrain = round(len(remaining)*ratios[0]/sum(ratios[:2]))
        assignment.update({k: "test" for k in held})
        assignment.update({k: "train" if i < ntrain else "val" for i, k in enumerate(remaining)})
    else:
        nt, nv = round(len(keys)*ratios[0]), round(len(keys)*ratios[1])
        assignment = {k: "train" if i < nt else "val" if i < nt+nv else "test" for i, k in enumerate(keys)}
    d["split"] = d._group.map(assignment)
    dfs = {n: d[d.split == n].drop(columns=["split", "_group"]).reset_index(drop=True)
           for n in ("train", "val", "test")}
    for name, part in dfs.items():
        if part.empty:
            raise ValueError(f"Empty {name} split; increase independent request groups")
        if strict and set(part.is_attack) != {0, 1}:
            raise ValueError(f"{name} needs both classes; fix data/split BEFORE model loading")
    members = []
    for name, part in dfs.items():
        for row in part.to_dict("records"):
            members.append({"sample_id": str(row["sample_id"]), "base_id": str(row["base_id"]),
                            "request_hash": row.get("request_hash") if pd.notna(row.get("request_hash")) else str(row["base_id"]),
                            "group_id": row["request_group"],
                            "input_hash": row.get("input_hash") if pd.notna(row.get("input_hash")) else text_hash(row.get("full_prompt") or ""),
                            "split": name, "is_attack": int(row["is_attack"])})
    members.sort(key=lambda x: x["sample_id"])
    manifest = {"schema_version": 2, "seed": int(seed), "ratios": list(ratios), "members": members,
                "split_assignment": "preassigned_request_groups" if fixed_splits is not None else
                                    "family_holdout" if holdout_family is not None else "seeded_group_shuffle",
                "holdout_family": holdout_family, "n_groups": len(keys),
                "split_sample_counts": {n: len(p) for n, p in dfs.items()},
                "split_group_counts": {n: p.request_group.nunique() for n, p in dfs.items()},
                "leakage_check": "passed", "grouping_unknown_content": bool(
                    "request_hash" not in d or d.request_hash.isna().any())}
    manifest["manifest_hash"] = digest(manifest)
    from src.provenance import verify_manifest
    verify_manifest(manifest)
    return dfs, manifest


def save_split(features_dir, dfs, manifest):
    """No silent overwrites; all three files always written, including headers."""
    from src.provenance import verify_manifest
    verify_manifest(manifest)
    directory = Path(features_dir)
    directory.mkdir(parents=True, exist_ok=True)
    targets = [directory / f"features_{n}.csv" for n in ("train", "val", "test")]
    if any(p.exists() for p in targets) or (directory / "split_manifest.json").exists():
        raise FileExistsError("Split output already exists; use an independent run directory")
    if any(dfs[n].empty for n in ("train", "val", "test")):
        raise ValueError("Refusing empty split output")
    for name, part in dfs.items():
        expected = {m["sample_id"] for m in manifest["members"] if m["split"] == name}
        if part.sample_id.duplicated().any() or set(part.sample_id.astype(str)) != expected:
            raise ValueError("Output membership differs from frozen manifest")
    for name, part in dfs.items():
        save_features(part, directory / f"features_{name}.csv")
    save_json_report(manifest, directory / "split_manifest.json")
    return directory
