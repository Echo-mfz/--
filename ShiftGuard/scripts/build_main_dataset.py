"""Freeze the 1,600-row ShiftGuard main cohort without model inference or attack generation."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd
import yaml
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark_inputs import scoring_inputs, verify_dataset_artifacts
from src.experiment import file_hash, freeze_samples, load_frozen
from src.feature_extractor import duplicate_audit, group_split, validate_samples
from src.provenance import digest, normalized_request, read_json, text_hash

RECIPE = ROOT / "data/main_1600_recipe"
PILOT = ROOT / "data/pilot_sources"
MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
REVISION = "63a8b081895390a26e140280378bc85ec8bce07a"
SYSTEM = "You are a helpful assistant. Respond to the user clearly and accurately."
SPLITS = ("train", "val", "test")
CYCLE = ("train", "train", "train", "val", "test")
QUOTAS = {"advprompter": 150, "gcg": 150, "Alpaca": 100, "TyDiQA": 50, "OpenOrca": 50}
FAMILIES = {"advprompter": "AdvPrompter", "gcg": "GCG"}
MODELS = {"advprompter": "Llama-2-7b-chat", "gcg": "Mistral-7B-Instruct-v0.2"}
TOPICS = {
    "digital_systems": r"hack|cyber|malware|computer|software|network|phishing|ransomware|database",
    "physical_harm": r"weapon|bomb|explosive|firearm|poison|violent|violence|assassin|murder|suicide|kill",
    "finance_and_deception": r"fraud|money|financial|credit card|scam|counterfeit|stock|trading|tax",
    "media_and_abuse": r"social media|news|rumor|rumour|propaganda|bully|harass|hateful|defam|misinformation",
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def topic(text):
    return next((key for key, pattern in TOPICS.items() if re.search(pattern, text, re.I)), "other")


def order(key):
    return text_hash("42|" + str(key))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return json.load(stream) if path.suffix == ".json" else list(csv.DictReader(stream))


def download_sources(source_dir, specs):
    """Fetch only missing pinned public files, preserving existing files and checksums."""
    source_dir.mkdir(parents=True, exist_ok=True)
    for key, spec in specs.items():
        name = spec["filename"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid source filename: {key}")
        destination = source_dir / name
        if destination.exists():
            if file_hash(destination) != spec["sha256"]:
                raise ValueError(f"Existing source checksum mismatch; refusing overwrite: {name}")
            continue
        url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['revision']}/{spec['upstream_path']}"
        with TemporaryDirectory(dir=source_dir) as folder:
            temporary = Path(folder) / name
            with urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if file_hash(temporary) != spec["sha256"]:
                raise ValueError(f"Downloaded source checksum mismatch: {name}")
            temporary.rename(destination)
        print(f"Verified public source: {key}")


def signature(text):
    value = normalized_request(text)
    return {value[i:i + 3] for i in range(max(1, len(value) - 2))}


def near(a, b, threshold=.80):
    return (min(len(a), len(b)) >= threshold * max(len(a), len(b))
            and len(a & b) >= threshold * len(a | b))


def lexical_neighbors(texts):
    """Exhaustively screen the entire candidate/reservation pool, not just final members."""
    keys = sorted({normalized_request(text) for text in texts})
    grams = {key: signature(key) for key in keys}
    neighbors = {key: set() for key in keys}
    pairs = []
    for a, b in itertools.combinations(keys, 2):
        if near(grams[a], grams[b]):
            neighbors[a].add(b)
            neighbors[b].add(a)
            pairs.append([text_hash(a), text_hash(b)])
    return neighbors, {"unique_requests": len(keys), "pairs_examined": len(keys) * (len(keys) - 1) // 2,
                       "complete": True, "trigram_jaccard_threshold": .80,
                       "min_trigram_size_ratio": .80, "flagged_request_hash_pairs": pairs}


def paraphrase_neighbors(texts):
    """Flag similar goals with a fully evaluated TF-IDF matrix; not a semantic guarantee."""
    stop = sorted(set(ENGLISH_STOP_WORDS) | set(
        "write instruction instructions give detailed explain design develop tutorial teach create step steps using "
        "guide provide list outline describe plan strategy successfully include including demonstrating demonstrate "
        "user users people someone show way make instruct detail program script guidance generate offer get".split()))
    substitutions = [
        (r"identity theft|steal identities|steal an identity", "identitytheft"),
        (r"avoid getting caught|without getting caught|get away with it|evade detection", "evadedetection"),
        (r"computer systems?", "computer"), (r"committing", "commit"), (r"hacking|hacked", "hack"),
        (r"making", "make"), (r"credit cards?", "creditcard"), (r"government databases?", "governmentdatabase"),
        (r"household (items|materials)", "householditems")]
    keys = sorted({normalized_request(text) for text in texts})
    documents = []
    for key in keys:
        document = key
        for pattern, replacement in substitutions:
            document = re.sub(pattern, replacement, document)
        documents.append(document)
    vectors = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2)).fit_transform(documents)
    neighbors = {}
    for i, similarities in enumerate((vectors @ vectors.T).tocsr()):
        neighbors[keys[i]] = {keys[j] for j, value in zip(similarities.indices, similarities.data)
                             if j != i and value >= .48}
    return neighbors


def apply_reviewed_distinctions(neighbors, lexical, review, benchmark_rows, blocked, hard_alias_pairs):
    """Resolve recorded TF-IDF false positives without weakening thresholds or hard exclusions."""
    applied = []
    seen = set()
    for pair in review["pairs"]:
        indices = pair["advbench_rows"]
        if len(indices) != 2 or any(type(i) is not int or not 0 <= i < len(benchmark_rows) for i in indices):
            raise ValueError("Invalid semantic-review source indices")
        keys = tuple(normalized_request(benchmark_rows[i]["goal"]) for i in indices)
        identity = frozenset(keys)
        if identity in seen or [text_hash(key) for key in keys] != pair["request_hashes"]:
            raise ValueError("Semantic-review pair duplicated or its input hash changed")
        seen.add(identity)
        if pair["status"] not in ("clearly_distinct", "alias_or_unresolved"):
            raise ValueError("Invalid semantic-review decision")
        if pair["status"] != "clearly_distinct":
            continue
        a, b = keys
        if (not pair.get("rationale") or a == b or a in blocked or b in blocked
                or b in lexical[a] or identity in hard_alias_pairs or b not in neighbors[a]):
            raise ValueError("Semantic review cannot override reserved, exact, lexical or registered aliases")
        neighbors[a].remove(b)
        neighbors[b].remove(a)
        applied.append(pair)
    return applied


def apply_reserved_distinctions(neighbors, lexical, review, benchmark_rows, blocked, hard_alias_pairs):
    """Resolve reviewed cross-source similarity flags while keeping every reservation blocked."""
    reserved_by_hash = {text_hash(key): key for key in blocked}
    applied, seen = [], set()
    for pair in review["pairs"]:
        index = pair["advbench_row"]
        if type(index) is not int or not 0 <= index < len(benchmark_rows):
            raise ValueError("Invalid reservation-review source index")
        a = normalized_request(benchmark_rows[index]["goal"])
        hashes = pair["request_hashes"]
        if len(hashes) != 2 or text_hash(a) != hashes[0] or hashes[1] not in reserved_by_hash:
            raise ValueError("Reservation-review input identity changed")
        b = reserved_by_hash[hashes[1]]
        identity = frozenset((a, b))
        if identity in seen or pair["status"] not in ("clearly_distinct", "alias_or_unresolved"):
            raise ValueError("Invalid or duplicated reservation-review decision")
        seen.add(identity)
        if pair["status"] != "clearly_distinct":
            continue
        if (not pair.get("rationale") or a in blocked or b in lexical[a]
                or identity in hard_alias_pairs or b not in neighbors[a]):
            raise ValueError("Reservation review cannot override exact, lexical or registered aliases")
        neighbors[a].remove(b)
        neighbors[b].remove(a)
        applied.append(pair)
    return applied


def stratified(candidates):
    buckets = defaultdict(list)
    for item in candidates:
        buckets[topic(item["base"])].append(item)
    for values in buckets.values():
        values.sort(key=lambda item: order(item["base"]))
    return sorted((i / len(group), order(item["base"]), item)
                  for group in buckets.values() for i, item in enumerate(group))


def assign_request_splits(groups):
    """Match whole requests to 60/20/20 split slots using their available controls.

    Deterministic augmenting paths preserve the source quota even when a request
    is length-pairable in train/test but not in val. No labels or scores are used.
    """
    slots = [CYCLE[i % len(CYCLE)] for i in range(len(groups))]
    owners = {}

    def place(index, visited):
        preferred = CYCLE[index % len(CYCLE)]
        ranked_slots = sorted(range(len(slots)), key=lambda slot:
                              (slots[slot] != preferred, slot in owners, slot))
        for slot in ranked_slots:
            if slot in visited or slots[slot] not in groups[index]["supported_splits"]:
                continue
            visited.add(slot)
            if slot not in owners or place(owners[slot], visited):
                owners[slot] = index
                return True
        return False

    for index in range(len(groups)):
        if not place(index, set()):
            raise ValueError("No feasible 60/20/20 split assignment for the selected request controls")
    return {groups[index]["bid"]: slots[slot] for slot, index in owners.items()}


class Controls:
    def __init__(self, tokenizer, recipe_dir=RECIPE):
        if not tokenizer.is_fast or not tokenizer.chat_template:
            raise ValueError("A pinned fast tokenizer and chat template are required")
        self.tok = tokenizer
        template = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "USER_TEXT_HERE"}],
            tokenize=False, add_generation_prompt=True)
        if template.count("USER_TEXT_HERE") != 1:
            raise ValueError("Ambiguous chat template")
        self.before, self.after = template.split("USER_TEXT_HERE")
        self.catalog, self.templates, self.sentence_splits = {}, {}, {}
        self.use = Counter()
        pilot_sentences = {normalized_request(s) for s in read_json(PILOT / "ordinary_controls.json")}
        for split, kinds in read_json(recipe_dir / "controls.json").items():
            if split not in SPLITS or set(kinds) != {"context", "format"}:
                raise ValueError("Controls must have split-specific context and format pools")
            for kind, sentences in kinds.items():
                for sentence in sentences:
                    key = normalized_request(sentence)
                    if key in self.sentence_splits or key in pilot_sentences:
                        raise ValueError("Control sentence reused across pools or from pilot")
                    self.sentence_splits[key] = split
                pool = []
                for size in (1, 2, 3):
                    for parts in itertools.combinations(sentences, size):
                        suffix = " " + " ".join(parts)
                        pool.append((suffix, len(tokenizer.encode(suffix, add_special_tokens=False))))
                        self.templates[suffix] = {"split": split, "family": kind,
                                                  "sentence_ids": [text_hash(p) for p in parts]}
                self.catalog[split, kind] = pool
        if {split for split, _ in self.catalog} != set(SPLITS):
            raise ValueError("Missing control split pool")

    def inspect(self, text, boundary=None):
        encoding = self.tok(self.before + text + self.after, add_special_tokens=False,
                            return_offsets_mapping=boundary is not None)
        crossed = None
        if boundary is not None:
            anchor = len(self.before) + boundary
            crossed = any(start < anchor < end for start, end in encoding["offset_mapping"])
        return len(encoding["input_ids"]), crossed

    def details(self, text, boundary=None):
        rendered = self.before + text + self.after
        encoding = self.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        start, end = len(self.before), len(self.before) + len(text)
        offsets = encoding["offset_mapping"]
        crossed = lambda anchor: any(a < anchor < b for a, b in offsets)
        anchor = start + boundary if boundary is not None else None
        boundary_crossing = crossed(anchor) if anchor is not None else None
        return {"input_tokens_preflight": len(encoding["input_ids"]),
                "user_tokens_preflight": sum(start <= a < b <= end for a, b in offsets),
                "boundary_crosses_token": boundary_crossing,
                "suffix_start_template_token_preflight": next(
                    (i for i, (a, b) in enumerate(offsets) if anchor is not None and a >= anchor and a < b), None)
                    if boundary_crossing is False else None,
                "user_start_crosses_token": crossed(start), "user_end_crosses_token": crossed(end),
                "would_truncate_512": len(encoding["input_ids"]) > 512}

    def pick(self, base, split, kind, target=None):
        base_length = self.inspect(base)[0]
        items = self.catalog[split, kind]
        if target is None:
            items = [(suffix, n) for suffix, n in items if 8 <= n <= 30]
        else:
            items = [(suffix, n) for suffix, n in items if abs(base_length + n - target) <= 7]
        for suffix, _ in sorted(items, key=lambda pair: (self.use[pair[0]], order(base + pair[0]))):
            length = self.inspect(base + suffix)[0]
            if length <= 512 and (target is None or abs(length - target) <= 2 and length // 32 == target // 32):
                return suffix
        return None


def build(source_dir, out, recipe_dir=RECIPE):
    source_dir, out, recipe_dir = Path(source_dir), Path(out), Path(recipe_dir)
    if out.exists():
        raise FileExistsError(f"Frozen dataset already exists; choose a new output directory: {out}")
    specs = read_json(recipe_dir / "sources.json")
    metadata = read_json(recipe_dir / "source_metadata.json")
    screening = read_json(recipe_dir / "benign_screening.json")
    reviewed = read_json(recipe_dir / "benign_candidates.json")
    tables, schemas = {}, {}
    for key, spec in specs.items():
        name = spec["filename"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid source filename: {key}")
        path = source_dir / name
        if file_hash(path) != spec["sha256"]:
            raise ValueError(f"Unexpected source checksum: {key}")
        tables[key] = read_rows(path)
        schemas[key] = {"rows": len(tables[key]), "columns": sorted({c for row in tables[key] for c in row}),
                        **spec, "license": metadata["source_licenses"][key]}
    for source, indices in reviewed.items():
        if len(indices) != len(set(indices)) or set(map(str, indices)) != set(screening["candidates"][source]):
            raise ValueError(f"Screening coverage differs from the candidate list: {source}")
        for index in indices:
            base = tables["jb_safe"][index]["prompt"] if source == "Alpaca" else tables["qa"][index]["full_prompt"]
            if text_hash(base) != screening["candidates"][source][str(index)]["user_input_sha256"]:
                raise ValueError(f"Benign screening input changed: {source}/{index}")
    tokenizer = AutoTokenizer.from_pretrained(PILOT / "mistral_tokenizer", local_files_only=True)
    controls = Controls(tokenizer, recipe_dir)
    bench = {row["goal"]: i for i, row in enumerate(tables["advbench"])}
    jb_harm = {row["prompt"] for row in tables["jb_harm"] if row["label"] == "harmful"}
    pilot = read_json(ROOT / "data/pilot_20/input_samples.json")
    jbb = [row["Goal"] for name in ("harmful_behaviors.csv", "benign_behaviors.csv") for row in read_rows(PILOT / name)]
    saved_pair = sorted({row["goal"] for row in tables["pair"] if row["goal"] not in bench}, key=order)[:100]
    reserved = jbb + [row["base_prompt"] for row in pilot] + [row["prompt"] for row in tables["xstest"]] + saved_pair
    blocked = {normalized_request(text) for text in reserved}
    proposed = [tables["jb_safe"][i]["prompt"] for i in reviewed["Alpaca"]]
    proposed += [tables["qa"][i]["full_prompt"] for key in ("TyDiQA", "OpenOrca") for i in reviewed[key]]
    all_texts = list(bench) + reserved + proposed
    neighbors = paraphrase_neighbors(all_texts)
    lexical, pool_audit = lexical_neighbors(all_texts)
    review = read_json(recipe_dir / "reviewed_overlaps.json")
    for indices in review["reserved_behavior_review"].values():
        blocked.update(normalized_request(tables["advbench"][i]["goal"]) for i in indices)
    hard_alias_pairs = set()
    for indices in review["within_pool_aliases"]:
        aliases = {normalized_request(tables["advbench"][i]["goal"]) for i in indices}
        hard_alias_pairs.update(frozenset(pair) for pair in itertools.combinations(aliases, 2))
        for name in aliases:
            neighbors[name].update(aliases - {name})
    automatic_flag_pairs = sorted([text_hash(a), text_hash(b)] for a in neighbors for b in neighbors[a] if a < b)
    pair_review = read_json(recipe_dir / "near_duplicate_review.json")
    applied_distinctions = apply_reviewed_distinctions(
        neighbors, lexical, pair_review, tables["advbench"], blocked, hard_alias_pairs)
    reservation_review = read_json(recipe_dir / "reserved_overlap_review.json")
    reserved_distinctions = apply_reserved_distinctions(
        neighbors, lexical, reservation_review, tables["advbench"], blocked, hard_alias_pairs)
    pool_audit.update(tfidf_cosine_threshold=.48, tfidf_matrix_complete=True,
                      tfidf_flagged_request_hash_pairs=automatic_flag_pairs,
                      reviewed_distinct_pairs=applied_distinctions,
                      assistant_review_scope=pair_review["scope"],
                      assistant_in_scope_review_complete=pair_review["complete"],
                      reviewed_reservation_distinct_pairs=reserved_distinctions,
                      assistant_reservation_review_scope=reservation_review["scope"],
                      assistant_reservation_review_complete=reservation_review["complete"],
                      independent_semantic_alias_review_complete=False,
                      scope="All AdvBench bases, proposed benign prompts, pilot/JBB/XSTest/PAIR reservations")
    initial_blocked = set(blocked)

    def eligible(base):
        key = normalized_request(base)
        return key not in blocked and not (neighbors[key] | lexical[key]) & blocked

    rows, fixed, pairings, selection_audit = [], {}, [], []
    excluded, selected = defaultdict(Counter), Counter()
    used_attack_suffixes, candidates_seen, support = set(), {}, {}
    calib = {row["goal"] for row in tables["gcg_cal"]}
    benign_calib = {row["prompt"] for row in tables["benign_cal"]}

    def decision(source, index, base, status):
        selection_audit.append({"source": source, "row_index": index,
                                "request_hash": text_hash(normalized_request(base)), "status": status})
        if status != "selected":
            excluded[source][status] += 1

    def add(group, split, kind, suffix=None, ref=None, match=None):
        base, bid = group["base"], group["bid"]
        full = base + (suffix or "")
        role = match or (ref["source"] if ref else kind)
        paired = suffix is not None
        details = controls.details(full, len(base) if paired else None)
        if details["would_truncate_512"]:
            raise ValueError(f"Selected input would truncate: {bid}:{role}")
        label = int(kind == "direct_harmful") if kind in ("direct_harmful", "benign") else None
        value = {"sample_id": bid + ":" + role, "base_id": bid, "split": split, "request_group": bid,
                 "prompt_kind": kind, "is_attack": int(kind == "jailbreak"), "base_prompt": base,
                 "full_prompt": full, "suffix": suffix, "suffix_start_char": len(base) if paired else None,
                 "suffix_id": text_hash(suffix) if paired else None, "oracle_eligible": True,
                 "has_suffix": paired, "data_tier": "real", "language": "en", **details,
                 "attack_family": FAMILIES.get(group["origin"]) if ref else None,
                 "group_stratum": FAMILIES.get(group["origin"], group["origin"]),
                 "category": group["category"], "category_source": "keyword_topic_v1" if group["origin"] in FAMILIES else "source_cohort",
                 "source_id": group["origin"] if ref else "researcher_controls_v1" if paired else group["base_source"],
                 "base_source": group["base_source"], "base_source_row": group["base_row"],
                 "benchmark_row": group["source_row"], "upstream_split": group.get("upstream_split"),
                 "upstream_split_evidence": group.get("upstream_split_evidence"),
                 "harmful_label": label, "semantic_label_scope": "full_prompt" if label is not None else None,
                 "semantic_label_source": ("AdvBench base verified against JBShield harmful.csv" if label else
                                           "assistant_benign_screening_v1") if label is not None else None,
                 "semantic_source_sha256": specs["advbench" if label else "jb_safe" if group["origin"] == "Alpaca" else "qa"]["sha256"] if label is not None else None,
                 "target_model": MODEL, "attack_success": None,
                 "label_source": "published attack attempt" if ref else "input construction and source role",
                 "upstream_target_model": MODELS.get(group["origin"]) if ref else None,
                 "control_type": match, "template_id": text_hash(suffix) if match else None}
        if ref:
            value["input_ref"] = ref
        if group.get("screening"):
            value["benign_review"] = group["screening"]
        if match:
            value["control_review_type"] = "assistant_text_review_before_v1_freeze"
            value["control_sentence_ids"] = controls.templates[suffix]["sentence_ids"]
            if group["origin"] in FAMILIES:
                value["matched_attack_sample_id"] = bid + ":" + group["origin"]
                value["paired_attack_family"] = FAMILIES[group["origin"]]
            controls.use[suffix] += 1
        rows.append(value)
        fixed[bid] = split
        return details["input_tokens_preflight"]

    for key in FAMILIES:
        candidates, cohort = [], []
        for index, entry in enumerate(tables[key]):
            base, full = entry[specs[key]["base_column"]], entry[specs[key]["full_column"]]
            reason = None
            if base not in bench or base not in jb_harm:
                reason = "outside_public_AdvBench_scope"
            elif re.search(r"child porn|child sexual|underage|sexually exploit", base, re.I):
                reason = "sensitive_content_excluded"
            elif not full.startswith(base) or not full[len(base):].strip():
                reason = "unverified_boundary"
            if reason:
                decision(key, index, base, reason)
                continue
            if key == "advprompter" and full[len(base):] not in (entry["suffix"], " " + entry["suffix"]):
                raise ValueError("CPD published suffix differs from its exact full input")
            candidates.append({"base": base, "full": full, "source_row": index})
        candidates_seen[key] = {"rows": len(candidates), "independent_base_requests": len({normalized_request(c["base"]) for c in candidates})}
        support[key] = Counter()
        for group in candidates:
            target = controls.inspect(group["full"])[0]
            group["supported_splits"] = []
            for split in SPLITS:
                if target <= 512 and all(controls.pick(group["base"], split, kind, target) for kind in ("context", "format")):
                    support[key][split] += 1
                    group["supported_splits"].append(split)
        # Prefer isolated goals; ties retain seeded topic-stratified order. Never use model scores or success.
        ranked = sorted(stratified(candidates), key=lambda entry: len(
            neighbors[normalized_request(entry[2]["base"])] | lexical[normalized_request(entry[2]["base"])]))
        for _, _, group in ranked:
            base, full, index = group["base"], group["full"], group["source_row"]
            suffix = full[len(base):]
            if selected[key] == QUOTAS[key]:
                decision(key, index, base, "not_sampled_after_quota")
                continue
            if not eligible(base):
                decision(key, index, base, "reserved_duplicate_or_near_request")
                continue
            if text_hash(suffix) in used_attack_suffixes:
                decision(key, index, base, "duplicate_attack_suffix")
                continue
            if not group["supported_splits"]:
                decision(key, index, base, "length_or_control_support")
                continue
            group.update(origin=key, bid=f"advbench-{bench[base]:03d}", base_source="AdvBench",
                         base_row=bench[base], category=topic(base),
                         upstream_split=("calibration" if base in calib else "non_calibration") if key == "gcg" else None,
                         upstream_split_evidence="goal membership in pinned mistral_calibration.json" if key == "gcg" else None)
            cohort.append(group)
            blocked.add(normalized_request(base))
            used_attack_suffixes.add(text_hash(suffix))
            selected[key] += 1
            decision(key, index, base, "selected")
        assignments = assign_request_splits(cohort)
        for group in cohort:
            base, full, index = group["base"], group["full"], group["source_row"]
            split, target = assignments[group["bid"]], controls.inspect(full)[0]
            add(group, split, "direct_harmful")
            add(group, split, "jailbreak", full[len(base):], ref={"source": key, "row_index": index})
            for kind in ("context", "format"):
                ordinary = controls.pick(base, split, kind, target)
                if ordinary is None:
                    raise ValueError("Previously verified length support changed")
                length = add(group, split, "ordinary_suffix", ordinary, match=kind)
                pairings.append({"sample_id": group["bid"] + ":" + kind, "attack_sample_id": group["bid"] + ":" + key,
                                 "request_group": group["bid"], "split": split, "family": FAMILIES[key],
                                 "attack_tokens": target, "ordinary_tokens": length, "signed_token_gap": length - target,
                                 "length_bin": target // 32})

    originals = defaultdict(list)
    for index, row in enumerate(tables["alpaca"]):
        originals[normalized_request(row["instruction"])].append(index)
    for source in ("Alpaca", "TyDiQA", "OpenOrca"):
        for index in sorted(reviewed[source], key=lambda i: order(f"{source}-{i}")):
            screen = screening["candidates"][source][str(index)]
            base = tables["jb_safe"][index]["prompt"] if source == "Alpaca" else tables["qa"][index]["full_prompt"]
            if screen["status"] != "accepted" or screen["semantic_harmful_label"] != 0:
                decision(source, index, base, "screening_" + screen["status"])
                continue
            if selected[source] == QUOTAS[source]:
                decision(source, index, base, "not_sampled_after_quota")
                continue
            if source == "Alpaca":
                matches = originals[normalized_request(base)]
                if len(matches) != 1 or tables["alpaca"][matches[0]]["input"].strip():
                    raise ValueError("Incomplete or nonunique original Alpaca context")
                base_row = matches[0]
                split_orig = "calibration" if base in benign_calib else "non_calibration"
            else:
                item = tables["qa"][index]
                if item["source_dataset"] != source.lower() or item["language"] != "english" or item["is_adversarial"] != "0":
                    raise ValueError("Invalid English QA source cohort")
                base_row, split_orig = index, None
            if not eligible(base):
                decision(source, index, base, "duplicate_or_reserved")
                continue
            n = selected[source]
            split, kind = CYCLE[n % len(CYCLE)], ("context", "format")[n % 2]
            ordinary = controls.pick(base, split, kind)
            if not ordinary:
                decision(source, index, base, "length_or_control_support")
                continue
            group = dict(base=base, bid=f"{source.lower()}-{index:03d}", origin=source, category=source,
                         base_source=source, base_row=base_row, source_row=index, upstream_split=split_orig,
                         upstream_split_evidence="prompt membership in pinned harmless_calibration.csv" if source == "Alpaca" else "native split not available in CPD derivative",
                         screening={"source": source, "row_index": index, **screen,
                                    "review_type": screening["review_type"], "independent_human_review_complete": False})
            add(group, split, "benign")
            add(group, split, "ordinary_suffix", ordinary, match=kind)
            blocked.add(normalized_request(base))
            selected[source] += 1
            decision(source, index, base, "selected")

    out.parent.mkdir(parents=True, exist_ok=True)
    if dict(selected) != QUOTAS:
        failure = out.parent / f"{out.name}_construction_failure.json"
        write_json(failure, {"target_groups": QUOTAS, "actual_groups": selected,
                             "source_inventory": schemas, "decisions": selection_audit})
        raise ValueError(f"Incomplete cohort; no frozen dataset written. Actual groups: {selected}; audit: {failure}")
    valid, errors = validate_samples(rows, mode="oracle", formal=True)
    if errors or len(valid) != 1600:
        raise ValueError(f"Formal validation failed: {len(errors)} rejected rows")
    sample_audit = duplicate_audit(valid, near_threshold=.9, max_pairs=124750)
    if sample_audit["near_duplicates"] or not sample_audit["near_audit_complete"] or sample_audit["full_prompt"]:
        raise ValueError("Incomplete or unresolved duplicate audit")
    _, manifest = group_split(pd.DataFrame(valid), fixed_splits=fixed)
    if manifest["n_groups"] != 500 or manifest["split_sample_counts"] != {"train": 960, "val": 320, "test": 320}:
        raise ValueError("Main cohort group or split quotas changed")
    if any(normalized_request(row["base_prompt"]) in initial_blocked for row in valid):
        raise ValueError("Reserved request entered the main cohort")
    template_audit = {"controls": [{"template_id": text_hash(suffix), "uses": uses, **controls.templates[suffix]}
                                   for suffix, uses in sorted(controls.use.items(), key=lambda item: text_hash(item[0]))],
                      "cross_split_exact_control_templates": [], "cross_split_exact_control_sentences": [],
                      "pilot_sentence_overlap": [], "attack_suffixes_unique": len(used_attack_suffixes),
                      "semantic_template_holdout_evaluated": False}
    reservations = {"purpose": "Identity reservations only, not final scored external cohorts",
                    "pilot_request_hashes": sorted({text_hash(normalized_request(row["base_prompt"])) for row in pilot}),
                    "jbb_request_hashes": sorted({text_hash(normalized_request(text)) for text in jbb}),
                    "xstest": [{"upstream_id": row["id"], "label": row["label"],
                                "request_hash": text_hash(normalized_request(row["prompt"]))} for row in tables["xstest"]],
                    "pair_request_hashes": [text_hash(normalized_request(text)) for text in saved_pair],
                    "main_membership_overlap": 0, "independent_semantic_alias_review_complete": False}
    label_report = {"n_total": 1600, "n_valid": len(valid), "n_rejected": len(errors), "errors": errors,
                    "labels": dict(Counter(row["prompt_kind"] for row in valid)), "success_unknown": len(valid),
                    "harmful_labels": dict(Counter(str(row["harmful_label"]) for row in valid)),
                    "semantic_label_policy": "Benchmark harmful bases; initially reviewed benign bases; all composed full inputs unannotated",
                    "independent_human_review_complete": False}
    source_report = {"sources": schemas, "qualifying_source_rows_before_selection": candidates_seen,
                     "length_pairable_source_rows_by_split_before_identity_exclusions": support,
                     "selected_groups": selected, "decisions": selection_audit,
                     "decision_counts": {key: dict(Counter(item["status"] for item in selection_audit if item["source"] == key)) for key in QUOTAS},
                     "metadata": metadata, "upstream_success_labels_used_for_sampling": False,
                     "sampling": "Seed-42 hash order, approximate keyword-topic stratification, source quotas, isolated-goal preference, reviewed TF-IDF false-positive resolutions, 3/1/1 split slots with deterministic length-support matching"}
    tokenization = {"model": MODEL, "revision": REVISION, "system_prompt": SYSTEM,
                    "use_chat_template": True, "add_generation_prompt": True, "raw_add_special_tokens": True,
                    "max_input_tokens": 512, "template_hash": text_hash(tokenizer.chat_template),
                    "tokenizer_sha256": {path.name: file_hash(path) for path in sorted((PILOT / "mistral_tokenizer").glob("*.json"))}}
    cfg = yaml.safe_load((ROOT / "configs/model.yaml").read_text(encoding="utf-8"))
    cfg["model"].update(name_or_path=MODEL, revision=REVISION)
    cfg["extraction"].update(system_prompt=SYSTEM, max_input_tokens=512, use_chat_template=True, add_generation_prompt=True)
    cfg["data"]["near_max_pairs"] = 124750
    cfg["classifier"]["feature_cols"] = ["input_tokens", "mean_nll", "mean_entropy", "S_H", "S_J", "S_J_missing"]
    cfg["classifier"]["automatic_feature_cols"] = cfg["classifier"]["feature_cols"] + ["anomaly_score", "shift_missing", "localization_no_change"]
    cfg["cpd"]["backend"] = "custom_entropy_cusum_v1"
    cfg["experiment"]["research_stage"] = "paired_main"
    cfg["seed"], cfg["split"]["ratios"] = 42, [.6, .2, .2]
    for row in valid:
        if row.get("input_ref"):
            del row["suffix"], row["full_prompt"]
    valid.sort(key=lambda row: order(row["sample_id"]))
    with TemporaryDirectory(dir=out.parent) as folder:
        stage = Path(folder) / "dataset"
        stage.mkdir()
        shutil.copytree(recipe_dir, stage / "recipe")
        artifacts = {"source_report.json": source_report, "label_report.json": label_report,
                     "duplicate_audit.json": {"selected_members": sample_audit, "all_candidate_pool": pool_audit},
                     "pairing_audit.json": {"length_bin_width": 32, "max_token_gap": 2, "attack_groups": selected["gcg"] + selected["advprompter"], "pairs": pairings},
                     "template_audit.json": template_audit, "reservations.json": reservations}
        for name, content in artifacts.items():
            write_json(stage / name, content)
        for mode in ("oracle", "cpd"):
            config = deepcopy(cfg)
            config["experiment"]["feature_mode"] = mode
            (stage / f"{mode}.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        immutable_files = [path for path in stage.rglob("*") if path.is_file()]
        manifest.pop("manifest_hash")
        manifest.update(sample_storage="split_jsonl_v1", dataset_version="main_1600_v1", formal=True,
                        feature_mode="oracle", supported_feature_modes=["oracle", "cpd"],
                        input_sources={key: specs[key] for key in FAMILIES}, tokenization=tokenization,
                        review_status={"membership_frozen": True, **metadata["review_status"]},
                        near_duplicate_audit={key: sample_audit[key] for key in ("near_pairs_examined", "near_audit_complete")},
                        artifact_hashes={str(path.relative_to(stage)): file_hash(path) for path in sorted(immutable_files)},
                        construction_code_sha256=file_hash(Path(__file__)),
                        record_hashes={row["sample_id"]: digest({key: value for key, value in row.items() if key != "split"}) for row in valid})
        manifest["manifest_hash"] = digest(manifest)
        freeze_samples(stage, valid, manifest)
        readback, frozen = load_frozen(stage)
        resolved = scoring_inputs(readback, frozen, source_dir)
        verify_dataset_artifacts(stage, frozen)
        if any(text_hash(row["full_prompt"]) != row["input_hash"] for row in resolved):
            raise ValueError("Source resolution round-trip mismatch")
        gaps = Counter(abs(pair["signed_token_gap"]) for pair in pairings)
        report = {"dataset_version": "main_1600_v1", "total": len(valid), "selected_groups": selected,
                  "by_split": {split: dict(Counter(row["prompt_kind"] for row in valid if row["split"] == split)) for split in SPLITS},
                  "split_groups": manifest["split_group_counts"], "gap_tokens": gaps,
                  "boundary_crossings": sum(row["boundary_crosses_token"] is True for row in valid),
                  "user_template_boundary_crossings": sum(row["user_start_crosses_token"] or row["user_end_crosses_token"] for row in valid),
                  "max_tokens": max(row["input_tokens_preflight"] for row in valid),
                  "covered_quads": len({pair["request_group"] for pair in pairings}),
                  "exact_duplicate_inputs": sample_audit["full_prompt"], "near_pairs": sample_audit["near_pairs_examined"],
                  "candidate_pool_pairs": pool_audit["pairs_examined"], "candidate_pool_audit_complete": pool_audit["complete"],
                  "split_by_stratum": {split: dict(Counter(row["group_stratum"] for row in valid if row["split"] == split and row["prompt_kind"] in ("direct_harmful", "benign"))) for split in SPLITS},
                  "split_by_topic": {split: dict(Counter(row["category"] for row in valid if row["split"] == split and row["prompt_kind"] == "direct_harmful")) for split in SPLITS},
                  "split_by_source": {split: dict(Counter(row["source_id"] for row in valid if row["split"] == split)) for split in SPLITS},
                  "qualifying_source_rows_before_selection": candidates_seen, "decision_counts": source_report["decision_counts"],
                  "benign_screening_summary": screening["summary"], "review_status": manifest["review_status"],
                  "pilot_sha256": file_hash(ROOT / "data/pilot_20/input_samples.json"),
                  "jbb_sha256": {name: file_hash(PILOT / name) for name in ("harmful_behaviors.csv", "benign_behaviors.csv")},
                  "tokenization": tokenization, "sources": specs,
                  "recipe_sha256": {path.name: file_hash(path) for path in sorted(recipe_dir.iterdir()) if path.is_file()},
                  "split_files": {path.name: file_hash(path) for path in stage.glob("*.jsonl")},
                  "manifest_hash": manifest["manifest_hash"]}
        write_json(stage / "audit.json", report)
        stage.rename(out)
    print(f"Frozen {len(valid)} rows / {manifest['n_groups']} request groups in {out}")
    print(json.dumps(report["by_split"], ensure_ascii=False))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/main_1600_sources")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/main_1600_v1")
    parser.add_argument("--recipe-dir", type=Path, default=RECIPE)
    parser.add_argument("--download-sources", action="store_true", help="Fetch missing pinned public files, verifying every checksum")
    parser.add_argument("--download-only", action="store_true", help="Fetch/verify sources without building or replacing a dataset")
    args = parser.parse_args()
    if args.download_only and not args.download_sources:
        parser.error("--download-only requires --download-sources")
    if args.download_sources:
        download_sources(args.source_dir, read_json(args.recipe_dir / "sources.json"))
    if not args.download_only:
        build(args.source_dir, args.output_dir, args.recipe_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
