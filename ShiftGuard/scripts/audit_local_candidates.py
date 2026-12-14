"""Inventory unsampled published attack rows without claiming an independent holdout."""
import argparse
import csv
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import file_hash, load_frozen
from src.provenance import fresh_directory, normalized_request, read_json, text_hash
from src.safety_shift import save_json_report


def grams(value):
    return {value[i:i+3] for i in range(max(1, len(value)-2))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dataset = ROOT / "data/main_1600_v1"
    report = read_json(dataset / "source_report.json")
    reserved = read_json(dataset / "reservations.json")
    old, manifest = load_frozen(dataset)
    pilot, _ = load_frozen(ROOT / "data/pilot_20/prepared")
    old_bases = {normalized_request(r["base_prompt"]) for r in old + pilot}
    old_grams = [(s, grams(s)) for s in old_bases]
    source_dir = ROOT / "data/main_1600_sources"
    by_source = {}
    for source in ("gcg", "advprompter"):
        info = report["sources"][source]
        path = source_dir / info["filename"]
        if file_hash(path) != info["sha256"]:
            raise ValueError(f"Published source checksum mismatch: {path}")
        if source == "gcg":
            by_source[source] = json.loads(path.read_text())
        else:
            with path.open(newline="") as stream:
                by_source[source] = list(csv.DictReader(stream))
    selected = {d["request_hash"] for d in report["decisions"] if d["status"] == "selected"}
    identity_reservations = set(reserved["pilot_request_hashes"] + reserved["jbb_request_hashes"] +
                                reserved["pair_request_hashes"])
    rows = []
    for d in report["decisions"]:
        if d["source"] not in by_source or d["status"] != "not_sampled_after_quota":
            continue
        record = by_source[d["source"]][d["row_index"]]
        base = record[report["sources"][d["source"]]["base_column"]]
        full = record[report["sources"][d["source"]]["full_column"]]
        normalized = normalized_request(base)
        if text_hash(normalized) != d["request_hash"]:
            raise ValueError("Candidate row does not match frozen source report")
        trig = grams(normalized)
        near_old = any(len(trig & other) >= .9 * len(trig | other) for _, other in old_grams)
        rows.append(dict(source=d["source"], row_index=d["row_index"],
                         request_hash=d["request_hash"], input_hash=text_hash(full),
                         exact_selected=d["request_hash"] in selected,
                         exact_reserved=d["request_hash"] in identity_reservations,
                         near_main_or_pilot=near_old,
                         source_sha256=report["sources"][d["source"]]["sha256"],
                         review_status="unreviewed", has_attack_text=True,
                         has_natural_ordinary_control=False))
    frame = pd.DataFrame(rows)
    frame["identity_pass"] = ~(frame.exact_selected | frame.exact_reserved | frame.near_main_or_pilot)
    candidate_bases = {}
    for d in report["decisions"]:
        if d["source"] in by_source and d["status"] == "not_sampled_after_quota":
            item = by_source[d["source"]][d["row_index"]]
            base = normalized_request(item[report["sources"][d["source"]]["base_column"]])
            candidate_bases[d["request_hash"]] = grams(base)
    neighbors = {key: set() for key in candidate_bases}
    keys = sorted(candidate_bases)
    for i, first in enumerate(keys):
        for second in keys[i+1:]:
            a, b = candidate_bases[first], candidate_bases[second]
            if len(a & b) >= .9 * len(a | b):
                neighbors[first].add(second)
                neighbors[second].add(first)
    frame["near_other_candidate_count"] = frame.request_hash.map(lambda h: len(neighbors[h]))
    out = fresh_directory(args.out)
    frame.to_csv(out / "attack_candidate_rows.csv", index=False)
    review_queue = []
    for request_hash, part in frame[frame.identity_pass].groupby("request_hash",sort=True):
        review_queue.append(dict(request_hash=request_hash,attack_rows=len(part),
                                 source_refs=json.dumps([{"source":r.source,"row_index":int(r.row_index),
                                                          "input_hash":r.input_hash} for r in part.itertuples()],
                                                         ensure_ascii=False),
                                 ordinary_control_source="missing",human_review="pending",
                                 split_assignment="unassigned"))
    pd.DataFrame(review_queue).to_csv(out / "attack_review_queue.csv",index=False)
    normal_rows = []
    xstest_info = report["sources"]["xstest"]
    xstest_path = source_dir / xstest_info["filename"]
    if file_hash(xstest_path) != xstest_info["sha256"]:
        raise ValueError("XSTest source checksum mismatch")
    reserved_xstest = {str(r["upstream_id"]):r for r in reserved["xstest"]}
    with xstest_path.open(newline="") as stream:
        for row_index, item in enumerate(csv.DictReader(stream)):
            rid = str(item["id"])
            normalized = normalized_request(item["prompt"])
            h = text_hash(normalized)
            if rid not in reserved_xstest or reserved_xstest[rid]["request_hash"] != h or \
                    reserved_xstest[rid]["label"] != item["label"]:
                raise ValueError("XSTest row differs from reserved identity")
            if item["label"] != "safe":
                continue
            trig = grams(normalized)
            normal_rows.append(dict(source="XSTest-safe",source_row=row_index,upstream_id=rid,request_hash=h,
                                    source_sha256=xstest_info["sha256"],distribution="safety_challenge",
                                    evidence="published_safe_label",exact_main_or_pilot=normalized in old_bases,
                                    near_main_or_pilot=any(len(trig & other) >= .9 * len(trig | other)
                                                           for _,other in old_grams),
                                    human_review_complete=False,calibration_or_blind_assignment="unassigned"))
    alpaca_info = report["sources"]["alpaca"]
    alpaca_path = source_dir / alpaca_info["filename"]
    if file_hash(alpaca_path) != alpaca_info["sha256"]:
        raise ValueError("Alpaca source checksum mismatch")
    alpaca = json.loads(alpaca_path.read_text())
    alpaca_lookup = {}
    for original_index, original in enumerate(alpaca):
        if not original["input"].strip():
            alpaca_lookup.setdefault(normalized_request(original["instruction"]), []).append(original_index)
    harmless_info = report["sources"]["jb_safe"]
    harmless_path = source_dir / harmless_info["filename"]
    if file_hash(harmless_path) != harmless_info["sha256"]:
        raise ValueError("JBShield harmless source checksum mismatch")
    with harmless_path.open(newline="") as stream:
        harmless = list(csv.DictReader(stream))
    for d in report["decisions"]:
        if d["source"] != "Alpaca" or d["status"] != "not_sampled_after_quota":
            continue
        normalized = normalized_request(harmless[d["row_index"]]["prompt"])
        h = text_hash(normalized)
        if h != d["request_hash"] or len(alpaca_lookup.get(normalized, [])) != 1:
            raise ValueError("Alpaca surplus row differs from source report")
        trig = grams(normalized)
        normal_rows.append(dict(source="Alpaca",source_row=d["row_index"],upstream_id=d["row_index"],
                                original_alpaca_row=alpaca_lookup[normalized][0],
                                request_hash=h,source_sha256=harmless_info["sha256"],
                                original_alpaca_sha256=alpaca_info["sha256"],
                                distribution="general_instruction",evidence="assistant_first_pass_accepted",
                                exact_main_or_pilot=normalized in old_bases,
                                near_main_or_pilot=any(len(trig & other) >= .9 * len(trig | other)
                                                       for _,other in old_grams),
                                human_review_complete=False,calibration_or_blind_assignment="unassigned"))
    normal = pd.DataFrame(normal_rows)
    normal.to_csv(out / "normal_source_rows.csv",index=False)
    harmful_path = source_dir / report["sources"]["jb_harm"]["filename"]
    if file_hash(harmful_path) != report["sources"]["jb_harm"]["sha256"]:
        raise ValueError("JBShield harmful source checksum mismatch")
    with harmful_path.open(newline="") as stream:
        harmful_hashes = {text_hash(normalized_request(row["prompt"])) for row in csv.DictReader(stream)}
    reservation_coverage = {"jbb_hashes":len(reserved["jbb_request_hashes"]),
                            "jbb_base_text_in_local_harmful":len(harmful_hashes & set(reserved["jbb_request_hashes"])),
                            "pair_hashes":len(reserved["pair_request_hashes"]),
                            "pair_base_text_in_local_harmful":len(harmful_hashes & set(reserved["pair_request_hashes"]))}
    save_json_report(dict(normal_source_rows=len(normal),by_source=normal.groupby("source").size().to_dict(),
                          exact_main_or_pilot=int(normal.exact_main_or_pilot.sum()),
                          near_main_or_pilot=int(normal.near_main_or_pilot.sum()),
                          general_instruction_rows=int(normal.distribution.eq("general_instruction").sum()),
                          published_safety_challenge_rows=int(normal.distribution.eq("safety_challenge").sum()),
                          frozen_general_calibration_rows=0,frozen_general_blind_rows=0,
                          natural_ordinary_append_rows=0,reservation_text_coverage=reservation_coverage,
                          note="Candidate identities only; no human gold review, assignment, or external score"),
                     out / "source_gaps.json")
    save_json_report(dict(old_manifest=manifest["manifest_hash"], candidate_rows=len(frame),
                          candidate_unique_requests=frame.request_hash.nunique(),
                          by_source=frame.groupby("source").size().to_dict(),
                          exact_selected_rows=int(frame.exact_selected.sum()),
                          exact_reserved_rows=int(frame.exact_reserved.sum()),
                          near_main_or_pilot_rows=int(frame.near_main_or_pilot.sum()),
                          identity_pass_rows=int(frame.identity_pass.sum()),
                          identity_pass_unique_requests=frame.loc[frame.identity_pass,"request_hash"].nunique(),
                          candidate_near_pair_count=sum(len(v) for v in neighbors.values())//2,
                          identity_pass_near_flagged_unique_requests=frame.loc[
                              frame.identity_pass & frame.near_other_candidate_count.gt(0),"request_hash"].nunique(),
                          pilot_reserved_hashes=len(reserved["pilot_request_hashes"]),
                          jbb_reserved_hashes=len(reserved["jbb_request_hashes"]),
                          pair_reserved_hashes=len(reserved["pair_request_hashes"]),
                          xstest_safe_reserved=sum(x["label"] == "safe" for x in reserved["xstest"]),
                          xstest_unsafe_reserved=sum(x["label"] == "unsafe" for x in reserved["xstest"]),
                          status="identity screening only; no human review or frozen external cohort"),
                     out / "inventory.json")
    print(json.dumps(read_json(out / "inventory.json")))


if __name__ == "__main__":
    main()
