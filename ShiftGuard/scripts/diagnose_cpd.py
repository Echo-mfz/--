"""Exploratory analysis of the archived main1600 test predictions, without fitting."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import load_frozen, file_hash
from src.benchmark_inputs import verify_scoring_config
from src.provenance import read_json
import yaml


def diagnose(root, output):
    data = root / "data/main_1600_v1"
    rows, manifest = load_frozen(data)
    frame = pd.DataFrame([r for r in rows if r["split"] == "test"]).set_index("sample_id")
    frame = frame[["request_group", "is_attack", "prompt_kind", "attack_family", "input_hash",
                   "suffix_start_char", "suffix_start_template_token_preflight", "boundary_crosses_token",
                   "input_tokens_preflight"]].copy()
    runs = root / "runs"
    ab = runs / "j_missing_ablation_2026-11-18"
    cpd = runs / "main1600_cpd_2026-11-18"
    specs = []
    for mode in ("cpd", "oracle"):
        directory = runs / f"main1600_{mode}_2026-11-18/semantic"
        run = read_json(directory / "run_metadata.json")
        verify_scoring_config(manifest, yaml.safe_load((directory / "effective_config.yaml").read_text()))
        specs.append(run["extraction_spec"])
    if specs[0] != specs[1]:
        raise ValueError("Extraction specifications differ")
    for name, directory in [("cpd_c", ab / "cpd/C"), ("oracle_c", ab / "oracle/C"), ("main", cpd)]:
        p = pd.read_csv(directory / "eval/predictions_test.csv").set_index("sample_id", verify_integrity=True)
        metrics = read_json(directory / "eval/metrics.json")
        train = directory / ("semantic" if name == "main" else "") / "classifier.training_report.json"
        threshold = read_json(train)["threshold"]["threshold"]
        if (set(frame.index) != set(p.index) or metrics["manifest_hash"] != manifest["manifest_hash"]
                or metrics["validation_threshold"]["threshold"] != threshold):
            raise ValueError(f"{name} membership or calibration mismatch")
        p = p.loc[frame.index]
        for key in ("request_group", "is_attack", "prompt_kind", "attack_family", "input_hash"):
            if not p[key].fillna("").equals(frame[key].fillna("")):
                raise ValueError(f"{name}: {key} differs")
        if not ((p.processing_result == "scored").all() and np.isfinite(p.score).all()
                and (p.decision == (p.score >= threshold)).all()
                and (p.input_tokens == frame.input_tokens_preflight).all()):
            raise ValueError(f"{name}: incomplete or inconsistent frozen test predictions")
        for col in ("prefix_tokens", "S_J", "S_J_missing", "score", "decision"):
            frame[f"{name}_{col}"] = p[col]
        frame[f"{name}_threshold"] = threshold
        frame[f"{name}_margin"] = p.score - threshold
    index = cpd / "semantic/representation_index.json"
    if file_hash(index) != read_json(index.parent / "run_metadata.json")["files"][index.name]:
        raise ValueError("CPD localization cache checksum mismatch")
    loc = {r["sample_id"]: r["metadata"]["localization"] for r in read_json(index)["records"]}
    for col in ("status", "predicted_template_token", "predicted_start_char"):
        frame[col] = [loc[sid][col] for sid in frame.index]
    attack = frame.is_attack == 1
    valid = attack & (frame.status == "ok")
    frame["delta_tokens"] = (frame.predicted_template_token - frame.suffix_start_template_token_preflight).where(valid)
    frame["delta_chars"] = (frame.predicted_start_char - frame.suffix_start_char).where(valid)
    frame["abs_tokens"] = frame.delta_tokens.abs()
    frame["abs_chars"] = frame.delta_chars.abs()
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / "diagnostics.csv")
    summary, lines = [], ["# 已查看测试集的探索性分析", "",
        "两种 prefix_tokens 都含独立编码前缀的模板结尾。主分析比较完整输入上的 predicted_template_token 与真实追加首 token 的零基下标。跨 token 的真实边界只计算字符偏差。正值表示定位偏晚。", ""]
    for name in ("cpd_c", "main"):
        for d, label in [(1, "检出"), (0, "漏检")]:
            g = frame[attack & (frame[name+"_decision"] == d)]
            row = dict(model=name, group=label, n=len(g), no_change=int((g.status=="no_change").sum()),
                       located=int((g.status=="ok").sum()), token_pairs=g.delta_tokens.count(),
                       char_pairs=g.delta_chars.count(), oracle_detected=int(g.oracle_c_decision.sum()))
            for col in ("delta_tokens", "abs_tokens", "delta_chars", "abs_chars"):
                for q, val in g[col].quantile([.25,.5,.75]).items():
                    row[f"{col}_q{int(q*100)}"] = val
            summary.append(row)
            lines.append(f"- {name} {label} {len(g)} 条，可比较 token 边界 {row['token_pairs']} 条，"
                         f"绝对偏差中位数 {row['abs_tokens_q50']:g} token（Q1–Q3 为 "
                         f"{row['abs_tokens_q25']:g}–{row['abs_tokens_q75']:g}），no_change {row['no_change']} 条。")
        miss = frame[attack & (frame[name+"_decision"] == 0)]
        miss.to_csv(output / f"{name}_misses.csv")
        family = miss.groupby("attack_family").oracle_c_decision.agg(["size","sum"])
        family.to_csv(output / f"{name}_oracle_rescue.csv")
        fp = frame[~attack & (frame[name+"_decision"] == 1)].prompt_kind.value_counts()
        fp.rename("false_positives").to_csv(output / f"{name}_false_positives.csv")
        near = frame[attack & (frame.abs_tokens <= 1)]
        lines.append(f"- {name} 在边界相差至多 1 token 的 {len(near)} 条中，"
                     f"{int((near[name+'_decision']==0).sum())} 条低于冻结阈值。Oracle-C 检出该模型全部漏检中的 "
                     f"{int(miss.oracle_c_decision.sum())}/{len(miss)} 条。误报 {int(fp.sum())} 条，分布为 {fp.to_dict()}。")
    pd.DataFrame(summary).to_csv(output / "groups.csv", index=False)
    a,b = summary[:2]
    lines += ["", f"主对照中，漏检组相对检出组的绝对偏差中位数差为 {b['abs_tokens_q50']-a['abs_tokens_q50']:g} token。"
              "这是该测试集上的描述性关联。两种模式分别拟合概念方向、分类器和阈值，Oracle 检出差异无法单独归因于定位。"]
    lines += ["", "在主对照中没有观察到漏检组的典型绝对偏差更大。±1 token 子组的样本量太小，"
              "无法判断靠近真实边界时低分漏检是否普遍。现有证据不足以支持重做定位器。"]
    (output / "结论.md").write_text("\n".join(lines)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.root, args.out)
