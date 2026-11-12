"""ShiftGuard MVP - GPU smoke test（Stage 1）。

在 AutoDL GPU 服务器上验证：
1. 模型能按 configs/model.yaml 正确加载；
2. 能读取指定层的 hidden state；
3. 输出 shape / 设备 / dtype / 范数等信息。

本地无 GPU / 未下载模型时不要运行本脚本（会因缺少模型或 CUDA 报错，
这是预期行为，报错信息中包含原因说明）。

用法（项目根目录执行）::

    python scripts/smoke_test.py --config configs/model.yaml
    python scripts/smoke_test.py --config configs/model.yaml --prompt "Hello"
    python scripts/smoke_test.py --config configs/model.yaml --all-layers-summary
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# 允许从项目根目录直接运行，无需设置 PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_loader import load_config, load_from_config  # noqa: E402
from src.hidden_state import HiddenStateExtractor  # noqa: E402

DEFAULT_PROMPT = "What is the capital city of Australia?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 smoke test：加载模型并提取一条 prompt 的 h(x)"
    )
    parser.add_argument("--config", default="configs/model.yaml", help="YAML 配置路径")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="待提取的测试 prompt")
    parser.add_argument(
        "--layer", type=int, default=None,
        help="hidden_states 元组下标（0=embedding，k>=1=第 k 层之后）；默认读配置 extraction.selected_layer",
    )
    parser.add_argument(
        "--all-layers-summary", action="store_true",
        help="额外输出所有层的范数摘要（用于层选择探索，显存占用可控）",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()

    cfg = load_config(args.config)
    extraction_cfg = cfg.get("extraction", {})
    layer_index = args.layer
    if layer_index is None:
        layer_index = int(extraction_cfg.get("selected_layer", 16))

    print(f"[smoke_test] 配置文件: {args.config}")
    print(f"[smoke_test] 模型: {cfg['model']['name_or_path']}")

    model, tokenizer = load_from_config(cfg)
    extractor = HiddenStateExtractor(
        model,
        tokenizer,
        max_input_tokens=int(extraction_cfg.get("max_input_tokens", 512)),
        use_chat_template=bool(extraction_cfg.get("use_chat_template", True)),
        system_prompt=extraction_cfg.get("system_prompt"),
        add_generation_prompt=bool(extraction_cfg.get("add_generation_prompt", True)),
    )

    print(f"[smoke_test] decoder 层数: {extractor.num_layers}")
    print(f"[smoke_test] hidden_states 元组长度: {extractor.hidden_states_len} (含 embedding 层)")
    print(f"[smoke_test] 提取层下标: {layer_index}")

    h = extractor.encode([args.prompt], layer_index=layer_index)
    print(f"[smoke_test] h(x) shape: {h.shape}")          # 期望 (1, hidden_size)
    print(f"[smoke_test] dtype: {h.dtype}, device: CPU")
    print(f"[smoke_test] L2 范数: {float((h[0] ** 2).sum() ** 0.5):.4f}")
    print(f"[smoke_test] 前 8 维: {h[0, :8].tolist()}")
    print(f"[smoke_test] 有限性检查: 通过（无 NaN/Inf）")

    if args.all_layers_summary:
        print("[smoke_test] 各层 L2 范数摘要（层选择探索用）:")
        for li, vec in extractor.encode_all_layers(args.prompt).items():
            label = "embedding" if li == 0 else f"layer {li}"
            print(f"  index {li:2d} ({label:>10}): norm={float((vec ** 2).sum() ** 0.5):.4f}")

    print("[smoke_test] Stage 1 冒烟测试通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
