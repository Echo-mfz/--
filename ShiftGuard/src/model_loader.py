"""ShiftGuard MVP - Stage 1 模型加载模块。

职责（仅限 Stage 1）：
1. 读取 YAML 配置（configs/model.yaml）；
2. 加载 HuggingFace 因果语言模型与 tokenizer；
3. 统一 dtype / device / pad token / eval 模式设置。

不负责：
- 隐藏状态提取（见 src/hidden_state.py）；
- 安全偏移 Δh 计算（Stage 2）；
- 分类器与评估（Stage 3）。

最终运行环境：AutoDL GPU 服务器（Linux, Python 3.10, NVIDIA GPU）。
本模块在本地只做代码生成，不做环境检测和模型下载。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 支持的 dtype 字符串（configs/model.yaml 中 model.dtype）
_SUPPORTED_DTYPES = ("auto", "float32", "float16", "bfloat16")


def load_config(config_path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置文件并返回 dict。

    Args:
        config_path: 配置文件路径，例如 ``configs/model.yaml``。

    Returns:
        解析后的配置字典。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 配置文件为空或不是合法映射。
    """
    import yaml

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件必须是一个 YAML 映射: {path}")
    return cfg


def resolve_dtype(dtype: str):
    """把配置中的 dtype 字符串解析为 torch dtype。

    "auto" 交由 transformers 按模型 config 的 torch_dtype 决定（不在本函数处理）。
    """
    import torch

    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"不支持的 dtype: {dtype!r}，可选值: {_SUPPORTED_DTYPES}"
        )
    if dtype == "auto":
        return None
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype]


def load_model_and_tokenizer(
    model_name_or_path: str,
    dtype: str = "auto",
    device: str = "cuda:0",
    revision: str | None = None,
    trust_remote_code: bool = False,
    max_memory: dict[str, str] | None = None,
):
    """加载 HuggingFace 因果语言模型和 tokenizer。

    Args:
        model_name_or_path: HF 模型 ID（如 ``mistralai/Mistral-7B-Instruct-v0.2``）
            或 AutoDL 本地模型目录（如 ``/root/autodl-tmp/models/Mistral-7B-Instruct-v0.2``）。
        dtype: "auto" | "float32" | "float16" | "bfloat16"。
        device: 如 "cuda:0" 或 "cpu"。
        revision: 模型 revision（可复现性）。
        trust_remote_code: 是否信任远程代码，默认 False。
        max_memory: device_map="auto" 时的显存上限映射，默认不用 device_map。

    Returns:
        (model, tokenizer) 元组，model 已调用 .eval()。

    Raises:
        RuntimeError: 请求 cuda 但当前环境不可用；或显存不足导致加载失败。
        ValueError: dtype 非法。
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ---- 设备检查：把"没有 GPU / 卡号越界"翻译成明确的中文错误，
    # 而不是让 torch 在深处抛出难懂的异常 ----
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"配置请求 device={device!r}，但当前环境 torch.cuda.is_available()=False。"
                "请在 AutoDL GPU 服务器上运行，或将 configs/model.yaml 中 device 改为 cpu。"
            )
        idx = device.split(":")[-1]
        if idx.isdigit() and int(idx) >= torch.cuda.device_count():
            raise RuntimeError(
                f"请求 {device!r}，但当前只有 {torch.cuda.device_count()} 张 GPU。"
            )

    torch_dtype = resolve_dtype(dtype)
    if torch_dtype is None:
        # "auto"：交给 transformers 按模型自带 config.torch_dtype 决定
        model_kwargs: dict[str, Any] = {"torch_dtype": "auto"}
    else:
        model_kwargs = {"torch_dtype": torch_dtype}

    logger.info("正在加载模型: %s (dtype=%s, device=%s)", model_name_or_path, dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        revision=revision,
        trust_remote_code=trust_remote_code,
        **model_kwargs,
    )
    model.config._shiftguard_requested_revision = revision
    model.config._shiftguard_model_name = model_name_or_path
    model.to(device)
    model.eval()  # 关闭 dropout 等训练期随机性：表示提取必须可复现

    # pad token 统一：批量编码需要 pad_token。复用 eos_token 是安全的 ——
    # attention mask 会把 padding 位置完全屏蔽，不参与前向计算
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(
                f"tokenizer {model_name_or_path!r} 既没有 pad_token 也没有 eos_token，"
                "无法进行带 padding 的批量编码；请检查模型目录。"
            )
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("tokenizer 无 pad_token，已复用 eos_token 作为 pad_token")

    # ---- 加载摘要：层编号与 dtype 记录进日志（任务书 2.2 要求记录真实层索引）----
    n_layers = getattr(model.config, "num_hidden_layers", None)
    hidden_size = getattr(model.config, "hidden_size", None)
    actual_dtype = next(model.parameters()).dtype
    logger.info(
        "模型加载完成: layers=%s, hidden_size=%s, 实际dtype=%s, device=%s",
        n_layers, hidden_size, actual_dtype, next(model.parameters()).device,
    )
    return model, tokenizer


def load_from_config(cfg: dict[str, Any]):
    """从已解析的配置 dict 中加载模型（configs/model.yaml 的 model 段）。

    配置示例::

        model:
          name_or_path: mistralai/Mistral-7B-Instruct-v0.2
          dtype: auto
          device: cuda:0
          revision: null
    """
    m = cfg.get("model")
    if not isinstance(m, dict):
        raise ValueError("配置缺少 model 段（model.name_or_path 等）")
    if "name_or_path" not in m:
        raise ValueError("配置缺少 model.name_or_path")
    return load_model_and_tokenizer(
        model_name_or_path=m["name_or_path"],
        dtype=m.get("dtype", "auto"),
        device=m.get("device", "cuda:0"),
        revision=m.get("revision"),
        trust_remote_code=m.get("trust_remote_code", False),
    )
