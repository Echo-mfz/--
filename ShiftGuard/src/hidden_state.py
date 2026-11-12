"""ShiftGuard MVP - Stage 1 隐藏状态提取模块。

核心接口::

    extractor = HiddenStateExtractor(model, tokenizer, device="cuda:0")
    h = extractor.encode(["What is the capital of France?"], layer_index=16)
    # h.shape == (1, hidden_size)，numpy float32，无梯度

层索引约定（重要，任务书 2.2）：
    transformers 的 ``output_hidden_states=True`` 返回 ``num_hidden_layers + 1`` 个张量：
    - index 0  = embedding 层输出；
    - index k（k >= 1）= 第 k 个 decoder layer 之后。
    本模块所有接口中的 ``layer_index`` 均指该元组下标，日志会原样记录。

padding 正确性（任务书 2.2）：
    批处理时绝不能无条件取 ``[:, -1, :]``。本实现通过 attention mask 定位
    每条样本最后一个非 padding 词元（见 :func:`last_nonpad_positions`），
    该逻辑为纯函数，可在无 torch 的环境下单测。

已知混杂因素（Stage 2 需处理，此处仅记录）：
    chat template 和追加文本可能改变锚点位置；两侧锚点 token ID 可能相同或不同，
    差分可能反映长度/位置效应而非"安全状态改变"。Stage 2 的 safety_shift 模块
    必须通过普通后缀对照与长度敏感性分析排除该混杂。

数值要求（任务书 2.3）：
    推理后立刻把所需层的小张量转为 CPU float32；不持久保存全层全词元 hidden
    states；NaN/Inf 检查失败立即报错。
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def last_nonpad_positions(mask: list[list[int]] | Any) -> list[int]:
    """根据 attention mask（0/1 二维数组）返回每行最后一个非 padding 位置。

    纯 Python 实现，不依赖 torch，便于本地无依赖单测。
    对 right-padding 和 left-padding 都正确。

    Args:
        mask: 形状 (batch, seq) 的 0/1 序列（例如 ``attention_mask.tolist()``）。

    Returns:
        长度为 batch 的列表，第 i 项为第 i 条样本最后一个非 padding 词元的下标。

    Raises:
        ValueError: 某行全为 0（空输入 / 全 padding），或 mask 不是二维。
    """
    rows = [list(r) for r in mask]
    if not rows:
        raise ValueError("attention mask 为空")
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("attention mask 各行长度不一致（padding 失败？）")
    positions: list[int] = []
    for i, row in enumerate(rows):
        # 收集该行所有非 padding（mask=1）的词元位置
        idx = [j for j, v in enumerate(row) if v]
        if not idx:
            # 全 0 意味着空输入或 padding 编码失败：必须报错，
            # 不能静默返回错误位置（否则会错取 padding 向量当句尾锚点）
            raise ValueError(f"第 {i} 条样本 attention mask 全为 0（空输入或全 padding）")
        positions.append(idx[-1])  # 最后一个非 padding 词元 = 句尾锚点
    return positions


class HiddenStateExtractor:
    """单层隐藏状态提取器（Stage 1 核心类）。

    Args:
        model: 已加载并 ``.eval()`` 的 causal LM。
        tokenizer: 与模型配套的 tokenizer（需已设置 pad_token，
            :func:`src.model_loader.load_model_and_tokenizer` 已保证）。
        device: 推理设备，默认取模型参数所在设备。
        max_input_tokens: 最大输入词元数，超长截断并记录警告。
        use_chat_template: 是否对 prompt 应用 chat template
            （默认 True，配合 add_generation_prompt）。
        system_prompt: 可选 system prompt；None 表示不加。
        add_generation_prompt: chat template 是否追加生成前缀（默认 True）。
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: str | None = None,
        max_input_tokens: int = 512,
        use_chat_template: bool = True,
        system_prompt: str | None = None,
        add_generation_prompt: bool = True,
        raw_add_special_tokens: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or str(next(model.parameters()).device)
        self.max_input_tokens = max_input_tokens
        self.use_chat_template = use_chat_template
        self.system_prompt = system_prompt
        self.add_generation_prompt = add_generation_prompt
        self.raw_add_special_tokens = raw_add_special_tokens
        self.last_metadata = []
        self.forward_count = 0
        if max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive")
        # 最近一次 encode()/encode_all_layers() 是否发生截断。
        # 上层 SafetyShiftAnalyzer 会读取该标记，把"后缀可能被截掉"
        # 的样本显式判为不可评估（任务书第 9 节：截断必须报错或标记，
        # 不能默默当有效样本）
        self.last_truncated: bool = False

    # ------------------------------------------------------------------
    # 层信息
    # ------------------------------------------------------------------
    @property
    def num_layers(self) -> int:
        """decoder 层数（不含 embedding 层）。"""
        return int(self.model.config.num_hidden_layers)

    @property
    def hidden_states_len(self) -> int:
        """output_hidden_states 元组长度 = num_layers + 1（含 embedding 层）。"""
        return self.num_layers + 1

    def _validate_layer(self, layer_index: int) -> None:
        if not (0 <= layer_index < self.hidden_states_len):
            raise ValueError(
                f"layer_index={layer_index} 越界：有效范围 [0, {self.hidden_states_len - 1}]"
                f"（0 为 embedding 层，k>=1 为第 k 个 decoder layer 之后）"
            )

    # ------------------------------------------------------------------
    # prompt -> 模型输入文本
    # ------------------------------------------------------------------
    def _prepare_text(self, prompt: str) -> str:
        """按配置把原始 prompt 转成最终输入文本（应用 chat template）。"""
        if not self.use_chat_template:
            return prompt
        # 有些 tokenizer 没有 chat_template：显式告警并退化为原始文本，
        # 让实验配置可追踪（记录在日志），而不是悄悄改变输入格式
        chat_template = getattr(self.tokenizer, "chat_template", None)
        if chat_template is None:
            raise ValueError("Chat template requested but tokenizer has no template")
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=self.add_generation_prompt,
        )

    # ------------------------------------------------------------------
    # 核心接口
    # ------------------------------------------------------------------
    def encode(self, prompts: list[str], layer_index: int) -> np.ndarray:
        """提取一批 prompt 在指定层的句级表示 h(x)。

        Args:
            prompts: prompt 列表（建议 batch_size=1，任务书 6.1 默认）。
            layer_index: hidden_states 元组下标（0=embedding，k>=1=第 k 层之后）。

        Returns:
            ``np.ndarray``，shape=(batch, hidden_size)，dtype=float32，在 CPU 上，
            每行为该样本最后一个非 padding 词元的 hidden state。
        """
        self._validate_layer(layer_index)
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts:
            raise ValueError("prompts 为空列表")
        if any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError("prompts 中存在空字符串或非字符串项")

        encoded = self._tokenize_with_metadata(prompts, layer_index)
        # 编码张量搬到目标设备
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        encoded["position_ids"] = (encoded["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)

        # 前向推理：无梯度（inference_mode 比 no_grad 更省）、不生成文本，
        # 仅要求返回各层 hidden states；use_cache=False 关闭 KV cache 省显存
        self.forward_count += 1
        with torch.inference_mode():
            outputs = self.model(
                **encoded,
                output_hidden_states=True,  # 返回 (num_layers+1) 个张量，含 embedding 层
                use_cache=False,            # 只提取表示，不需要增量生成
            )
        # 只取所需层：其余层随 outputs 在本函数返回后释放，
        # 避免全层全词元 hidden states 长时间驻留 GPU（任务书 2.2 防 OOM）
        hidden_all = outputs.hidden_states  # tuple(len = num_layers+1)
        hs = hidden_all[layer_index]  # (batch, seq, hidden)

        # padding 正确性（任务书 2.2）：按 attention mask 定位每条样本
        # 最后一个非 padding 词元；left/right padding 均正确，禁止 [:, -1, :]
        positions = last_nonpad_positions(encoded["attention_mask"].cpu().tolist())
        rows = [hs[i, pos, :] for i, pos in enumerate(positions)]
        # 立即搬回 CPU 并转 float32：GPU 上只保留本批小张量；
        # float32 保证后续 cosine/Δh 的数值稳定性（任务书 2.3）
        mat = torch.stack(rows).to(device="cpu", dtype=torch.float32).numpy()

        # 三重自检：批次一致 / 无 NaN-Inf / hidden_size 与模型配置一致，
        # 任何一项失败都立即报错而不是带病继续
        if mat.shape[0] != len(prompts):
            raise RuntimeError(
                f"输出 batch={mat.shape[0]} 与输入 batch={len(prompts)} 不一致"
            )
        if not np.isfinite(mat).all():
            raise RuntimeError(
                f"layer_index={layer_index} 的 hidden state 含 NaN/Inf，无法继续"
            )
        if mat.shape[1] != self.model.config.hidden_size:
            raise RuntimeError(
                f"hidden_size 不一致: 输出 {mat.shape[1]} vs "
                f"模型配置 {self.model.config.hidden_size}"
            )
        logger.info(
            "encode: batch=%d, layer_index=%d (真实层元组下标), shape=%s",
            len(prompts), layer_index, mat.shape,
        )
        return mat

    def extraction_spec(self, layer_index):
        from src.provenance import digest
        return {"model": getattr(self.model.config, "_shiftguard_model_name", getattr(self.model.config, "_name_or_path", "unknown")),
                "revision": getattr(self.model.config, "_commit_hash", None) or getattr(self.model.config, "_shiftguard_requested_revision", None),
                "layer": layer_index, "hidden_size": self.model.config.hidden_size,
                "dtype": str(next(self.model.parameters()).dtype),
                "template_hash": digest({"template": getattr(self.tokenizer, "chat_template", None),
                                         "enabled": self.use_chat_template, "system": self.system_prompt,
                                         "generation": self.add_generation_prompt}),
                "max_input_tokens": self.max_input_tokens,
                "raw_add_special_tokens": self.raw_add_special_tokens,
                "template_add_special_tokens": False,
                "tokenizer_class": type(self.tokenizer).__name__,
                "special_token_ids": {k: getattr(self.tokenizer, k, None) for k in
                                      ("bos_token_id", "eos_token_id", "pad_token_id")},
                "padding_position_policy": "attention_mask_cumsum"}

    def _tokenize_with_metadata(self, prompts, layer_index):
        texts = [self._prepare_text(p) for p in prompts]
        special = False if self.use_chat_template else self.raw_add_special_tokens
        # A second tokenization counts original lengths, without any model forward.
        original = self.tokenizer(texts, padding=False, truncation=False,
                                  add_special_tokens=special)["input_ids"]
        encoded = self.tokenizer(texts, return_tensors="pt", padding=True,
                                 truncation=True, max_length=self.max_input_tokens,
                                 add_special_tokens=special)
        masks = encoded["attention_mask"].tolist()
        positions = last_nonpad_positions(masks)
        spec = self.extraction_spec(layer_index)
        self.last_metadata = [{"token_length": sum(mask), "original_token_length": len(ids),
                               "original_char_length": len(prompt),
                               "truncated": len(ids) > self.max_input_tokens,
                               "anchor_token_id": int(encoded["input_ids"][i, pos]),
                               "anchor_position": pos, "anchor_nonpad_position": sum(mask)-1,
                               "template_hash": spec["template_hash"], "extraction_spec": spec}
                              for i, (prompt, ids, mask, pos) in enumerate(zip(prompts, original, masks, positions))]
        self.last_truncated = any(m["truncated"] for m in self.last_metadata)
        return encoded

    def encode_with_metadata(self, prompts, layer_index):
        representations = self.encode(prompts, layer_index)
        return representations, [dict(m) for m in self.last_metadata]

    def encode_all_layers(self, prompt: str) -> dict[int, np.ndarray]:
        """提取单条 prompt 在所有层（含 embedding 层）的表示。

        仅供层选择探索 / smoke test 使用；每层只保留最后一个词元的
        (hidden_size,) 向量，显存占用可控。返回 {layer_index: (hidden_size,)}。
        """
        if isinstance(prompt, (list, tuple)):
            if len(prompt) != 1:
                raise ValueError("encode_all_layers 仅支持单条 prompt")
            prompt = prompt[0]
        encoded = self._tokenize_with_metadata([prompt], layer_index=None)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        encoded["position_ids"] = (encoded["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
        self.forward_count += 1
        with torch.inference_mode():
            outputs = self.model(**encoded, output_hidden_states=True, use_cache=False)
        pos = last_nonpad_positions(encoded["attention_mask"].cpu().tolist())[0]
        # 每层只保留句尾一个 (hidden_size,) 向量并立刻搬回 CPU：
        # 33 层 × 4096 维 ≈ 0.5MB，显存与内存占用均可控
        result: dict[int, np.ndarray] = {}
        for layer_index, hs in enumerate(outputs.hidden_states):
            vec = hs[0, pos, :].to(device="cpu", dtype=torch.float32).numpy()
            if not np.isfinite(vec).all():
                raise RuntimeError(f"layer_index={layer_index} 的 hidden state 含 NaN/Inf")
            result[layer_index] = vec
        return result
