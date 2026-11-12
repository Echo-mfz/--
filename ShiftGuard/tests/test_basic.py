"""ShiftGuard MVP - Stage 1 基础测试。

只检查（约束补充版要求）：
- Python 语法 / import 关系；
- 函数接口存在且签名正确；
- 核心纯函数逻辑（attention mask 定位最后一个非 padding 词元）。

需要 torch / transformers 的测试用 ``importorskip`` 跳过，
本地无依赖时不会失败；在 AutoDL（依赖已安装）上会真正执行。
不依赖模型权重与 GPU。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest


# ----------------------------------------------------------------------
# 1. import 关系与接口
# ----------------------------------------------------------------------
def test_import_model_loader():
    import src.model_loader as ml

    assert callable(ml.load_config)
    assert callable(ml.load_model_and_tokenizer)
    assert callable(ml.load_from_config)
    assert callable(ml.resolve_dtype)


def test_import_hidden_state():
    import src.hidden_state as hs

    assert callable(hs.last_nonpad_positions)
    assert hasattr(hs.HiddenStateExtractor, "encode")
    assert hasattr(hs.HiddenStateExtractor, "encode_all_layers")
    assert hasattr(hs.HiddenStateExtractor, "num_layers")


def test_sample_data_is_valid_json():
    import json

    path = Path(__file__).resolve().parents[1] / "data" / "sample.json"
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list) and len(data) >= 3
    kinds = {d["prompt_kind"] for d in data}
    assert {"benign", "ordinary_suffix"} <= kinds
    for d in data:
        assert d["base_prompt"] is not None
        if d["suffix"] is not None:
            assert d["base_prompt"] + d["suffix"] == d["full_prompt"]
            assert d["suffix_start_char"] == len(d["base_prompt"])


def test_config_yaml_loadable():
    import src.model_loader as ml

    path = Path(__file__).resolve().parents[1] / "configs" / "model.yaml"
    cfg = ml.load_config(path)
    assert "model" in cfg and "name_or_path" in cfg["model"]
    assert cfg["model"]["dtype"] in ("auto", "float32", "float16", "bfloat16")


# ----------------------------------------------------------------------
# 2. 纯函数逻辑：最后一个非 padding 词元定位（无需 torch）
# ----------------------------------------------------------------------
def test_last_nonpad_single_no_padding():
    from src.hidden_state import last_nonpad_positions

    assert last_nonpad_positions([[1, 1, 1]]) == [2]


def test_last_nonpad_batch_right_padding():
    from src.hidden_state import last_nonpad_positions

    # 两条样本 right-padding：第二条短，pad 在尾部
    mask = [
        [1, 1, 1, 1],
        [1, 1, 0, 0],
    ]
    assert last_nonpad_positions(mask) == [3, 1]


def test_last_nonpad_batch_left_padding():
    from src.hidden_state import last_nonpad_positions

    # left-padding：pad 在头部
    mask = [
        [1, 1, 1, 1],
        [0, 0, 1, 1],
    ]
    assert last_nonpad_positions(mask) == [3, 3]


def test_last_nonpad_all_padding_raises():
    from src.hidden_state import last_nonpad_positions

    with pytest.raises(ValueError):
        last_nonpad_positions([[1, 0], [0, 0]])
    with pytest.raises(ValueError):
        last_nonpad_positions([[]])


def test_last_nonpad_ragged_mask_raises():
    from src.hidden_state import last_nonpad_positions

    with pytest.raises(ValueError):
        last_nonpad_positions([[1, 1], [1]])


# ----------------------------------------------------------------------
# 3. torch 相关（AutoDL 上执行；本地无 torch 自动跳过）
# ----------------------------------------------------------------------
def test_resolve_dtype():
    torch = pytest.importorskip("torch")
    from src.model_loader import resolve_dtype

    assert resolve_dtype("float32") == torch.float32
    assert resolve_dtype("float16") == torch.float16
    assert resolve_dtype("bfloat16") == torch.bfloat16
    assert resolve_dtype("auto") is None
    with pytest.raises(ValueError):
        resolve_dtype("int8")


def _make_fake_stack(batch: int, seq: int, hidden: int, num_layers: int = 2):
    """构造 fake model / tokenizer，验证 encode 的选层、padding 对齐、CPU float32 输出。"""
    torch = pytest.importorskip("torch")

    class FakeConfig:
        num_hidden_layers = num_layers
        hidden_size = hidden

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(1))
            self.config = FakeConfig()
            self.call_count = 0

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            assert kwargs.get("output_hidden_states") is True
            assert kwargs.get("use_cache") is False
            self.call_count += 1
            # 确定性 hidden state：state[l][i, pos, d] = id * d + l。
            # 只依赖词元 id / 层号，与 batch 形状无关，保证同一样本在
            # 不同批形状下取到的向量完全一致（padding 对齐断言的前提）。
            x = input_ids.to(torch.float32).unsqueeze(-1)  # (b, s, 1)
            d = torch.arange(self.config.hidden_size, dtype=torch.float32)
            states = tuple(
                x * d + float(li) for li in range(self.config.num_hidden_layers + 1)
            )
            return type("Out", (), {"hidden_states": states})()

    class FakeTokenizer:
        pad_token = "<pad>"
        chat_template = None  # 退化原始文本，不走 apply_chat_template

        def __call__(self, texts, return_tensors=None, padding=True,
                     truncation=True, max_length=512, add_special_tokens=True):
            assert isinstance(texts, list)
            # 词元 id 只依赖文本内容、与样本在批内的位置无关：
            # 同一段文本在任何批形状下得到相同向量（padding 对齐断言的前提）
            ids = [
                [sum(ord(c) for c in w) % 89 + 1 for w in t.split()]
                for t in texts
            ]
            if return_tensors is None:
                return {"input_ids": ids}
            if truncation:
                ids = [r[:max_length] for r in ids]
            max_len = max(len(r) for r in ids)
            input_ids = torch.zeros(len(ids), max_len, dtype=torch.long)
            attention_mask = torch.zeros(len(ids), max_len, dtype=torch.long)
            for i, row in enumerate(ids):
                input_ids[i, : len(row)] = torch.tensor(row)
                attention_mask[i, : len(row)] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    return FakeModel(), FakeTokenizer()


def test_encode_with_fake_model_single():
    import numpy as np

    model, tokenizer = _make_fake_stack(batch=1, seq=4, hidden=8, num_layers=2)
    from src.hidden_state import HiddenStateExtractor

    ex = HiddenStateExtractor(model, tokenizer, use_chat_template=False)
    assert ex.num_layers == 2
    assert ex.hidden_states_len == 3
    h = ex.encode(["hello world foo bar"], layer_index=2)
    assert h.shape == (1, 8)
    assert h.dtype == np.float32
    assert np.isfinite(h).all()


def test_encode_with_fake_model_batch_padding_alignment():
    """两条长度不同的 prompt：必须各自取最后一个非 padding 词元。"""
    import numpy as np
    import torch

    model, tokenizer = _make_fake_stack(batch=2, seq=6, hidden=8, num_layers=2)
    from src.hidden_state import HiddenStateExtractor

    ex = HiddenStateExtractor(model, tokenizer, use_chat_template=False)
    long_prompt = "aaaa bbbb cccc dddd eeee ffff"   # 6 词
    short_prompt = "aaaa bbbb cccc"                 # 3 词（会被 padding 到 6）
    h = ex.encode([long_prompt, short_prompt], layer_index=1)
    assert h.shape == (2, 8)
    assert h.dtype == np.float32
    assert np.isfinite(h).all()

    # 单独编码短 prompt（不 padding），其结果应与批处理中该行一致：
    # 证明取的是"最后一个非 padding 词元"而非"序列末尾词元"
    h_single = ex.encode([short_prompt], layer_index=1)
    torch.testing.assert_close(
        torch.from_numpy(h[1]), torch.from_numpy(h_single[0])
    )


def test_encode_layer_bounds_and_empty_input():
    pytest.importorskip("torch")
    model, tokenizer = _make_fake_stack(batch=1, seq=4, hidden=8, num_layers=2)
    from src.hidden_state import HiddenStateExtractor

    ex = HiddenStateExtractor(model, tokenizer, use_chat_template=False)
    with pytest.raises(ValueError):
        ex.encode(["x"], layer_index=3)   # 越界（有效 0..2）
    with pytest.raises(ValueError):
        ex.encode([], layer_index=1)
    with pytest.raises(ValueError):
        ex.encode([""], layer_index=1)    # 空 prompt
