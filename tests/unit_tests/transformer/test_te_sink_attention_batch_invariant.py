# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Batch-invariant attention with a sink softmax: the training forward against its definition and
against the paged calls of dynamic inference."""

import pytest
import torch

from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer import attention as attention_module
from megatron.core.transformer.attention import HAVE_FA4_SINK, SelfAttention
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    te_supports_batch_invariant_attention,
)
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and HAVE_FA4_SINK and te_supports_batch_invariant_attention()),
        reason="Needs a GPU, FlashAttention-4 and a TE with batch-invariant attention.",
    ),
]

HEADS, KV_HEADS, DIM, BLOCK = 8, 2, 64, 256
LENGTHS = [300, 41, 170]
WINDOW = 31


@pytest.fixture(autouse=True)
def _model_parallel():
    Utils.initialize_model_parallel(1, 1)
    yield
    Utils.destroy_model_parallel()


def _config(**overrides):
    values = dict(
        num_layers=2,
        hidden_size=HEADS * DIM,
        num_attention_heads=HEADS,
        num_query_groups=KV_HEADS,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        batch_invariant_mode=True,
        flash_attention_version=4,
        attention_backend=AttnBackend.flash,
        softmax_type="learnable",
        window_size=(WINDOW, 0),
        window_attn_skip_freq=2,  # layer 1 has the window, layer 2 has none
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    values.update(overrides)
    return TransformerConfig(**values)


def _attention(config, layer_number=1, **kwargs):
    attention = TEDotProductAttention(
        config=config,
        layer_number=layer_number,
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        **kwargs,
    ).cuda()
    if config.softmax_type == "learnable":
        with torch.no_grad():
            attention.softmax_offset.copy_(torch.linspace(-2, 6, HEADS))
    return attention


def _qkv(total):
    torch.manual_seed(7)
    heads = (HEADS, KV_HEADS, KV_HEADS)
    return [torch.randn(total, h, DIM, device="cuda", dtype=torch.bfloat16) for h in heads]


def _reference(q, k, v, sink, window):
    """Sink softmax by its definition, for one sequence, in the dtype of its inputs."""
    k, v = (x.repeat_interleave(HEADS // KV_HEADS, dim=1) for x in (k, v))
    scores = torch.einsum("qhd,khd->hqk", q, k) / DIM**0.5
    position = torch.arange(len(q), device=q.device)
    distance = position[:, None] - position[None]
    seen = (distance >= 0) & (distance <= (len(q) if window is None else window))
    scores = scores.masked_fill(~seen, float("-inf"))
    sinks = sink[:, None, None].expand(-1, len(q), 1)
    probs = torch.cat([sinks, scores], dim=-1).softmax(dim=-1)[..., 1:]
    return torch.einsum("hqk,khd->qhd", probs, v)


def _packed(padded):
    """The lengths, where each sequence starts, and the parameters of a packed batch."""
    slots = [-(-n // 64) * 64 for n in LENGTHS] if padded else LENGTHS

    def cumulative(sizes):
        return torch.tensor([0, *sizes], device="cuda").cumsum(0).to(torch.int32)

    starts = cumulative(slots)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cumulative(LENGTHS),
        cu_seqlens_kv=cumulative(LENGTHS),
        cu_seqlens_q_padded=starts if padded else None,
        cu_seqlens_kv_padded=starts if padded else None,
        max_seqlen_q=max(LENGTHS),
        max_seqlen_kv=max(LENGTHS),
    )
    return starts.tolist(), params


@pytest.mark.parametrize("layer_number, window", [(1, WINDOW), (2, None)], ids=["window", "full"])
@pytest.mark.parametrize("padded", [False, True], ids=["dense", "padded"])
def test_packed_output_and_gradients_match_the_definition(layer_number, window, padded):
    # Catches: a sink without a gradient, a window on the wrong layer, padding that is attended to
    # or that returns uninitialized rows.
    attention = _attention(_config(), layer_number)
    starts, params = _packed(padded)
    qkv = [x.requires_grad_() for x in _qkv(starts[-1])]
    weight = torch.randn(starts[-1], HEADS * DIM, device="cuda", dtype=torch.bfloat16)

    output = attention(*qkv, None, AttnMaskType.causal, packed_seq_params=params)
    output.backward(weight)

    exact = [x.detach().float().requires_grad_() for x in (*qkv, attention.softmax_offset)]
    expected = torch.zeros(starts[-1], HEADS * DIM, device="cuda")
    for start, length in zip(starts, LENGTHS):
        rows = slice(start, start + length)
        sequence = _reference(*(x[rows] for x in exact[:3]), exact[3], window).flatten(-2)
        expected = expected + torch.nn.functional.pad(
            sequence, (0, 0, start, starts[-1] - start - length)
        )
    expected.backward(weight.float())

    actual = [output, *(x.grad for x in qkv), attention.softmax_offset.grad]
    wanted = [expected, *(x.grad for x in exact)]
    for name, a, b in zip(("output", "dq", "dk", "dv", "dsink"), actual, wanted):
        assert (a.float() - b).norm() < 0.02 * b.norm(), name


@pytest.mark.parametrize("softmax_type", ["learnable", "off-by-one"])
@pytest.mark.parametrize("layer_number", [1, 2], ids=["window", "full"])
def test_training_and_dynamic_inference_agree_bitwise(softmax_type, layer_number):
    # Catches: inference that rescales a sinkless output, which rounds differently from training.
    config = _config(softmax_type=softmax_type)
    core = _attention(config, layer_number)
    q, k, v = _qkv(sum(LENGTHS))
    starts, params = _packed(padded=False)
    with torch.no_grad():
        packed = core(q, k, v, None, AttnMaskType.causal, packed_seq_params=params)
        dense = [
            core(
                *(x[start : start + length, None].contiguous() for x in (q, k, v)),
                None,
                AttnMaskType.causal,
            )[:, 0]
            for start, length in zip(starts, LENGTHS)
        ]
    assert torch.equal(packed, torch.cat(dense))

    # A paged KV cache, its blocks in reverse order.
    pages = -(-max(LENGTHS) // BLOCK)
    table = torch.arange(pages * len(LENGTHS), device="cuda", dtype=torch.int32).flip(0)
    table = table.view(len(LENGTHS), pages)
    k_cache, v_cache = (
        torch.zeros(table.numel(), BLOCK, KV_HEADS, DIM, device="cuda", dtype=x.dtype)
        for x in (k, v)
    )
    for row, (start, length) in enumerate(zip(starts, LENGTHS)):
        for page in range(-(-length // BLOCK)):
            rows = slice(start + page * BLOCK, start + min(length, (page + 1) * BLOCK))
            k_cache[table[row, page], : rows.stop - rows.start] = k[rows]
            v_cache[table[row, page], : rows.stop - rows.start] = v[rows]

    attention = object.__new__(SelfAttention)
    torch.nn.Module.__init__(attention)
    attention.config, attention.layer_number = config, layer_number
    attention.core_attention = core
    attention.batch_invariant_mode, attention.flash_attention_version = True, 4
    attention.num_attention_heads_per_partition = HEADS
    attention.eval()

    def infer(queries, cumulative, longest, used, decode):
        return attention.flash_decode_and_prefill(
            q=queries[:, None],
            k=k_cache,
            v=v_cache,
            max_seqlen_q=longest,
            max_seqlen_k=pages * BLOCK,
            cu_seqlens_q=cumulative,
            cu_seqlens_k=None,
            seqlens_k=used,
            block_table=table,
            is_decode_only=decode,
            softmax_offset=attention._get_inference_softmax_offset(),
        )[:, 0].flatten(-2)

    lengths = torch.tensor(LENGTHS, device="cuda", dtype=torch.int32)
    with torch.no_grad():
        prefill = infer(q, params.cu_seqlens_q, max(LENGTHS), lengths, False)
        last = params.cu_seqlens_q[1:].long() - 1
        one_each = torch.arange(len(LENGTHS) + 1, device="cuda", dtype=torch.int32)
        decode = infer(q[last], one_each, 1, lengths, True)
    assert torch.equal(prefill, packed)
    assert torch.equal(decode, packed[last])


def test_a_decode_step_of_static_inference_matches_the_packed_forward():
    # Catches: a refusal of the no_mask type that static inference passes after the prompt.
    attention = _attention(_config())
    q, k, v = _qkv(sum(LENGTHS))
    _, params = _packed(padded=False)
    first = slice(0, LENGTHS[0])
    with torch.no_grad():
        packed = attention(q, k, v, None, AttnMaskType.causal, packed_seq_params=params)
        step = attention(
            q[first][-1:, None], k[first][:, None], v[first][:, None], None, AttnMaskType.no_mask
        )
    assert torch.equal(step[0, 0], packed[LENGTHS[0] - 1])


@pytest.mark.parametrize(
    "overrides, kwargs, message",
    [
        (dict(flash_attention_version=3), {}, "flash_attention_version other than 4"),
        ({}, dict(attention_dropout=0.1), "attention dropout"),
    ],
)
def test_the_forward_refuses_what_the_kernel_cannot_apply(overrides, kwargs, message):
    # Catches: another kernel version than inference's, or a layer's own dropout, ignored in
    # silence; and a refusal at construction, which stops FlashAttention-3 inference.
    attention = _attention(_config(**overrides), **kwargs)
    q, k, v = (x[:, None] for x in _qkv(8))
    with pytest.raises(ValueError, match=message):
        attention(q, k, v, None, AttnMaskType.causal)


def test_a_flash_attention_4_without_sink_gradients_is_refused(monkeypatch):
    # Catches: training on an accepted release whose kernel gives the sink no gradient.
    monkeypatch.setattr(attention_module, "HAVE_FA4_SINK", False)
    q, k, v = (x[:, None] for x in _qkv(8))
    with pytest.raises(RuntimeError, match="flash-attn-4 >= 4.0.0b26"):
        _attention(_config())(q, k, v, None, AttnMaskType.causal)
