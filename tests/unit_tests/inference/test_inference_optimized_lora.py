# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""LoRA in the inference_optimized model: same bits as the training model, or a refusal."""

import dataclasses

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from megatron.core.inference.lora_slots import LoRASlots
from megatron.core.inference.moe.activations import add_used_rows_
from megatron.core.inference.sampling_params import NO_LORA
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.resharding.refit import clear_all_caches, swap_model_weights
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.custom_layers.batch_invariant_kernels import set_batch_invariant_mode
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe.token_dispatcher_inference import (
    InferenceAllGatherDispatcherBase,
    NVLSAllGatherVDispatcher,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

PEFT = LoRAConfig(
    target_modules=["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"],
    dim=8,
    alpha=16,
    lora_B_init_method="normal",
    canonical_qkv_projections=True,
    experts_shared_outer_loras=True,
    experts_shared_outer_separate_gate_up=True,
)


@pytest.fixture(params=[1, 2], ids=["ep1", "ep2"])
def ep_size(request):
    if Utils.world_size % request.param:
        pytest.skip(f"needs a multiple of {request.param} ranks")
    Utils.initialize_model_parallel(
        expert_model_parallel_size=request.param, expert_tensor_parallel_size=1
    )
    model_parallel_cuda_manual_seed(123)
    # The token count of an earlier test's context would mask these rows as padding.
    NVLSAllGatherVDispatcher._delete_buffers()
    if request.param == 1:
        InferenceAllGatherDispatcherBase.allocate_valid_tokens_tensor()
    else:
        NVLSAllGatherVDispatcher.allocate_buffers(
            per_rank_worst_case_token_count=64,
            topk=2,
            hidden_size=64,
            tp_ep_group=ProcessGroupCollection.use_mpu_process_groups().tp_ep,
            ep_invariant_combine=True,
        )
    yield request.param
    clear_all_caches()
    NVLSAllGatherVDispatcher._delete_buffers()
    Utils.destroy_model_parallel()


def _config(ep_size, impl, **kwargs):
    options = dict(
        num_layers=1,
        hidden_size=64,
        ffn_hidden_size=128,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=16,
        num_moe_experts=4,
        moe_ffn_hidden_size=64,
        moe_router_topk=2,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=1,
        activation_func=F.silu,
        gated_linear_unit=True,
        bias_activation_fusion=True,
        normalization="RMSNorm",
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        attention_backend=AttnBackend.flash,
        flash_attention_version=4,
        batch_invariant_mode=True,
        batch_invariant_backend="te_native",
        gradient_accumulation_fusion=False,
        transformer_impl=impl,
        inference_grouped_gemm_backend="torch",
        inference_moe_token_dispatcher_type="nvls",
        moe_ep_invariant_combine=ep_size > 1,
    )
    return TransformerConfig(**{**options, **kwargs})


def _model(ep_size, impl, vocab_size=128, post_process=True, **kwargs):
    config = _config(ep_size, impl, **kwargs)
    return (
        GPTModel(
            config,
            get_gpt_decoder_block_spec(config, use_transformer_engine=impl == "transformer_engine"),
            vocab_size=vocab_size,
            post_process=post_process,
            max_sequence_length=64,
            position_embedding_type="rope",
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        .cuda()
        .bfloat16()
    )


def _lora(model, peft=PEFT):
    return apply_lora(model, peft, pg_collection=model.pg_collection, training=False)


def test_adapters_reach_the_inference_model_and_give_the_training_bits(ep_size):
    """The weight copy fills every adapter, and each projection adds it as training does.

    Catches an adapter that the expert kernel or the fused norm and projection leaves out, one fed
    with the input before the norm, and a copy that skips the adapters: no error shows any of them.
    """
    train = _lora(_model(ep_size, "transformer_engine"))
    infer = _lora(_model(ep_size, "inference_optimized"))
    with torch.no_grad():
        for parameter in infer.parameters():
            parameter.fill_(float("nan"))
    swap_model_weights([train], [infer], refit_method="gloo")
    copied = dict(infer.named_parameters())
    adapters = [name for name, _ in train.named_parameters() if ".adapter." in name]
    assert len(adapters) == 12  # A and B of q, k, v, proj, fc1 and fc2
    for name, parameter in train.named_parameters():
        assert torch.equal(copied[name], parameter), name

    x = torch.randn(48, 1, 64, device="cuda", dtype=torch.bfloat16)
    left, right = train.decoder.layers[0], infer.decoder.layers[0]
    modules = {
        "qkv": lambda layer: layer.self_attention.linear_qkv,
        "proj": lambda layer: layer.self_attention.linear_proj,
        "mlp": lambda layer: layer.mlp,
    }
    with torch.no_grad(), set_batch_invariant_mode(True, backend="te_native"):
        for name, get in modules.items():
            want = get(left)(x)[0]
            with InferenceMode.active():
                whole = get(right)(x)[0]
                parts = torch.cat([get(right)(part)[0] for part in x.split(16)])
            assert torch.equal(want, whole), name
            assert torch.equal(want, parts), name

        for module in infer.modules():
            if hasattr(module, "disable_adapter_layers"):
                module.disable_adapter_layers()
        with InferenceMode.active():
            for name, get in modules.items():
                assert not torch.equal(get(left)(x)[0], get(right)(x)[0]), name


def test_each_token_of_a_mixed_batch_gets_the_bits_of_its_own_lora(ep_size):
    """Three LoRAs and the base model share a batch; each row equals that model's training forward.

    Catches a token that takes another slot's weights, an expert row added at the wrong place, a
    slot lost in the expert all-gather, and a LoRA's rows changing with who shares the batch.
    """
    train = _lora(_model(ep_size, "transformer_engine"))
    infer = _lora(_model(ep_size, "inference_optimized"))
    slots = LoRASlots(infer, num_slots=4, max_tokens=64)
    NVLSAllGatherVDispatcher.set_real_token_count_tensor(
        torch.tensor([45], dtype=torch.int32, device="cuda")
    )
    # 48 rows, the last 3 are padding of a CUDA graph; the ranks hold different requests.
    requests = torch.tensor([2, NO_LORA, 0, 2, 3, 0], dtype=torch.int32)
    requests = requests.roll(torch.distributed.get_rank())
    lengths = torch.tensor([1, 7, 16, 4, 12, 5], dtype=torch.int32)
    slot_of_row = torch.repeat_interleave(requests, lengths).cuda()
    x = torch.randn(48, 1, 64, device="cuda", dtype=torch.bfloat16)
    modules = {
        "qkv": lambda layer: layer.self_attention.linear_qkv,
        "proj": lambda layer: layer.self_attention.linear_proj,
        "mlp": lambda layer: layer.mlp,
    }
    adapters = [p for name, p in train.named_parameters() if ".adapter." in name]
    left, right = train.decoder.layers[0], infer.decoder.layers[0]
    want = {}
    with torch.no_grad(), set_batch_invariant_mode(True, backend="te_native"):
        for slot in (0, 2, 3, NO_LORA):
            for parameter in adapters:
                parameter.normal_(std=0.0 if slot == NO_LORA else 0.1 * (slot + 1))
            swap_model_weights([train], [infer], refit_method="gloo")
            if slot != NO_LORA:
                slots.store(slot)
            for name, get in modules.items():
                want[slot, name] = get(left)(x)[0]
        with InferenceMode.active():
            for get in modules.values():
                # Catches garbage without an error when the engine does not know the slots.
                with pytest.raises(RuntimeError, match="before any step was staged"):
                    get(right)(x)
        slots.stage(requests, lengths, lengths)
        with InferenceMode.active():
            for name, get in modules.items():
                got = get(right)(x)[0]
                for slot in (0, 2, 3, NO_LORA):
                    rows = torch.nonzero(slot_of_row == slot)[:, 0]
                    assert torch.equal(got[rows], want[slot, name][rows]), (name, slot)
                assert not torch.equal(want[0, name], want[2, name])


@pytest.mark.parametrize("last_token_only", [True, False])
def test_the_output_layer_takes_the_lora_of_each_logit_row(last_token_only):
    """Catches logit rows read as the step's first tokens: a prompt's row then takes another LoRA.

    The output layer gets the last token of each request, or every token.
    """
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    try:
        head = dataclasses.replace(PEFT, target_modules=[*PEFT.target_modules, "output_layer"])
        train = _lora(_model(1, "transformer_engine"), head)
        infer = _lora(_model(1, "inference_optimized"), head)
        slots = LoRASlots(infer, num_slots=4, max_tokens=64)
        requests = torch.tensor([2, NO_LORA, 0, 2, 3, 0], dtype=torch.int32)
        lengths = torch.tensor([1, 7, 16, 4, 12, 5], dtype=torch.int32)
        logit_counts = torch.ones_like(lengths) if last_token_only else lengths
        slot_of_row = torch.repeat_interleave(requests, logit_counts).cuda()
        # The last 3 rows are padding of a CUDA graph.
        x = torch.randn(len(slot_of_row) + 3, 1, 64, device="cuda", dtype=torch.bfloat16)
        want = {}
        with torch.no_grad(), set_batch_invariant_mode(True, backend="te_native"):
            for slot in (0, 2, 3, NO_LORA):
                for parameter in train.output_layer.adapter.parameters():
                    parameter.normal_(std=0.0 if slot == NO_LORA else 0.1 * (slot + 1))
                swap_model_weights([train], [infer], refit_method="gloo")
                if slot != NO_LORA:
                    slots.store(slot)
                want[slot] = train.output_layer(x)[0]
            slots.stage(requests, lengths, logit_counts)
            with InferenceMode.active():
                got = infer.output_layer(x)[0]
        for slot in (0, 2, 3, NO_LORA):
            rows = torch.nonzero(slot_of_row == slot)[:, 0]
            assert torch.equal(got[rows], want[slot][rows]), slot
        assert not torch.equal(want[0], want[2])
    finally:
        clear_all_caches()
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "options, peft, message",
    [
        ({"inference_grouped_gemm_backend": "vllm"}, {}, "inference_grouped_gemm_backend='torch'"),
        ({}, {"experts_shared_outer_loras": False}, "experts_shared_outer_loras=True"),
    ],
)
def test_expert_kernels_without_an_adapter_input_are_refused(options, peft, message):
    """Unrefused, the first would sample from the base experts and say nothing."""
    Utils.initialize_model_parallel()
    try:
        config = _config(1, "inference_optimized", **options)
        model = torch.nn.Module()
        model.config = config
        model.mlp = get_inference_optimized_moe_spec()(config=config)
        settings = {"experts_shared_outer_separate_gate_up": False, **peft}
        settings["target_modules"] = ["linear_fc1"]
        groups = ProcessGroupCollection.use_mpu_process_groups()
        with pytest.raises(NotImplementedError, match=message):
            apply_lora(model, dataclasses.replace(PEFT, **settings), pg_collection=groups)
    finally:
        Utils.destroy_model_parallel()


def test_slots_that_the_products_cannot_serve_are_refused():
    """Unrefused, the first two would sample some layers with another request's LoRA."""
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    try:
        with pytest.raises(NotImplementedError, match="inference_optimized"):
            LoRASlots(_lora(_model(1, "transformer_engine")), num_slots=2, max_tokens=64)
        elsewhere = _lora(_model(1, "inference_optimized"))
        elsewhere.draft = _lora(_model(1, "inference_optimized")).decoder
        with pytest.raises(NotImplementedError, match="adapter draft"):
            LoRASlots(elsewhere, num_slots=2, max_tokens=64)
        head = dataclasses.replace(PEFT, target_modules=["output_layer"])
        with pytest.raises(ValueError, match="multiples of 8"):
            odd = _lora(_model(1, "inference_optimized", vocab_size=100), head)
            LoRASlots(odd, num_slots=2, max_tokens=64)
        with pytest.raises(ValueError, match="1024 groups"):
            LoRASlots(_lora(_model(1, "inference_optimized")), num_slots=256, max_tokens=64)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("wrapped", [False, True], ids=["first_stage", "multimodal"])
def test_slots_find_the_language_model(wrapped):
    """Catches a read of the output layer on a pipeline stage or a wrapper that has none."""
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    try:
        infer = _lora(_model(1, "inference_optimized", post_process=wrapped))
        model = infer
        if wrapped:
            model = torch.nn.Module()
            model.config, model.language_model = infer.config, infer
        LoRASlots(model, num_slots=2, max_tokens=64)
        assert infer.decoder.layers[0].self_attention.linear_proj.adapter.lora_slots is not None
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("used", [0, 5, 700])
def test_adapter_blocks_are_added_in_the_used_rows_only(used):
    """Catches a wrong column offset or row stride, and work on the worst-case rows of the buffer.

    The buffer holds far more rows than a decode step uses, so an add over all of them gives the
    right output and a several times slower step.
    """
    out = torch.randn(1000, 48, device="cuda", dtype=torch.bfloat16)
    blocks = [torch.randn(1000, width, device="cuda", dtype=torch.bfloat16) for width in (32, 16)]
    want = out.clone()
    want[:used] += torch.cat(blocks, dim=1)[:used]
    add_used_rows_(out, blocks, torch.tensor([used], device="cuda", dtype=torch.int32))
    assert torch.equal(out, want)


class _WholeBufferOps(TorchDispatchMode):
    """Records each operator that computes past row ``used`` of a buffer of ``rows`` rows."""

    def __init__(self, rows, used):
        super().__init__()
        self.rows = rows
        self.used = used
        self.products = 0
        self.found = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        inputs = tree_leaves((args, kwargs))
        reads = any(isinstance(a, torch.Tensor) and self.rows in a.shape for a in inputs)
        if reads and func is torch.ops.aten._grouped_mm.default:
            self.products += 1
            if args[2][-1] > self.used:  # the end row of each group
                self.found.append(str(func))
        elif reads and not func.is_view:
            self.found.append(str(func))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("num_slots", [None, 3], ids=["one_lora", "slots"])
def test_adapter_products_stop_at_the_last_used_row(num_slots):
    """Catches an adapter operator that computes the worst-case rows of the expert buffer.

    Its output is right and it raises nothing: only the step is several times slower. Covers a
    LoRA scale of 1; another scale multiplies every row.
    """
    Utils.initialize_model_parallel()
    model_parallel_cuda_manual_seed(123)
    try:
        infer = _lora(_model(1, "inference_optimized"), dataclasses.replace(PEFT, alpha=PEFT.dim))
        if num_slots is not None:
            LoRASlots(infer, num_slots=num_slots, max_tokens=64)
        experts = infer.decoder.layers[0].mlp.experts
        groups = experts.num_local_experts * (num_slots or 1)
        ends = torch.full((groups,), 5, device="cuda", dtype=torch.int32)
        ends[0] = 2
        for linear in (experts.linear_fc1, experts.linear_fc2):
            adapter = linear.adapter
            x = torch.randn(1000, 64, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad(), _WholeBufferOps(rows=1000, used=5) as ops:
                adapter.forward_grouped(x, ends)
            assert ops.products >= 2, "the products were not seen"
            assert not ops.found
    finally:
        Utils.destroy_model_parallel()
