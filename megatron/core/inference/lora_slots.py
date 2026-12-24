# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Several LoRAs in one inference batch, each request with its own.

A slot holds one LoRA's weights. A step sorts its tokens by slot and runs each adapter product as
one grouped GEMM with a group per slot (per slot and expert for a per-expert weight), whose rows
have the bits of the same adapter alone in a batch.
"""

import torch

from megatron.core.inference.moe.slot_rows import gather_rows
from megatron.core.inference.sampling_params import NO_LORA
from megatron.core.inference.utils import get_language_model
from megatron.core.transformer.moe.moe_layer import BaseMoELayer
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.peft.adapters import ParallelLinearAdapter
from megatron.core.transformer.peft.shared_outer import (
    PackedPerExpertLinear,
    SharedOuterGroupedExpertAdapter,
)
from megatron.core.utils import unwrap_model

_GROUPED_MM_GROUPS = 1023  # torch._grouped_mm refuses 1024


class _RowOrder:
    """The rows that a layer gets in a step, sorted by LoRA slot.

    ``cpu`` and ``gpu`` are the same region of the staging buffer and of its copy at a fixed
    address: the input row at each sorted row, the sorted row of each input row (-1 where there
    is none), then the end row of each slot.
    """

    def __init__(self, cpu: torch.Tensor, gpu: torch.Tensor, max_rows: int):
        self._cpu = cpu.tensor_split([max_rows, 2 * max_rows])
        self._gpu = gpu.tensor_split([max_rows, 2 * max_rows])

    def fill(self, slots: torch.Tensor) -> None:
        """Write the order of a step whose input row i takes ``slots[i]`` to the staging buffer."""
        cpu_order, cpu_row, cpu_ends = self._cpu
        with_lora = torch.nonzero(slots != NO_LORA)[:, 0]
        order = with_lora[torch.argsort(slots[with_lora], stable=True)]
        cpu_order.fill_(-1)
        cpu_row.fill_(-1)
        cpu_order[: order.numel()] = order
        cpu_row[order] = torch.arange(order.numel(), dtype=torch.int32)
        cpu_ends[:] = torch.bincount(slots[with_lora], minlength=cpu_ends.numel()).cumsum(0)

    def multiply(self, adapter: ParallelLinearAdapter, x: torch.Tensor) -> torch.Tensor:
        """The output of ``adapter``, each row of ``x`` with its own LoRA."""
        order, row, ends = self._gpu
        flat = x.reshape(-1, x.shape[-1])
        hidden = gather_rows(flat, order[: flat.shape[0]])
        hidden = _grouped_mm(hidden, adapter.linear_in.slot_weight, ends)
        scale = adapter.alpha / adapter.dim
        if scale != 1:
            hidden = hidden * scale
        out = _grouped_mm(hidden, adapter.linear_out.slot_weight, ends)
        return gather_rows(out, row[: flat.shape[0]]).view(*x.shape[:-1], -1)


class LoRASlots:
    """The LoRAs an inference model serves together, and which one each token of a step takes.

    Build it once on the model, before the inference context and CUDA graph capture, inside the
    memory pool of the model's weights. Weights enter through the model's own adapter parameters:
    fill those (a refit or a checkpoint load), then call :meth:`store`.

    Every slot has the rank and alpha of the model's LoRA config.
    """

    def __init__(self, model: torch.nn.Module, num_slots: int, max_tokens: int):
        config = model.config
        if (
            config.transformer_impl != "inference_optimized"
            or config.tensor_model_parallel_size > 1
        ):
            # Other adapters compute from their own parameters, the same for every request.
            raise NotImplementedError(
                "LoRA slots need transformer_impl='inference_optimized' and tensor parallel size 1"
            )
        self.num_slots = num_slots
        self.filled: set[int] = set()  # a request for another slot is refused
        self._staged = False
        self.max_tokens = max_tokens
        device = torch.cuda.current_device()
        # Refreshed by stage(): the slot of each token, the order of the decoder's rows (one per
        # token) and the order of the output layer's rows.
        order_size = 2 * max_tokens + num_slots
        sizes = [max_tokens, order_size, order_size]
        self._cpu = torch.zeros(sum(sizes), dtype=torch.int32, pin_memory=True)
        self._gpu = torch.zeros(sum(sizes), dtype=torch.int32, device=device)
        self._cpu_slot, *cpu_orders = self._cpu.split(sizes)
        self._slot, *gpu_orders = self._gpu.split(sizes)
        self._token_rows, self._logit_rows = (
            _RowOrder(cpu, gpu, max_tokens) for cpu, gpu in zip(cpu_orders, gpu_orders)
        )
        self._linears: list[torch.nn.Module] = []
        language_model = get_language_model(unwrap_model(model))
        # Only the last pipeline stage has the output layer.
        output_modules = (
            list(language_model.output_layer.modules()) if language_model.post_process else []
        )
        self._output_modules = set(output_modules)
        for module in [*language_model.decoder.modules(), *output_modules]:
            if isinstance(module, ParallelLinearAdapter):
                module.lora_slots = self
            if isinstance(module, (ParallelLinearAdapter, SharedOuterGroupedExpertAdapter)):
                self._linears += [module.linear_in, module.linear_out]
            if isinstance(module, BaseMoELayer) and any(
                isinstance(m, SharedOuterGroupedExpertAdapter) for m in module.experts.modules()
            ):
                self._route(module)
        if not self._linears:
            raise ValueError("LoRA slots need a model with adapters")
        served = {id(linear.weight) for linear in self._linears}
        for name, parameter in model.named_parameters():
            if ".adapter." in name and id(parameter) not in served:
                raise NotImplementedError(f"LoRA slots do not serve the adapter {name}")
        for linear in self._linears:
            # A plain tensor: a refit and a checkpoint cover the adapter parameters only.
            weight = _used_weight(linear)
            if any(size % 8 for size in weight.shape[-2:]):
                # torch._grouped_mm pads the rows of such an output; gather_rows needs them dense.
                raise ValueError(
                    f"LoRA slots need widths that are multiples of 8, got a weight of {weight.shape}"
                )
            linear.slot_weight = weight.new_zeros(num_slots, *weight.shape)

    def _route(self, moe_layer: BaseMoELayer) -> None:
        """Let the dispatcher carry each token's slot to the experts, whose adapters need it."""
        dispatcher = moe_layer._inference_token_dispatcher
        if not isinstance(dispatcher, NVLSAllGatherVDispatcher):
            raise NotImplementedError("LoRA slots on experts need the NVLS inference dispatcher")
        groups = self.num_slots * moe_layer.num_local_experts
        if groups > _GROUPED_MM_GROUPS:
            raise ValueError(
                f"{self.num_slots} LoRA slots x {moe_layer.num_local_experts} local experts = "
                f"{groups} groups; torch._grouped_mm takes {_GROUPED_MM_GROUPS}"
            )
        dispatcher.lora_slots = self
        moe_layer.experts.lora_slots = self

    @torch.no_grad()
    def store(self, slot: int) -> None:
        """Copy the LoRA now in the model's adapter parameters into ``slot``.

        The engine must hold no request with this slot: the rest of its tokens would take the new
        weights, on a KV cache of the old ones.
        """
        if not 0 <= slot < self.num_slots:
            raise ValueError(f"LoRA slot {slot} is not in [0, {self.num_slots})")
        for linear in self._linears:
            linear.slot_weight[slot].copy_(_used_weight(linear))
        self.filled.add(slot)

    def stage(
        self,
        request_slots: torch.Tensor,
        token_counts: torch.Tensor,
        logit_counts: torch.Tensor,
        non_blocking: bool = False,
    ) -> None:
        """Publish a step: the consecutive rows of request i take ``request_slots[i]``.

        It has ``token_counts[i]`` rows in the decoder and ``logit_counts[i]`` in the output layer.
        All are CPU tensors. With ``non_blocking`` the caller waits for the copy before the next one.
        """
        token_slots = torch.repeat_interleave(request_slots, token_counts)
        self._cpu_slot.fill_(NO_LORA)
        self._cpu_slot[: token_slots.numel()] = token_slots
        self._token_rows.fill(token_slots)
        self._logit_rows.fill(torch.repeat_interleave(request_slots, logit_counts))
        self._gpu.copy_(self._cpu, non_blocking=non_blocking)
        self._staged = True

    def _check_staged(self) -> None:
        if not self._staged:
            raise RuntimeError(
                "a model with LoRA slots ran before any step was staged: give the slots to its "
                "dynamic inference engine as InferenceConfig.lora_slots"
            )

    def dense(self, adapter: ParallelLinearAdapter, x: torch.Tensor) -> torch.Tensor:
        """The output of an adapter outside the experts, each row with its request's LoRA."""
        self._check_staged()
        rows = self._logit_rows if adapter in self._output_modules else self._token_rows
        return rows.multiply(adapter, x)

    def encode_routing(self, routing_map: torch.Tensor, num_experts: int) -> torch.Tensor:
        """Put each token's slot into its expert ids, so that the expert all-gather carries it."""
        self._check_staged()
        slot = self._slot[: routing_map.shape[0], None]
        return routing_map + (slot + 1) * num_experts


def _used_weight(linear: torch.nn.Module) -> torch.Tensor:
    if isinstance(linear, PackedPerExpertLinear):
        return linear.diagonal_weight().detach()
    return linear.weight.detach()


def _grouped_mm(x: torch.Tensor, weight: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    return torch._grouped_mm(x, weight.transpose(1, 2), offs=ends)
