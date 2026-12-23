# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge (Apache-2.0).
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/
# 85bd4012d6f172fa31d0a15dc05e13f6c7e5a532/src/megatron/bridge/peft/utils.py

"""Grouped expert LoRA with a shared outer and per-expert inner projection."""

from dataclasses import replace
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn

from megatron.core import ModelParallelConfig
from megatron.core.dist_checkpointing.mapping import ShardedStateDict, ShardedTensor
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear

from .adapters import ParallelLinearAdapter
from .checkpoint_utils import (
    _apply_grouped_expert_swiglu_sharded_factory,
    _make_grouped_expert_sharded_tensor,
)
from .utils import (
    _broadcast_shared_expert_weights,
    _require_process_groups,
    mark_expert_parallel_replicated,
)


class PackedPerExpertLinear(nn.Module):
    """Per-expert linear with a packed 3D weight ``[N_local, out, in]``.

    Used as the per-expert side of :class:`SharedOuterGroupedExpertAdapter`.
    Stores one parameter per projection, preserving the
    ``linear_in.weight`` / ``linear_out.weight`` checkpoint layout.
    Forward dispatches all local experts through `torch._grouped_mm`,
    including empty experts, without a rank-dependent sequence of GEMM launches.
    With ``diagonal_blocks=n`` it reads only the n equal diagonal blocks of each weight.
    """

    # [slots, *diagonal_weight().shape] of a model that serves several LoRAs.
    slot_weight: Optional[torch.Tensor] = None

    def __init__(
        self,
        num_local_experts: int,
        in_features: int,
        out_features: int,
        *,
        init_method: Optional[Callable] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        pg_collection: ProcessGroupCollection,
        diagonal_blocks: int = 1,
    ) -> None:
        super().__init__()
        self.diagonal_blocks = diagonal_blocks
        if not hasattr(torch, "_grouped_mm"):
            raise RuntimeError("PackedPerExpertLinear requires torch._grouped_mm (torch >= 2.9).")
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Shared-outer grouped GEMM requires float16 or bfloat16 adapters")
        if in_features % 8 or out_features % 8:
            raise ValueError(
                "Shared-outer grouped GEMM requires projection dimensions, including LoRA rank, "
                "to be multiples of 8"
            )
        self.pg_collection = pg_collection
        self.num_local_experts = num_local_experts
        self.in_features = in_features
        self.out_features = out_features
        weight = torch.empty(
            num_local_experts, out_features, in_features, dtype=dtype, device=device
        )
        if init_method is not None:
            for e in range(num_local_experts):
                init_method(weight[e])
        else:
            nn.init.zeros_(weight)
        self.weight = nn.Parameter(weight)
        # DDP routes ``is_expert`` weights through the EDP group; the cross-EP
        # axis is naturally distinct here (different experts on each EP rank).
        setattr(self.weight, "allreduce", False)

    @staticmethod
    def grouped_mm_offsets(
        m_splits: list[int] | torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """Return the end offset of each expert's token group, as torch._grouped_mm takes them."""
        if isinstance(m_splits, torch.Tensor):
            m_splits_i32 = m_splits.to(device=device, dtype=torch.int32)
        else:
            m_splits_i32 = torch.tensor(m_splits, device=device, dtype=torch.int32)
        return torch.cumsum(m_splits_i32, dim=0, dtype=torch.int32)

    def diagonal_weight(self) -> torch.Tensor:
        """The part of the weight that the forward reads: each row's own block, ``[N, out, in/n]``."""
        rows = self.out_features // self.diagonal_blocks
        columns = self.in_features // self.diagonal_blocks
        blocks = [
            self.weight[:, i * rows : (i + 1) * rows, i * columns : (i + 1) * columns]
            for i in range(self.diagonal_blocks)
        ]
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=1)

    def forward(self, x: torch.Tensor, offs: torch.Tensor) -> list[torch.Tensor]:
        """Apply each expert's weight to its token group; one output per diagonal block.

        ``offs`` holds the end offset of each group (see :meth:`grouped_mm_offsets`). With LoRA
        slots the groups are the experts of slot 0, then those of slot 1, and so on.
        """
        rows = self.out_features // self.diagonal_blocks
        columns = self.in_features // self.diagonal_blocks
        outputs = []
        for i in range(self.diagonal_blocks):
            row_block = slice(i * rows, (i + 1) * rows)
            column_block = slice(i * columns, (i + 1) * columns)
            if self.slot_weight is None:
                weight = self.weight[:, row_block, column_block]
            else:
                weight = self.slot_weight.flatten(0, 1)[:, row_block]
            # torch._grouped_mm expects mat2 as [num_groups, K, N]; our weight is
            # [N_local, out, in] so transpose the last two dims.
            outputs.append(
                torch._grouped_mm(x[..., column_block], weight.transpose(1, 2), offs=offs)
            )
        return outputs

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: Tuple = (), metadata: Optional[Dict] = None
    ) -> ShardedStateDict:
        """Shard the packed 3D weight along dim 0 (experts) across EP ranks."""
        key = f"{prefix}weight"
        return {
            key: _make_grouped_expert_sharded_tensor(
                self.weight,
                key,
                tp_axis=None,
                sharded_offsets=sharded_offsets,
                pg_collection=self.pg_collection,
            )
        }


class _OneGroupForward:
    """Forward of a shared weight: one group that ends at the last expert's end offset.

    The adapter calls the module, not a function of its weight: a DDP forward pre-hook waits there
    for the weight when ``overlap_param_gather`` is on.
    """

    weight: torch.Tensor
    slot_weight: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        """Apply the ``[out, in]`` weight to the rows of every expert."""
        if self.slot_weight is None:
            return torch._grouped_mm(x, self.weight.t().unsqueeze(0), offs=offs[-1:])
        # One group per LoRA slot: the end of its last expert.
        experts = offs.shape[0] // self.slot_weight.shape[0]
        ends = offs[experts - 1 :: experts].contiguous()
        return torch._grouped_mm(x, self.slot_weight.transpose(1, 2), offs=ends)


class _SharedColumnLinear(_OneGroupForward, ColumnParallelLinear):
    """The shared A of fc1; expert tensor parallel size 1."""


class _SharedRowLinear(_OneGroupForward, RowParallelLinear):
    """The shared B of fc2; expert tensor parallel size 1."""


class SharedOuterGroupedExpertAdapter(nn.Module):
    """LoRA adapter for grouped expert MLP with shared-outer semantics.

    Matches SGLang PR #21466's ``experts_shared_outer_loras=True`` contract:

    * fc1 (gate_up):  linear_in  = SHARED     (hidden -> rank)
                      linear_out = PER-EXPERT (rank -> 2*intermediate)
    * fc2 (down):     linear_in  = PER-EXPERT (intermediate -> rank)
                      linear_out = SHARED     (rank -> hidden)

    The shared side is an ``is_expert=True`` ``ColumnParallelLinear`` (fc1)
    or ``RowParallelLinear`` (fc2): the TP group is ETP (ETP=1 → local
    forward), DDP routes the weight through the EDP group, and
    :func:`mark_expert_parallel_replicated` keeps the logically-replicated
    cross-EP axis in sync (summed once per step by
    :func:`allreduce_expert_parallel_replicated_grads`).

    The per-expert side is :class:`PackedPerExpertLinear`, with one packed
    3D weight and a grouped GEMM. Expert tensor parallelism must be one;
    the packed side does not shard its matrix dimensions.

    With ``separate_gate_up=True`` the fc1 adapter is two adapters of rank
    ``dim``, one for each half of the fused output ``[gate | up]``, each with
    its own shared input projection:

        delta_gate[e] = B_gate[e] @ A_gate      delta_up[e] = B_up[e] @ A_up

    They are stored as one adapter of width ``2 * dim``: the shared side is
    ``[A_gate; A_up]`` and each expert's side is block-diagonal,
    ``[[B_gate[e], 0], [0, B_up[e]]]``. The forward reads only the diagonal
    blocks, so the others start at zero, receive zero gradient and stay zero.
    ``B @ A`` is then ``[delta_gate; delta_up]``, which a merge into the base
    weight takes as it is. ``self.dim`` stays ``dim``: both the forward and
    the merge scale by ``alpha / dim``.

    Differs from ``ParallelLinearAdapter`` in ``__init__`` and ``forward``;
    ``sharded_state_dict`` is specialized for the packed 3D per-expert side.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dim: int,
        *,
        num_local_experts: int,
        base_linear_name: str,
        activation: str = "swish",
        column_init_method: str = "xavier",
        row_init_method: str = "zero",
        input_is_parallel: bool = False,
        dropout: float = 0.0,
        model_parallel_config: Optional[ModelParallelConfig] = None,
        alpha: Optional[float] = None,
        dropout_position: str = "pre",
        base_linear_is_parallel: bool = True,
        params_device: Optional[torch.device] = None,
        params_dtype: Optional[torch.dtype] = None,
        pg_collection: ProcessGroupCollection | None = None,
        separate_gate_up: bool = False,
    ) -> None:
        """Initialize shared-outer LoRA weights with one shared and one per-expert side."""

        super().__init__()
        self.base_linear_name = base_linear_name
        self.activation = ParallelLinearAdapter._get_activation_fn(self, activation)
        self.dim = dim
        self.alpha = alpha if alpha is not None else self.dim
        self.dropout_position = dropout_position
        self.num_local_experts = num_local_experts
        self.base_linear_is_parallel = base_linear_is_parallel
        # ``is_expert=True`` is observed by param_mapping.py and by inherited
        # checkpoint helpers; the per-expert side's grad routing is set on its
        # 3D weight directly inside :class:`PackedPerExpertLinear`.
        self.is_expert = True

        if model_parallel_config is None:
            model_parallel_config = ModelParallelConfig()
        self.config = model_parallel_config
        model_parallel_config = replace(
            model_parallel_config,
            perform_initialization=True,
            sequence_parallel=False,
            params_dtype=params_dtype or model_parallel_config.params_dtype,
        )

        self.pg_collection = _require_process_groups(
            pg_collection, required_pgs=["ep", "expt_tp", "expt_dp"]
        )
        self.ep_group = self.pg_collection.ep
        self.tp_group = self.pg_collection.expt_tp
        self.expert_dp_group = self.pg_collection.expt_dp
        if self.tp_group.size() != 1:
            raise NotImplementedError("Shared-outer LoRA requires expert tensor parallel size 1")

        # ``input_is_parallel`` selects fc1 (column-parallel base) vs fc2
        # (row-parallel base). Mirrors :class:`ParallelLinearAdapter` and
        # :class:`GroupedExpertLinearAdapter`.
        self._is_fc1 = not input_is_parallel

        self.separate_gate_up = separate_gate_up
        fc1_width = dim
        if separate_gate_up:
            if not self._is_fc1:
                raise ValueError("separate_gate_up applies to the fused gate/up fc1 only")
            # The up half's matrices start dim and out_features / 2 elements into the stored
            # ones, so the halves need the alignment PackedPerExpertLinear asks of the whole.
            if dim % 8 or out_features % 16:
                raise ValueError(
                    "separate_gate_up requires a LoRA rank and a gate/up half that are multiples "
                    f"of 8, got rank {dim} and fused output {out_features}"
                )
            fc1_width = 2 * dim

        # Full per-matrix fans: the shared side is a TP-sharded Megatron linear
        # (initialized per shard) and the per-expert side is initialized one
        # expert matrix at a time, so both resolve to the same fixed scale.
        column_init = ParallelLinearAdapter._get_init_fn(
            self, column_init_method, fan_in=in_features, fan_out=dim
        )
        row_init = ParallelLinearAdapter._get_init_fn(
            self, row_init_method, fan_in=dim, fan_out=out_features
        )
        if self._is_fc1:
            # Shared A (hidden → rank); per-expert B (rank → 2*intermediate).
            self.linear_in = _SharedColumnLinear(
                in_features,
                fc1_width,
                config=model_parallel_config,
                bias=False,
                gather_output=True,
                init_method=column_init,
                is_expert=True,
                tp_group=self.tp_group,
            )
            self.linear_out = PackedPerExpertLinear(
                num_local_experts,
                fc1_width,
                out_features,
                init_method=row_init,
                device=params_device,
                dtype=params_dtype or model_parallel_config.params_dtype,
                pg_collection=self.pg_collection,
                diagonal_blocks=2 if separate_gate_up else 1,
            )
            if separate_gate_up:
                # The forward never reads these blocks, but a merge does.
                half = out_features // 2
                with torch.no_grad():
                    self.linear_out.weight[:, :half, dim:].zero_()
                    self.linear_out.weight[:, half:, :dim].zero_()
        else:
            # Per-expert A (intermediate → rank); shared B (rank → hidden).
            self.linear_in = PackedPerExpertLinear(
                num_local_experts,
                in_features,
                dim,
                init_method=column_init,
                device=params_device,
                dtype=params_dtype or model_parallel_config.params_dtype,
                pg_collection=self.pg_collection,
            )
            self.linear_out = _SharedRowLinear(
                dim,
                out_features,
                config=model_parallel_config,
                bias=False,
                input_is_parallel=True,
                skip_bias_add=True,
                init_method=row_init,
                is_expert=True,
                tp_group=self.tp_group,
            )

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # The shared weight is replicated across EP, which MCore's expert DDP does not cover.
        shared_weight = self.linear_in.weight if self._is_fc1 else self.linear_out.weight
        _broadcast_shared_expert_weights([shared_weight], self.ep_group)
        mark_expert_parallel_replicated(shared_weight, ep_group=self.ep_group)

    def forward(
        self, x: torch.Tensor, m_splits: list[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward. ``m_splits`` is the tokens-per-expert split passed through
        from the base TEGroupedLinear; required for the per-expert side.
        """
        if m_splits is None:
            raise ValueError("Shared-outer LoRA requires grouped expert token splits")
        if self.dropout_position == "pre":
            x = self.dropout(x)
        x = torch.cat(
            self.forward_grouped(x, PackedPerExpertLinear.grouped_mm_offsets(m_splits, x.device)),
            dim=-1,
        )
        if self.dropout_position == "post":
            x = self.dropout(x)
        return x

    def forward_grouped(self, x: torch.Tensor, offs: torch.Tensor) -> list[torch.Tensor]:
        """The adapter without dropout, as column blocks ``[gate, up]`` or one full-width block.

        ``offs`` holds the end offset of each expert's group (int32). The inference expert kernel
        calls this with a buffer longer than ``offs[-1]``: every matrix product, the shared one
        too, is a grouped GEMM that stops there. Training takes the same path, because another
        GEMM kernel may round differently.
        """
        # Scale the rank-sized bottleneck rather than the full-width output. Both
        # output projections are bias-free, so this is exact and avoids allocating
        # a second output-sized temporary.
        scale = self.alpha / self.dim
        if self._is_fc1:
            # Shared A → activation → per-expert B.
            x = self.linear_in(x, offs)
            x = self.activation(x)
            if scale != 1:
                x = x * scale
            return self.linear_out(x, offs)
        # Per-expert A → activation → shared B.
        (x,) = self.linear_in(x, offs)
        x = self.activation(x)
        if scale != 1:
            x = x * scale
        return [self.linear_out(x, offs)]

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: Tuple = (), metadata: Optional[Dict] = None
    ) -> ShardedStateDict:
        """Create sharded state dictionary for mixed shared/per-expert adapter weights."""

        # A single shared matrix is replicated across EP x expert-DP, not sharded
        # along the expert axis. Use both ranks so exactly one replica is saved.
        shared_name = "linear_in" if self._is_fc1 else "linear_out"
        per_expert_name = "linear_out" if self._is_fc1 else "linear_in"
        shared_weight = getattr(self, shared_name).weight
        key = f"{prefix}{shared_name}.weight"
        shared_sd = {
            key: ShardedTensor.from_rank_offsets(
                key,
                shared_weight,
                *sharded_offsets,
                replica_id=(
                    0,
                    0,
                    self.ep_group.rank() * self.expert_dp_group.size()
                    + self.expert_dp_group.rank(),
                ),
                prepend_axis_num=len(sharded_offsets),
            )
        }
        expert_sd = getattr(self, per_expert_name).sharded_state_dict(
            f"{prefix}{per_expert_name}.", sharded_offsets, metadata
        )

        if self._is_fc1 and getattr(self.config, "gated_linear_unit", False):
            singleton_local_shards = (metadata or {}).get("singleton_local_shards", False)
            linear_out_key = f"{prefix}linear_out.weight"
            expert_sd[linear_out_key] = _apply_grouped_expert_swiglu_sharded_factory(
                expert_sd[linear_out_key], sharded_offsets, singleton_local_shards
            )

        sharded_state_dict = {}
        sharded_state_dict.update(shared_sd)
        sharded_state_dict.update(expert_sd)
        return sharded_state_dict
