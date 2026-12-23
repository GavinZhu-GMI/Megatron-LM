# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Row orders of a batch whose rows take different LoRAs."""

import torch

from megatron.core.inference.moe.permute import permute_tokens, tl, triton


@triton.jit
def _gather_rows_kernel(
    src_ptr,
    index_ptr,
    out_ptr,
    n_used_ptr,
    N,
    max_rows,
    BLOCK_N: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,  # grid size (fixed for CG)
    HAS_USED: tl.constexpr,
):
    """out[row] = src[index[row]], or zeros where the index is negative."""
    pid = tl.program_id(0)
    rows = max_rows
    if HAS_USED:
        rows = tl.minimum(tl.load(n_used_ptr), max_rows)
    if pid >= rows:
        return
    for row in tl.range(pid, rows, NUM_BLOCKS):
        at = tl.load(index_ptr + row)
        for n in tl.range(0, N, BLOCK_N):
            o = n + tl.arange(0, BLOCK_N)
            m = o < N
            source = tl.maximum(at, 0).to(tl.int64)
            value = tl.load(src_ptr + source * N + o, mask=m & (at >= 0), other=0.0)
            tl.store(out_ptr + row.to(tl.int64) * N + o, value, mask=m)


def gather_rows(
    src: torch.Tensor, index: torch.Tensor, n_used: torch.Tensor | None = None
) -> torch.Tensor:
    """Rows of ``src`` at ``index`` (int32); zeros where it is negative; undefined from n_used."""
    assert src.is_contiguous() and index.is_contiguous()
    rows, columns = index.shape[0], src.shape[1]
    out = torch.empty(rows, columns, dtype=src.dtype, device=src.device)
    blocks = min(rows, 512)
    _gather_rows_kernel[(blocks,)](
        src,
        index,
        out,
        index if n_used is None else n_used,
        columns,
        rows,
        BLOCK_N=min(triton.next_power_of_2(columns), 1024),
        NUM_BLOCKS=blocks,
        HAS_USED=n_used is not None,
    )
    return out


@triton.jit
def _split_routing_kernel(
    encoded_ptr,
    expert_ptr,
    key_ptr,
    pairs,
    num_experts,
    local_expert_start,
    num_local_experts,
    BLOCK: tl.constexpr,
):
    """Undo ``LoRASlots.encode_routing`` and key each local pair by (slot, local expert)."""
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = o < pairs
    encoded = tl.load(encoded_ptr + o, mask=m, other=-1).to(tl.int32)
    routed = encoded >= 0
    whole = tl.where(routed, encoded, 0)
    expert = whole % num_experts
    slot = whole // num_experts - 1
    local = expert - local_expert_start
    has_adapter = routed & (slot >= 0) & (local >= 0) & (local < num_local_experts)
    tl.store(expert_ptr + o, tl.where(routed, expert, -1), mask=m)
    tl.store(key_ptr + o, tl.where(has_adapter, slot * num_local_experts + local, -1), mask=m)


@triton.jit
def _match_rows_kernel(
    from_ptr, to_ptr, out_ptr, valid_tokens_ptr, max_tokens, topk, BLOCK: tl.constexpr
):
    """out[from[pair]] = to[pair] for every live pair that has a row in ``from``."""
    pairs = tl.minimum(tl.load(valid_tokens_ptr), max_tokens) * topk
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = o < pairs
    row = tl.load(from_ptr + o, mask=m, other=-1)
    value = tl.load(to_ptr + o, mask=m, other=-1)
    tl.store(out_ptr + tl.maximum(row, 0), value, mask=m & (row >= 0))


def split_routing(
    encoded: torch.Tensor, num_experts: int, local_expert_start: int, num_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(expert ids, slot * num_local_experts + local expert) of encoded ids, -1 where none."""
    experts, keys = (
        torch.empty(encoded.shape, dtype=torch.int32, device=encoded.device) for _ in range(2)
    )
    block = 1024
    _split_routing_kernel[(-(-encoded.numel() // block),)](
        encoded.contiguous(),
        experts,
        keys,
        encoded.numel(),
        num_experts,
        local_expert_start,
        num_local_experts,
        BLOCK=block,
    )
    return experts, keys


class ExpertSlotRows:
    """The rows of one expert layer's step in the order its adapters take: by slot, then expert."""

    def __init__(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        keys: torch.Tensor,
        num_groups: int,
        valid_tokens: torch.Tensor,
        base_rows: torch.Tensor,
    ):
        """``base_rows`` maps each (token, top-k) pair to its row in the base kernels' order."""
        self.hidden_states, _, _, self.ends, rows = permute_tokens(
            hidden_states, probs, keys, 0, num_groups, valid_tokens, return_slot_map=True
        )
        self.base_row = torch.empty(
            self.hidden_states.shape[0], dtype=torch.int32, device=rows.device
        )
        block = 1024
        _match_rows_kernel[(-(-rows.numel() // block),)](
            rows, base_rows, self.base_row, valid_tokens, *rows.shape, BLOCK=block
        )

    def take(self, x: torch.Tensor) -> torch.Tensor:
        """Rows of ``x``, given in the base order."""
        return gather_rows(x, self.base_row, self.ends[-1:])
