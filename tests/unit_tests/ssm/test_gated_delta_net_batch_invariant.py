# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GatedDeltaNet on the canonical GDP kernels, in batch-invariant mode."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_experimental_attention_variant_module_spec,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA
from megatron.core.ssm.ops.gdp import batch_invariant_mixer
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.attention import HAVE_FA4
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
)
from megatron.core.transformer.enums import AttnBackend
from megatron.core.tuning import policy as tuning_policy
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_FLA), reason="needs CUDA and FLA"
)

_BATCH_INVARIANT = dict(
    batch_invariant_mode=True,
    batch_invariant_backend="te_native",
    attention_backend=AttnBackend.flash,
    flash_attention_version=4 if HAVE_FA4 else 3,
    attention_dropout=0.0,
    hidden_dropout=0.0,
)


def _config(**changes) -> TransformerConfig:
    # Twice as many value heads as key heads: the layer repeats each key head.
    return TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=8,
        num_query_groups=2,
        normalization="RMSNorm",
        layernorm_zero_centered_gamma=True,
        activation_func=F.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
        experimental_attention_variant="gdn",
        linear_attention_freq=[1],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        transformer_impl="transformer_engine",
        **changes,
    )


def _build(config: TransformerConfig, **layer_arguments):
    spec = get_experimental_attention_variant_module_spec(config=config)
    gdn = spec.module(
        config,
        submodules=spec.submodules,
        layer_number=1,
        conv_init=1.0,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        **layer_arguments,
    )
    return gdn.cuda().bfloat16()


def _exact(got: torch.Tensor, want: torch.Tensor):
    assert got.shape == want.shape and got.dtype == want.dtype
    differing = (got != want).sum().item()
    assert differing == 0, f"{differing} of {want.numel()} values differ"


def _prefill_context(tokens: int, chunked: bool) -> SimpleNamespace:
    zeros = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    return SimpleNamespace(
        is_chunked_prefill_enabled=lambda: chunked,
        mamba_metadata=SimpleNamespace(
            cu_seqlens=torch.tensor([0, tokens], device="cuda", dtype=torch.int32),
            batch_indices_prefill=torch.tensor([2], device="cuda", dtype=torch.int32),
            intermediate_ssm_out=None,
            conv_seq_idx=zeros,
            conv_seq_start=zeros,
        ),
    )


def _prefill_then_decode(gdn, hidden_states, prefill_tokens: int, cuts=()) -> torch.Tensor:
    """The layer's output for one request, [tokens, 1, hidden], served as dynamic inference
    serves it: a packed prefill of the first tokens, in one piece or cut at `cuts` as chunked
    prefill cuts it, then one decode step a token."""
    tokens = hidden_states.shape[0]
    conv_shape, ssm_shape = gdn.mamba_state_shapes_per_request()
    conv_state = torch.zeros(4, *conv_shape, device="cuda", dtype=torch.bfloat16)
    ssm_state = torch.zeros(4, *ssm_shape, device="cuda", dtype=torch.float32)
    slot = torch.tensor([2], device="cuda", dtype=torch.int32)
    edges = [0, *cuts, prefill_tokens]
    projected, _ = gdn.in_proj(hidden_states)
    with (
        patch.object(
            batch_invariant_mixer, "packed_prefill", wraps=batch_invariant_mixer.packed_prefill
        ) as canonical_prefill,
        patch.object(
            batch_invariant_mixer, "decode", wraps=batch_invariant_mixer.decode
        ) as canonical_decode,
    ):
        outputs = [
            gdn.ssm_prefill(
                projected[start:end],
                conv_state,
                ssm_state,
                _prefill_context(end - start, chunked=bool(cuts)),
            )
            for start, end in zip(edges, edges[1:])
        ]
        for token in projected[prefill_tokens:]:
            outputs.append(
                gdn.ssm_decode(
                    token.view(1, 1, -1), conv_state, ssm_state, batch_indices=slot
                ).transpose(0, 1)
            )
    # Without these the serving ran the FLA kernels.
    assert canonical_prefill.call_count == len(edges) - 1
    assert canonical_decode.call_count == tokens - prefill_tokens
    served, _ = gdn.out_proj(torch.cat(outputs, dim=0))
    return served


class TestBatchInvariantGatedDeltaNet:

    @pytest.fixture(autouse=True)
    def _model_parallel(self, monkeypatch):
        monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
        monkeypatch.setattr(tuning_policy, "_deterministic_override", True)
        Utils.initialize_model_parallel(1, 1)
        torch.manual_seed(123)
        model_parallel_cuda_manual_seed(123)
        yield
        disable_batch_invariant_mode()
        Utils.destroy_model_parallel()

    def _fla_and_canonical(self):
        """The same weights in a layer on the FLA kernels and in one on the canonical kernels,
        with batch-invariant mode on from here to the end of the test."""
        config = _config()
        fla = _build(config)
        with torch.no_grad():
            # A norm weight that differs per channel, so that a wrong use of it shows.
            fla.out_norm.weight.uniform_(-0.5, 0.5)
        canonical = _build(replace(config, **_BATCH_INVARIANT))
        canonical.load_state_dict(fla.state_dict())
        enable_batch_invariant_mode(backend=canonical.config.batch_invariant_backend)
        return fla, canonical

    def test_the_canonical_kernels_give_the_fla_kernels_output(self):
        """Catches a wrong channel order, head repeat or gate between the layer and the
        canonical kernels: each still gives the same bits on every path."""
        fla, canonical = self._fla_and_canonical()
        hidden_states = torch.randn(200, 2, fla.hidden_size, device="cuda").bfloat16()
        with torch.no_grad():
            want, _ = fla(hidden_states)
            with patch.object(
                batch_invariant_mixer, "chunk_forward", wraps=batch_invariant_mixer.chunk_forward
            ) as canonical_forward:
                got, _ = canonical(hidden_states)
        assert canonical_forward.call_count == 1
        gap = ((got.float() - want.float()).abs().max() / want.float().abs().max()).item()
        assert gap < 2e-2, f"largest difference over largest magnitude: {gap:.3e}"

    def test_training_prefill_and_decode_give_the_same_bits(self):
        """Catches a serving path that leaves the training forward's recurrence, and an output
        that depends on the other rows of the batch."""
        _, canonical = self._fla_and_canonical()
        hidden_states = torch.randn(37, 2, canonical.hidden_size, device="cuda").bfloat16()
        with torch.no_grad():
            trained, _ = canonical(hidden_states)
            alone, _ = canonical(hidden_states[:, :1])
            _exact(alone, trained[:, :1])
            canonical.eval()
            served = _prefill_then_decode(canonical, hidden_states[:, :1], prefill_tokens=20)
        _exact(served, trained[:, :1])

    @pytest.mark.parametrize("cuts", [(64, 128), (37, 100)])
    def test_a_chunked_prefill_gives_the_bits_of_one_prefill(self, cuts):
        """Catches a prefill that loses the convolution tail or the recurrent state between two
        chunks, and one whose bits depend on where a chunk ends: on the kernels' 64-token blocks
        and inside them."""
        _, canonical = self._fla_and_canonical()
        hidden_states = torch.randn(150, 1, canonical.hidden_size, device="cuda").bfloat16()
        with torch.no_grad():
            trained, _ = canonical(hidden_states)
            canonical.eval()
            served = _prefill_then_decode(canonical, hidden_states, prefill_tokens=140, cuts=cuts)
        _exact(served, trained)

    def test_the_fla_kernels_refuse_a_chunked_prefill(self):
        """Catches the refusal lifted for the kernels that were not compared in chunks."""
        fla, _ = self._fla_and_canonical()
        fla.eval()
        conv_shape, ssm_shape = fla.mamba_state_shapes_per_request()
        with pytest.raises(AssertionError, match="batch-invariant mode only"):
            fla.ssm_prefill(
                torch.zeros(8, 1, 1, device="cuda"),
                torch.zeros(4, *conv_shape, device="cuda", dtype=torch.bfloat16),
                torch.zeros(4, *ssm_shape, device="cuda"),
                _prefill_context(8, chunked=True),
            )

    def test_a_rows_gradient_does_not_depend_on_the_batch(self):
        """Catches a backward of the layer whose result for a row changes with the other rows."""
        _, canonical = self._fla_and_canonical()
        hidden_states = torch.randn(37, 2, canonical.hidden_size, device="cuda").bfloat16()

        def input_gradient(rows):
            x = rows.clone().requires_grad_(True)
            out, _ = canonical(x)
            out.float().square().sum().backward()
            return x.grad

        together = input_gradient(hidden_states)
        assert torch.isfinite(together).all() and together.abs().sum() > 0
        _exact(input_gradient(hidden_states[:, :1]), together[:, :1])

    def test_dynamic_inference_holds_the_canonical_state(self):
        """Catches a request slot sized for the FLA state while the canonical kernels write it."""
        canonical = _build(_config(**_BATCH_INVARIANT))
        _, ssm_shape = canonical.mamba_state_shapes_per_request()
        assert ssm_shape == (
            batch_invariant_mixer.GDPCache.storage_size(
                8, 32, 32, canonical.config.gdp_batch_invariant_block_size
            ),
        )

    @pytest.mark.parametrize(
        "changes",
        [{"gdn_pre_gated_delta_rule_fusion": True}, {"gdn_gated_output_norm_fusion": True}],
    )
    def test_a_gdn_fusion_is_refused(self, changes):
        """Catches a fused kernel that would run in place of the canonical ones."""
        with pytest.raises(NotImplementedError, match="without the GDN fusions"):
            _build(_config(**_BATCH_INVARIANT, **changes))

    @pytest.mark.parametrize(
        ("changes", "layer_arguments", "refusal"),
        [
            ({"linear_conv_kernel_dim": 3}, {}, "convolution width four"),
            ({"activation_func": F.gelu}, {}, "convolves with SiLU"),
            ({}, {"use_qk_l2norm": False}, "L2-normalizes the query and key"),
            (
                {"recompute_granularity": "selective", "recompute_modules": ["gdn_norm_out"]},
                {},
                "does not recompute gdn_norm_out",
            ),
        ],
    )
    def test_an_option_the_canonical_kernels_fix_is_refused(
        self, changes, layer_arguments, refusal
    ):
        """Catches a layer option that the canonical kernels would drop without a word: the same
        weights would give another function than with the mode off."""
        with pytest.raises(NotImplementedError, match=refusal):
            _build(replace(_config(**_BATCH_INVARIANT), **changes), **layer_arguments)

    @pytest.mark.parametrize("batch_invariant", [True, False])
    def test_dynamic_inference_needs_no_fla_backend_on_the_canonical_kernels(self, batch_invariant):
        """Catches the FLA-backend refusal kept for a layer that serves on the canonical kernels,
        which left a deterministic configuration with no backend that trains and serves."""
        mode = _BATCH_INVARIANT if batch_invariant else {}
        gdn = _build(_config(gdn_kernel_backend="torch", **mode))
        context = SimpleNamespace(
            is_dynamic_batching=lambda: True, num_speculative_tokens=0, enable_prefix_caching=False
        )
        hidden_states = torch.zeros(4, 1, gdn.hidden_size, device="cuda").bfloat16()
        with patch.object(gdn, "ssm_dynamic_inference", return_value="served") as serve:
            if batch_invariant:
                assert gdn(hidden_states, inference_context=context) == "served"
            else:
                with pytest.raises(ValueError, match="gdn_kernel_backend='fla'"):
                    gdn(hidden_states, inference_context=context)
        assert serve.call_count == int(batch_invariant)

    def test_a_decode_refuses_a_replay_context(self):
        """Catches a decode on the canonical kernels that drops the replay context it is given."""
        canonical = _build(_config(**_BATCH_INVARIANT))
        conv_shape, ssm_shape = canonical.mamba_state_shapes_per_request()
        with pytest.raises(AssertionError, match="Mamba-2"):
            canonical.ssm_decode(
                torch.zeros(1, 1, 1, device="cuda"),
                torch.zeros(4, *conv_shape, device="cuda", dtype=torch.bfloat16),
                torch.zeros(4, *ssm_shape, device="cuda"),
                batch_indices=torch.tensor([2], device="cuda", dtype=torch.int32),
                replay_context=object(),
            )
