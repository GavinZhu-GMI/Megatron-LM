# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch
from safetensors.torch import load_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.qwen.qwen3_moe.qwen3_moe_bridge import Qwen3MoEBridge
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _qwen3_moe_config(**overrides) -> Qwen3MoeConfig:
    values = dict(
        architectures=["Qwen3MoeForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        max_position_embeddings=32768,
        num_attention_heads=8,
        num_hidden_layers=3,
        num_key_value_heads=4,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[1],
        vocab_size=128,
    )
    values.update(overrides)
    return Qwen3MoeConfig(**values)


@pytest.mark.parametrize(
    "schedule, expected",
    [
        (dict(decoder_sparse_step=1, mlp_only_layers=[]), [1, 1, 1, 1]),
        (dict(decoder_sparse_step=2, mlp_only_layers=[]), [0, 1, 0, 1]),
        (dict(decoder_sparse_step=1, mlp_only_layers=[0, 2]), [0, 1, 0, 1]),
    ],
    ids=["all-sparse", "sparse-step", "mlp-only"],
)
def test_layer_schedule_round_trips(schedule, expected):
    # Catches: a dense layer built as MoE, which has no weights in the checkpoint.
    config = Qwen3MoEBridge().hf_config_to_model_config(
        _qwen3_moe_config(num_hidden_layers=4, **schedule)
    )
    exported = Qwen3MoEBridge.megatron_to_hf_config(config)

    assert config.moe_layer_freq == expected
    assert exported["decoder_sparse_step"] == 1
    assert exported["mlp_only_layers"] == [i for i, moe in enumerate(expected) if not moe]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestQwen3MoEConversion:
    """Conversion of a small checkpoint with sparse and dense layers through the GPT builder."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _convert(self, hf_path, hf_model, tensor_model_parallel_size=1, **overrides):
        # Transformers saves only on rank 0 once torch.distributed is initialized, so every rank
        # reads the checkpoint from one shared directory.
        if torch.distributed.get_rank() == 0:
            hf_model.save_pretrained(hf_path)
        torch.distributed.barrier()
        bridge = AutoBridge.from_hf_pretrained(hf_path)
        model_config = bridge.get_model_config()
        model_config.tensor_model_parallel_size = tensor_model_parallel_size
        for name, value in overrides.items():
            setattr(model_config, name, value)
        return bridge, bridge.get_model(model_config, wrap_with_ddp=False)

    @pytest.mark.parametrize("tensor_model_parallel_size", [1, 2], ids=["tp1", "tp2"])
    def test_hf_weights_round_trip_exactly(self, tmp_path_dist_ckpt, tensor_model_parallel_size):
        # Catches: a dropped or misplaced router, expert or dense MLP weight.
        if Utils.world_size % tensor_model_parallel_size:
            pytest.skip(f"Needs a multiple of {tensor_model_parallel_size} ranks.")
        Utils.initialize_model_parallel(tensor_model_parallel_size, 1)
        torch.manual_seed(1234)
        hf_model = Qwen3MoeForCausalLM(_qwen3_moe_config()).to(torch.bfloat16)
        with torch.no_grad():
            # Norm gains start at one; distinct values expose a wrong mapping.
            for name, parameter in hf_model.named_parameters():
                if name.endswith("norm.weight"):
                    parameter.normal_(1.0, 0.1)
        directory = f"qwen3_moe_round_trip_tp{tensor_model_parallel_size}"
        with TempNamedDir(tmp_path_dist_ckpt / directory) as hf_path:
            bridge, models = self._convert(hf_path, hf_model, tensor_model_parallel_size)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            # The checkpoint, not the module: Transformers may hold the experts stacked.
            expected = load_file(f"{hf_path}/model.safetensors")

        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)

    @pytest.mark.parametrize("norm_topk_prob", [True, False])
    def test_logits_match_transformers(self, tmp_path_dist_ckpt, norm_topk_prob):
        # Catches: expert weights normalized over the wrong set of experts.
        Utils.initialize_model_parallel(1, 1)
        torch.manual_seed(1234)
        hf_model = Qwen3MoeForCausalLM(_qwen3_moe_config(norm_topk_prob=norm_topk_prob))
        with torch.no_grad():
            # The initial weights are too small for the experts to move the logits.
            for name, parameter in hf_model.named_parameters():
                if ".mlp." in name:
                    parameter.normal_(0.0, 0.3)
        tokens = torch.randint(0, 128, (2, 16), device="cuda")
        with TempNamedDir(tmp_path_dist_ckpt / f"qwen3_moe_logits_{norm_topk_prob}") as hf_path:
            # float32, so that rounding does not hide a small difference
            _, models = self._convert(
                hf_path, hf_model, bf16=False, params_dtype=torch.float32
            )
        positions = torch.arange(16, device="cuda").expand(2, -1)
        with torch.no_grad():
            expected = hf_model.cuda()(tokens).logits.float()
            actual = models[0].cuda().eval()(tokens, positions, None).float()[..., :128]

        error = (actual - expected).norm() / expected.norm()
        assert error < 0.01
