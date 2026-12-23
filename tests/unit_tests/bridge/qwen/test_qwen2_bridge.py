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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/qwen/test_qwen2_bridge.py
# Source license: Apache-2.0.

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.qwen.qwen2.qwen2_bridge import Qwen2Bridge
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


def _qwen2_config(**overrides) -> Qwen2Config:
    values = dict(
        architectures=["Qwen2ForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=32768,
        num_attention_heads=8,
        num_hidden_layers=2,
        num_key_value_heads=4,
        vocab_size=128,
    )
    values.update(overrides)
    return Qwen2Config(**values)


def test_config_has_qkv_bias_and_no_qk_layernorm():
    # Catches: Qwen3's attention settings reaching a Qwen2 model.
    result = Qwen2Bridge().hf_config_to_model_config(_qwen2_config())

    assert result.add_qkv_bias is True
    assert result.qk_layernorm is False
    assert result.add_bias_linear is False


def test_sliding_window_attention_raises():
    """Converted silently, the model would attend past the window: other outputs, no error."""
    config = _qwen2_config(use_sliding_window=True, sliding_window=8, max_window_layers=1)
    with pytest.raises(ValueError, match="use_sliding_window"):
        AutoBridge.from_hf_config(config).get_model_config()
    # The flag alone slides nothing when every layer is below max_window_layers.
    config = _qwen2_config(
        use_sliding_window=True, sliding_window=8, max_window_layers=config.num_hidden_layers
    )
    AutoBridge.from_hf_config(config).get_model_config()


def test_rope_types_megatron_core_cannot_apply_raise():
    # Catches: a Qwen2 checkpoint with dynamic RoPE converted with plain RoPE frequencies.
    config = _qwen2_config(rope_scaling={"rope_type": "dynamic", "factor": 2.0})

    with pytest.raises(ValueError, match="Unsupported RoPE type 'dynamic'"):
        Qwen2Bridge().hf_config_to_model_config(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestQwen2WeightRoundTrip:
    """HF -> Megatron -> HF weight round trip through Megatron-LM's GPT builder."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
    @pytest.mark.parametrize("tensor_model_parallel_size", [1, 2], ids=["tp1", "tp2"])
    def test_hf_weights_round_trip_exactly(
        self, tmp_path_dist_ckpt, tensor_model_parallel_size, tie_word_embeddings
    ):
        # Catches: a dropped or misplaced QKV bias.
        if Utils.world_size % tensor_model_parallel_size:
            pytest.skip(f"Needs a multiple of {tensor_model_parallel_size} ranks.")
        Utils.initialize_model_parallel(tensor_model_parallel_size, 1)
        torch.manual_seed(1234)
        hf_model = Qwen2ForCausalLM(_qwen2_config(tie_word_embeddings=tie_word_embeddings)).to(
            torch.bfloat16
        )
        with torch.no_grad():
            # Biases start at zero and norm gains at one; distinct values expose a wrong mapping.
            for name, parameter in hf_model.named_parameters():
                if name.endswith((".bias", "norm.weight")):
                    parameter.normal_(1.0, 0.1)
        expected = {name: tensor.detach().cpu() for name, tensor in hf_model.state_dict().items()}
        if tie_word_embeddings:
            # The tied head is the embedding; the checkpoint stores it once.
            expected.pop("lm_head.weight")

        # Transformers saves only on rank 0 once torch.distributed is initialized, so every rank
        # reads the checkpoint from one shared directory.
        directory = f"qwen2_round_trip_tp{tensor_model_parallel_size}_{int(tie_word_embeddings)}"
        with TempNamedDir(tmp_path_dist_ckpt / directory) as hf_path:
            if torch.distributed.get_rank() == 0:
                hf_model.save_pretrained(hf_path)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_model_parallel_size
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))

        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)
