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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/qwen/qwen2_bridge.py
# Source license: Apache-2.0.

from typing import Any

from transformers import PretrainedConfig, Qwen2ForCausalLM

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import QKVMapping
from megatron.bridge.models.qwen.qwen3.qwen3_bridge import Qwen3Bridge
from megatron.core.models.gpt.gpt_model import GPTModel


@MegatronModelBridge.register_bridge(source=Qwen2ForCausalLM, target=GPTModel, model_type="qwen2")
class Qwen2Bridge(Qwen3Bridge):
    """
    Megatron Bridge for Qwen2 and Qwen2.5 Causal LM.

    Qwen2 is Qwen3 with a bias on the Q, K and V projections and without QK layernorm, so its
    RoPE checks and its other weight mappings are Qwen3's.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen2.5-0.5B")
        >>> model_config = bridge.get_model_config()
    """

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Qwen2 config to builder config kwargs."""
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        config_kwargs.update(add_qkv_bias=True, qk_layernorm=False)
        return config_kwargs

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Return Qwen3's parameter mappings plus the QKV bias."""
        return MegatronMappingRegistry(
            *super().mapping_registry().mappings,
            QKVMapping(
                megatron_param="decoder.layers.*.self_attention.linear_qkv.bias",
                q="model.layers.*.self_attn.q_proj.bias",
                k="model.layers.*.self_attn.k_proj.bias",
                v="model.layers.*.self_attn.v_proj.bias",
            ),
        )
