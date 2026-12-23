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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/97f10edd1c5ca6401b10ca87b610420396bbfa46/src/megatron/bridge/models/qwen/qwen3_moe_bridge.py
# Source license: Apache-2.0.

from typing import Any

from transformers import PretrainedConfig, Qwen3MoeForCausalLM

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import AutoMapping
from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.qwen.qwen3.qwen3_bridge import Qwen3Bridge
from megatron.bridge.models.qwen.qwen35.qwen35_bridge import _moe_routed_expert_mappings
from megatron.core.models.gpt.gpt_model import GPTModel


@MegatronModelBridge.register_bridge(
    source=Qwen3MoeForCausalLM, target=GPTModel, model_type="qwen3_moe"
)
class Qwen3MoEBridge(Qwen3Bridge):
    """
    Megatron Bridge for Qwen3 MoE Causal LM.

    Qwen3 MoE is Qwen3 with a router and experts in place of the MLP of its sparse layers, so its
    RoPE checks, its attention and the MLP of its dense layers are Qwen3's.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen3-30B-A3B")
        >>> model_config = bridge.get_model_config()
    """

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Qwen3 MoE config to builder config kwargs."""
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        config_kwargs.update(
            # The layer schedule of Transformers' Qwen3MoeDecoderLayer.
            moe_layer_freq=[
                int(
                    layer not in hf_config.mlp_only_layers
                    and (layer + 1) % hf_config.decoder_sparse_step == 0
                )
                for layer in range(hf_config.num_hidden_layers)
            ],
            moe_grouped_gemm=True,
            moe_router_load_balancing_type="aux_loss",
            # A softmax over the selected experts' logits is norm_topk_prob's renormalization.
            moe_router_pre_softmax=not hf_config.norm_topk_prob,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
        )
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config: BridgeGPTModelConfig) -> dict[str, Any]:
        """Convert a Megatron Qwen3 MoE config to a Hugging Face config dict."""
        hf_config = super().megatron_to_hf_config(model_config)
        freq = model_config.moe_layer_freq
        if isinstance(freq, int):
            freq = [int(layer % freq == 0) for layer in range(model_config.num_layers)]
        hf_config["decoder_sparse_step"] = 1
        hf_config["mlp_only_layers"] = [layer for layer, is_moe in enumerate(freq) if not is_moe]
        hf_config["norm_topk_prob"] = not model_config.moe_router_pre_softmax
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Return Qwen3's parameter mappings plus the router and the experts."""
        return MegatronMappingRegistry(
            *super().mapping_registry().mappings,
            AutoMapping(
                megatron_param="decoder.layers.*.mlp.router.weight",
                hf_param="model.layers.*.mlp.gate.weight",
            ),
            *_moe_routed_expert_mappings(
                hf_prefix="model.", megatron_prefix="", experts_packed=False
            ),
        )
