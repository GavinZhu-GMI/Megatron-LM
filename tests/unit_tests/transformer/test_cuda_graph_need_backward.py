# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Forward-only CUDA graph managers, attached to a model built without CUDA graphs."""

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.tensor_parallel.random import (
    initialize_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.cuda_graphs import CudaGraphManager, _CudagraphGlobalRecord
from megatron.core.transformer.enums import CudaGraphModule, InferenceCudaGraphScope
from megatron.core.transformer.hyper_connection_transformer_layer import (
    HyperConnectionTransformerLayer,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import MoETransformerLayer, TransformerLayer
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.test_transformer_layer import (
    _make_mhc_config,
    _make_mhc_layer_spec,
)

MOE = dict(num_moe_experts=4, moe_ffn_hidden_size=128, moe_router_topk=2, moe_grouped_gemm=False)


def _gpt_model():
    config = TransformerConfig(
        num_layers=2, hidden_size=64, num_attention_heads=4, use_cpu_initialization=True
    )
    spec = get_gpt_layer_with_transformer_engine_spec()
    return GPTModel(config, spec, vocab_size=100, max_sequence_length=4)


def _hybrid_model(pattern="M*-", **config_kwargs):
    config = TransformerConfig(
        num_layers=len(pattern),
        hidden_size=256,
        num_attention_heads=4,
        use_cpu_initialization=True,
        **config_kwargs,
    )
    return HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=100,
        max_sequence_length=4,
        hybrid_layer_pattern=pattern,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )


def _hyper_connection_layer():
    config = _make_mhc_config(hidden_size=64, num_streams=4)
    return HyperConnectionTransformerLayer(config, _make_mhc_layer_spec().submodules)


def _first(model, layer_type):
    return next(m for m in model.modules() if type(m) is layer_type)


# name -> (model builder, the module that owns the manager, the scope it owns it under)
CASES = {
    "gpt_model": (_gpt_model, lambda model: model, InferenceCudaGraphScope.block),
    "hybrid_model": (_hybrid_model, lambda model: model, InferenceCudaGraphScope.block),
    "transformer_layer": (
        _gpt_model,
        lambda model: _first(model, TransformerLayer),
        InferenceCudaGraphScope.layer,
    ),
    "moe_transformer_layer": (
        lambda: _hybrid_model("*E", **MOE),
        lambda model: _first(model, MoETransformerLayer),
        InferenceCudaGraphScope.layer,
    ),
    "hyper_connection_transformer_layer": (
        _hyper_connection_layer,
        lambda layer: layer,
        InferenceCudaGraphScope.layer,
    ),
    "mamba_layer": (
        _hybrid_model,
        lambda model: _first(model, MambaLayer),
        InferenceCudaGraphScope.layer,
    ),
}


class TestForwardOnlyManagers:
    def setup_method(self, method):
        initialize_rng_tracker(use_te_rng_tracker=True, force_reset=True)
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.original_save = torch.autograd.function.FunctionCtx.save_for_backward

    def teardown_method(self, method):
        _CudagraphGlobalRecord._disable_saved_tensors_observer()
        CudaGraphManager.global_mempool = None
        Utils.destroy_model_parallel()
        assert torch.autograd.function.FunctionCtx.save_for_backward is self.original_save

    def _graphable(self, case):
        build, owner, scope = CASES[case]
        module = owner(build())
        module.config.cuda_graph_impl = "local"
        module.config.inference_cuda_graph_scope = scope
        assert not hasattr(module, "cudagraph_manager")
        return module

    @pytest.mark.parametrize("case", CASES)
    def test_forward_only_manager_installs_no_observer(self, case):
        module = self._graphable(case)

        module.create_mcore_cudagraph_manager(module.config, need_backward=False)

        assert module.cudagraph_manager.need_backward is False
        assert torch.autograd.function.FunctionCtx.save_for_backward is self.original_save

    @pytest.mark.parametrize("case", CASES)
    def test_default_manager_installs_the_observer(self, case):
        module = self._graphable(case)

        module.create_mcore_cudagraph_manager(module.config)

        assert module.cudagraph_manager.need_backward is True
        assert torch.autograd.function.FunctionCtx.save_for_backward is not self.original_save

    def test_partial_moe_scopes_refuse_forward_only(self):
        layer = self._graphable("moe_transformer_layer")
        layer.config.cuda_graph_modules = [CudaGraphModule.moe_router]

        with pytest.raises(NotImplementedError, match="need_backward=False"):
            layer.create_mcore_cudagraph_manager(layer.config, need_backward=False)
