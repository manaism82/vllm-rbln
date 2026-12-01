# Copyright 2026 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.config import CacheConfig, ModelConfig
from vllm.engine.arg_utils import EngineArgs

from vllm_rbln.platform.optimum_impl import disable_unsupported_prefix_caching

# Hub checkpoints whose quantization_config carries a kv_cache_scheme: a
# "static" string in the fp8 (Quark) format, a dict in compressed-tensors.
QUANTIZED_KV_CACHE = [
    "amd/Llama-3.3-70B-Instruct-FP8-KV",
    "RedHatAI/Meta-Llama-3-8B-Instruct-FP8-KV",
    "novita/DeepSeek-R1-Distill-Llama-70B-w8a8kv8-s888",
]

# W8A8 checkpoints that quantize only the linear layers. Their
# kv_cache_scheme is absent or null.
QUANTIZED_LINEARS_ONLY = [
    "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8",
    "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
    "RedHatAI/Llama-3.3-70B-Instruct-quantized.w8a8",
]

HYBRID = ["Qwen/Qwen3.5-0.8B"]


def _vllm_config(model_id: str) -> SimpleNamespace:
    """The fields the guard reads, around the ModelConfig vLLM would build."""
    return SimpleNamespace(
        model_config=ModelConfig(model_id, trust_remote_code=False),
        cache_config=CacheConfig(enable_prefix_caching=True),
    )


@pytest.mark.parametrize("model_id", QUANTIZED_KV_CACHE)
def test_quantized_kv_cache_disables_prefix_caching(model_id):
    vllm_config = _vllm_config(model_id)
    disable_unsupported_prefix_caching(vllm_config)
    assert vllm_config.cache_config.enable_prefix_caching is False


@pytest.mark.parametrize("model_id", QUANTIZED_LINEARS_ONLY)
def test_quantized_linears_alone_keep_prefix_caching(model_id):
    vllm_config = _vllm_config(model_id)
    disable_unsupported_prefix_caching(vllm_config)
    assert vllm_config.cache_config.enable_prefix_caching is True


@pytest.mark.parametrize("model_id", HYBRID)
def test_hybrid_is_left_to_the_converter(model_id):
    # Only the compiled artifact shows whether it has linear-state snapshot rows.
    vllm_config = _vllm_config(model_id)
    disable_unsupported_prefix_caching(vllm_config)
    assert vllm_config.cache_config.enable_prefix_caching is True


@pytest.mark.parametrize("model_id", HYBRID)
def test_hybrid_with_a_quantized_kv_cache_disables_prefix_caching(model_id):
    # Whatever snapshot rows its artifact has.
    vllm_config = _vllm_config(model_id)
    vllm_config.model_config.hf_config.quantization_config = {
        "kv_cache_scheme": "static"
    }
    disable_unsupported_prefix_caching(vllm_config)
    assert vllm_config.cache_config.enable_prefix_caching is False


@pytest.mark.parametrize("model_id", HYBRID)
def test_hybrid_engine_config_builds_with_prefix_caching_off(model_id):
    # The upstream hybrid verifier runs before the platform hook and derives
    # mamba_block_size for prefix caching on. Disabling it afterwards must leave
    # a config VllmConfig still accepts.
    vllm_config = _hybrid_engine_config(model_id)
    assert vllm_config.cache_config.enable_prefix_caching is False
    assert vllm_config.cache_config.mamba_cache_mode == "none"


def _hybrid_engine_config(model_id, compiled_rbln_config=None):
    with patch(
        "vllm_rbln.utils.optimum.converter.dispatch._resolve_rbln_config",
        return_value=compiled_rbln_config,
    ):
        return EngineArgs(
            model=model_id,
            model_impl="optimum",
            hf_overrides={
                "text_config.num_hidden_layers": 2,
                "vision_config.depth": 1,
            },
            block_size=4096,
            max_model_len=8192,
            max_num_seqs=1,
        ).create_engine_config()


@pytest.mark.parametrize("model_id", HYBRID)
@pytest.mark.parametrize("snapshot_slots", [0, 2])
def test_hybrid_artifact_decides_prefix_caching(model_id, snapshot_slots):
    compiled = {
        "batch_size": 1,
        "max_seq_len": 8192,
        "kvcache_block_size": 4096,
        "kvcache_num_blocks": 3,
        "prefill_chunk_size": 128,
    }
    if snapshot_slots:
        compiled["linear_state_snapshot_slots"] = snapshot_slots

    vllm_config = _hybrid_engine_config(model_id, compiled)

    assert vllm_config.cache_config.enable_prefix_caching is bool(snapshot_slots)
    assert vllm_config.cache_config.mamba_cache_mode == "none"
    assert vllm_config.cache_config.mamba_block_size == 8192
    rbln_config = vllm_config.additional_config
    assert rbln_config.linear_state_snapshot_slots == snapshot_slots
