# Copyright 2025 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The optimum-rbln model path's half of the platform hooks."""

import contextlib
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def patch_upstream() -> None:
    pass


def check_and_update(vllm_config: "VllmConfig") -> None:
    from vllm_rbln.config import build_optimum_rbln_config
    from vllm_rbln.utils.optimum.converter import sync_vllm_and_optimum
    from vllm_rbln.utils.optimum.predicates import forces_fp32_dtype
    from vllm_rbln.utils.optimum.registry import is_pooling_arch

    # Everything below, and the sync at the end, reads additional_config as an
    # OptimumRBLNConfig. The sync also writes its derived fields back.
    vllm_config.additional_config = build_optimum_rbln_config(
        vllm_config.additional_config
    )

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config

    if model_config.multimodal_config is not None:
        # Optimum visual graphs expect pixels normalized by the CPU processor.
        model_config.multimodal_config.mm_device_do_normalize = False

    if forces_fp32_dtype(model_config):
        model_config.dtype = torch.float32

    if parallel_config.worker_cls == "auto":
        parallel_config.worker_cls = (
            "vllm_rbln.v1.worker.optimum_worker.RBLNOptimumWorker"
        )
    scheduler_config.scheduler_cls = (
        "vllm_rbln.v1.core.optimum_scheduler.RBLNOptimumScheduler"
    )
    # Optimum model runner doesn't support async scheduling.
    if scheduler_config.async_scheduling:
        logger.warning(
            "Disabling asynchronous scheduling: the optimum model runner "
            "does not support it. Running synchronously. Set "
            "--model-impl vllm to use the runner that does."
        )
    scheduler_config.async_scheduling = False

    assert parallel_config.tensor_parallel_size == 1, (
        "Cannot set tensor_parallel_size on the optimum model path. "
        "Use --rbln-num-devices-per-local-rank to compile the model with RSD, "
        "or set --model-impl vllm."
    )
    assert parallel_config.pipeline_parallel_size == 1, (
        "Pipeline parallelism is not supported on the optimum model path. "
        "Set --model-impl vllm to use it."
    )
    assert vllm_config.speculative_config is None, (
        "Speculative decoding is not supported on the optimum model path. "
        "Set --model-impl vllm to use it."
    )
    # T5EncoderModel is encoder-only but inherits T5Config which has
    # is_encoder_decoder=True. This causes vllm to route inputs
    # through the enc-dec path, prepending decoder_start_token_id and
    # breaking CLS pooling. Set it to False for pooling models.
    # ModelConfig.is_encoder_decoder is a @cached_property that's
    # already evaluated by this point, so invalidate the cache too.
    hf_config = model_config.hf_config
    if is_pooling_arch(hf_config) and getattr(hf_config, "is_encoder_decoder", False):
        hf_config.is_encoder_decoder = False
        with contextlib.suppress(KeyError):
            del model_config.__dict__["is_encoder_decoder"]

    disable_unsupported_prefix_caching(vllm_config)
    sync_vllm_and_optimum(vllm_config)
    place_data_parallel_ranks(vllm_config)


def place_data_parallel_ranks(vllm_config: "VllmConfig") -> None:
    """Size each local data parallel rank's share of the NPUs for its worker.

    Every rank is handed the same `optimum_overrides`, so the worker narrows the
    device-control variable to its own NPUs and the ids in the overrides become
    offsets inside them. Sized here because vLLM resets an independent rank's
    parallel config to a single rank before its worker starts.
    """
    parallel_config = vllm_config.parallel_config
    if parallel_config.data_parallel_size == 1:
        return
    rbln_config = vllm_config.additional_config
    if rbln_config.data_parallel_ranks_placed:
        return

    from vllm_rbln.utils.optimum.converter.params import load_compiled_rbln_config
    from vllm_rbln.utils.optimum.paths import is_compiled_dir
    from vllm_rbln.v1.worker.utils import get_rbln_owned_card_indices

    if not is_compiled_dir(vllm_config.model_config.model):
        raise ValueError(
            "Each data parallel rank would compile this model, and ranks that share "
            "a cache root would save it to the same path. Serve it once with a "
            "single rank, or compile it with optimum-rbln, and serve the compiled "
            "model with data parallelism."
        )
    num_devices = max(
        _most_devices(load_compiled_rbln_config(vllm_config)),
        _highest_device_id(rbln_config.optimum_overrides) + 1,
    )
    if num_devices > 1 and parallel_config.assigned_physical_gpu_ids is not None:
        raise ValueError(
            "--device-ids names one NPU per data parallel rank, and a rank of this "
            f"model needs {num_devices}. Narrow RBLN_VISIBLE_DEVICES instead."
        )
    local_ranks = parallel_config.data_parallel_size_local
    available = len(get_rbln_owned_card_indices())
    if local_ranks * num_devices > available:
        raise ValueError(
            f"{local_ranks} local data parallel ranks of {num_devices} NPU(s) each "
            f"need {local_ranks * num_devices} NPUs; this process sees {available}."
        )
    rbln_config.data_parallel_size_local = local_ranks
    rbln_config.num_devices_per_dp_rank = num_devices
    rbln_config.data_parallel_ranks_placed = True


def _most_devices(compiled_rbln_config: dict) -> int:
    """The most NPUs any submodule of a compiled `rbln_config.json` runs on."""
    counts = [compiled_rbln_config.get("num_devices") or 1]
    counts += [
        entry.get("num_devices") or 1
        for entry in compiled_rbln_config.get("_compile_cfgs") or []
    ]
    counts += [
        _most_devices(sub)
        for sub in compiled_rbln_config.values()
        if isinstance(sub, dict)
    ]
    return max(counts)


def _highest_device_id(overrides: dict) -> int:
    """The highest NPU id a `device` entry names anywhere in the overrides, or -1."""
    device = overrides.get("device")
    ids = device if isinstance(device, list) else [] if device is None else [device]
    nested = [
        _highest_device_id(sub) for sub in overrides.values() if isinstance(sub, dict)
    ]
    return max([-1, *ids, *nested])


def _disable_prefix_caching(vllm_config: "VllmConfig", reason: str) -> None:
    """Disable prefix caching with warning message."""
    logger.warning(
        "Prefix caching is not available for %s. It has been automatically disabled.",
        reason,
    )
    vllm_config.cache_config.enable_prefix_caching = False


def _uses_sliding_window(hf_config) -> bool:
    """Whether any layer uses sliding-window attention. Reads the text
    sub-config (multimodal composites nest it), honors a
    ``use_sliding_window=False`` opt-out, and treats a sliding ``layer_types``
    entry as sliding. Errs toward True (disabling prefix caching is safe).
    """
    config = (
        hf_config.get_text_config()
        if hasattr(hf_config, "get_text_config")
        else hf_config
    )
    # use_sliding_window is a Qwen2-only opt-out flag; models without it
    # (Gemma/Mistral) are judged by sliding_window/layer_types, so default
    # to True (no opt-out) to avoid short-circuiting their detection.
    if not getattr(config, "use_sliding_window", True):
        return False
    if getattr(config, "sliding_window", None) is not None:
        return True
    layer_types = getattr(config, "layer_types", None) or []
    return any("sliding" in str(layer_type).lower() for layer_type in layer_types)


def disable_unsupported_prefix_caching(vllm_config: "VllmConfig") -> None:
    from vllm_rbln.utils.optimum.predicates import (
        is_qwen3_embedding,
        is_qwen3_reranker,
    )
    from vllm_rbln.utils.optimum.registry import (
        is_enc_dec_arch,
        is_pooling_arch,
    )

    if not vllm_config.cache_config.enable_prefix_caching:
        return
    # An EC producer runs only the (vision) encoder and never executes the
    # LLM, so it holds no KV cache. Prefix caching there is a no-op and its
    # KV-cache manager is only a placeholder, so disable it explicitly.
    ec = getattr(vllm_config, "ec_transfer_config", None)
    if ec is not None and ec.is_ec_producer and not ec.is_ec_consumer:
        _disable_prefix_caching(vllm_config, "EC producer (encoder-only)")
        return

    model_config = vllm_config.model_config
    hf_config = model_config.hf_config

    # Prefix caching is supported only for decoder-only models for now.
    if is_qwen3_embedding(model_config) or is_qwen3_reranker(model_config):
        _disable_prefix_caching(vllm_config, "Qwen3 pooling models")
    elif is_enc_dec_arch(hf_config):
        _disable_prefix_caching(vllm_config, "encoder-decoder models")
    elif is_pooling_arch(hf_config):
        _disable_prefix_caching(vllm_config, "pooling models")
    elif _uses_sliding_window(hf_config):
        _disable_prefix_caching(vllm_config, "sliding window models")
    elif (getattr(hf_config, "quantization_config", None) or {}).get("kv_cache_scheme"):
        _disable_prefix_caching(vllm_config, "quantized KV cache models")
    elif model_config.is_hybrid:
        # Decided by the converter's update_hybrid_prefix_caching once the
        # compiled artifact is known: only one with linear-state snapshot rows
        # keeps prefix caching.
        return
