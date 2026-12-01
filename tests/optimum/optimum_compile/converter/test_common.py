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

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_rbln.config import build_optimum_rbln_config
from vllm_rbln.utils.optimum.converter import common
from vllm_rbln.utils.optimum.converter.common import (
    apply_user_prefill_chunk_size,
    get_user_max_num_batched_tokens,
    is_chunked_prefill_arch,
    store_image_prefill_chunk_size,
    update_hybrid_prefix_caching,
    update_max_num_batched_tokens,
)
from vllm_rbln.utils.optimum.converter.params import RBLNParams

# Architectures picked from the RBLN registry model sets.
DECODER_ARCH = "LlamaForCausalLM"
ENC_DEC_ARCH = "WhisperForConditionalGeneration"
POOLING_ARCH = "BertModel"


def _vllm_config(
    *,
    arch: str,
    max_model_len: int = 8192,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 0,
    max_source_positions: int | None = None,
    additional_config: dict | None = None,
) -> SimpleNamespace:
    hf_config = SimpleNamespace(architectures=[arch])
    if max_source_positions is not None:
        hf_config.max_source_positions = max_source_positions
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, max_model_len=max_model_len),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        additional_config=build_optimum_rbln_config(additional_config),
    )


class TestIsChunkedPrefillArch:
    def test_decoder_is_chunked(self):
        assert is_chunked_prefill_arch(SimpleNamespace(architectures=[DECODER_ARCH]))

    def test_enc_dec_is_not_chunked(self):
        assert not is_chunked_prefill_arch(
            SimpleNamespace(architectures=[ENC_DEC_ARCH])
        )

    def test_pooling_is_not_chunked(self):
        assert not is_chunked_prefill_arch(
            SimpleNamespace(architectures=[POOLING_ARCH])
        )


class TestGetUserMaxNumBatchedTokens:
    def test_none_when_no_additional_config(self):
        cfg = _vllm_config(arch=DECODER_ARCH, additional_config=None)
        assert get_user_max_num_batched_tokens(cfg) is None

    def test_none_when_unset(self):
        cfg = _vllm_config(arch=DECODER_ARCH, additional_config={})
        assert get_user_max_num_batched_tokens(cfg) is None

    def test_returns_stashed_value(self):
        cfg = _vllm_config(
            arch=DECODER_ARCH,
            additional_config={"user_max_num_batched_tokens": 512},
        )
        assert get_user_max_num_batched_tokens(cfg) == 512


class TestUpdateMaxNumBatchedTokens:
    def test_decoder_uses_prefill_chunk_size(self):
        cfg = _vllm_config(arch=DECODER_ARCH, max_num_seqs=4)
        params = RBLNParams(prefill_chunk_size=256)
        update_max_num_batched_tokens(cfg, params)
        assert cfg.scheduler_config.max_num_batched_tokens == 256

    def test_decoder_chunk_smaller_than_batch_ok(self):
        # The scheduler's per-step budget is decoupled from max_num_batched_tokens,
        # so a prefill chunk smaller than max_num_seqs no longer throttles decode.
        cfg = _vllm_config(arch=DECODER_ARCH, max_num_seqs=512)
        params = RBLNParams(prefill_chunk_size=128)
        update_max_num_batched_tokens(cfg, params)
        assert cfg.scheduler_config.max_num_batched_tokens == 128

    def test_pooling_uses_full_prefill_budget(self):
        cfg = _vllm_config(arch=POOLING_ARCH, max_model_len=8192, max_num_seqs=4)
        params = RBLNParams(prefill_chunk_size=128)
        update_max_num_batched_tokens(cfg, params)
        # prefill_chunk_size is ignored; budget fits a full prefill.
        assert cfg.scheduler_config.max_num_batched_tokens == 8192

    def test_enc_dec_layers_source_positions(self):
        cfg = _vllm_config(
            arch=ENC_DEC_ARCH,
            max_model_len=448,
            max_num_seqs=4,
            max_source_positions=1500,
        )
        params = RBLNParams(prefill_chunk_size=128)
        update_max_num_batched_tokens(cfg, params)
        assert cfg.scheduler_config.max_num_batched_tokens == 1500


class TestApplyUserPrefillChunkSize:
    def test_noop_for_pooling(self):
        cfg = _vllm_config(
            arch=POOLING_ARCH,
            additional_config={"user_max_num_batched_tokens": 512},
        )
        params = RBLNParams(prefill_chunk_size=128)
        apply_user_prefill_chunk_size(cfg, params, precompiled=False)
        assert params.prefill_chunk_size == 128

    def test_noop_when_user_unset(self):
        cfg = _vllm_config(arch=DECODER_ARCH, additional_config={})
        params = RBLNParams(prefill_chunk_size=128)
        apply_user_prefill_chunk_size(cfg, params, precompiled=False)
        assert params.prefill_chunk_size == 128

    def test_compile_path_folds_user_value(self):
        cfg = _vllm_config(
            arch=DECODER_ARCH,
            additional_config={"user_max_num_batched_tokens": 512},
        )
        params = RBLNParams(prefill_chunk_size=128)
        apply_user_prefill_chunk_size(cfg, params, precompiled=False)
        assert params.prefill_chunk_size == 512

    def test_compile_path_conflict_with_rbln_override(self):
        cfg = _vllm_config(
            arch=DECODER_ARCH,
            additional_config={"user_max_num_batched_tokens": 512},
        )
        params = RBLNParams(prefill_chunk_size=256)
        with pytest.raises(ValueError, match="Conflicting prefill chunk size"):
            apply_user_prefill_chunk_size(
                cfg, params, precompiled=False, override_prefill_chunk_size=256
            )

    def test_precompiled_conflict_raises(self):
        cfg = _vllm_config(
            arch=DECODER_ARCH,
            additional_config={"user_max_num_batched_tokens": 512},
        )
        params = RBLNParams(prefill_chunk_size=128)
        with pytest.raises(ValueError, match="conflicts with the compiled"):
            apply_user_prefill_chunk_size(cfg, params, precompiled=True)

    def test_precompiled_match_ok(self):
        cfg = _vllm_config(
            arch=DECODER_ARCH,
            additional_config={"user_max_num_batched_tokens": 128},
        )
        params = RBLNParams(prefill_chunk_size=128)
        apply_user_prefill_chunk_size(cfg, params, precompiled=True)
        assert params.prefill_chunk_size == 128


class TestStoreImagePrefillChunkSize:
    def test_stores_buckets(self):
        cfg = _vllm_config(arch=DECODER_ARCH, additional_config={})
        store_image_prefill_chunk_size(cfg, [1152, 640, 384])
        assert cfg.additional_config.image_prefill_chunk_size == [1152, 640, 384]

    def test_noop_when_none(self):
        cfg = _vllm_config(arch=DECODER_ARCH, additional_config={})
        store_image_prefill_chunk_size(cfg, None)
        assert cfg.additional_config.image_prefill_chunk_size is None


class TestUpdateHybridPrefixCaching:
    MAX_MODEL_LEN = 65536

    def _vllm_config(self, *, is_hybrid=True, enable_prefix_caching=True):
        """A model's config after vLLM's MambaModelConfig: with prefix caching
        it switched a hybrid model to the per-block 'align' mamba cache mode."""
        return SimpleNamespace(
            model_config=SimpleNamespace(
                is_hybrid=is_hybrid, max_model_len=self.MAX_MODEL_LEN
            ),
            cache_config=SimpleNamespace(
                enable_prefix_caching=enable_prefix_caching,
                user_specified_mamba_block_size=False,
                mamba_block_size=128 if enable_prefix_caching else self.MAX_MODEL_LEN,
                mamba_cache_mode="align" if enable_prefix_caching else "none",
            ),
            additional_config=build_optimum_rbln_config(None),
        )

    def test_snapshot_slots_keep_prefix_caching(self):
        vllm_config = self._vllm_config()

        with patch.object(common, "logger") as logger:
            update_hybrid_prefix_caching(vllm_config, linear_state_snapshot_slots=8)

        cache_config = vllm_config.cache_config
        assert cache_config.enable_prefix_caching
        assert cache_config.mamba_cache_mode == "none"
        assert cache_config.mamba_block_size == self.MAX_MODEL_LEN
        assert vllm_config.additional_config.linear_state_snapshot_slots == 8
        # Operators read this line against vLLM's earlier 'align' warning.
        logger.info.assert_called_once()
        message = logger.info.call_args.args[0] % logger.info.call_args.args[1:]
        assert message.startswith("Qwen3.5 snapshot prefix caching: K=8 slots,")
        assert "mamba_cache_mode reset to none" in message
        logger.warning.assert_not_called()

    def test_no_snapshot_slots_disables_prefix_caching_with_a_warning(self):
        vllm_config = self._vllm_config()

        with patch.object(common, "logger") as logger:
            update_hybrid_prefix_caching(vllm_config, linear_state_snapshot_slots=0)

        cache_config = vllm_config.cache_config
        assert not cache_config.enable_prefix_caching
        assert cache_config.mamba_cache_mode == "none"
        assert cache_config.mamba_block_size == self.MAX_MODEL_LEN
        assert vllm_config.additional_config.linear_state_snapshot_slots == 0
        logger.warning.assert_called_once()
        logger.info.assert_not_called()

    def test_prefix_caching_off_publishes_no_slots(self):
        vllm_config = self._vllm_config(enable_prefix_caching=False)

        update_hybrid_prefix_caching(vllm_config, linear_state_snapshot_slots=8)

        assert not vllm_config.cache_config.enable_prefix_caching
        assert vllm_config.additional_config.linear_state_snapshot_slots == 0

    def test_a_user_specified_mamba_block_size_is_kept(self):
        vllm_config = self._vllm_config()
        vllm_config.cache_config.user_specified_mamba_block_size = True

        update_hybrid_prefix_caching(vllm_config, linear_state_snapshot_slots=8)

        assert vllm_config.cache_config.mamba_block_size == 128

    def test_a_non_hybrid_model_is_left_alone(self):
        vllm_config = self._vllm_config(is_hybrid=False)
        vllm_config.additional_config.linear_state_snapshot_slots = 8

        update_hybrid_prefix_caching(vllm_config, linear_state_snapshot_slots=8)

        assert vllm_config.cache_config.enable_prefix_caching
        assert vllm_config.cache_config.mamba_cache_mode == "align"
        assert vllm_config.additional_config.linear_state_snapshot_slots == 0
