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
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import torch
from rebel.kv_cache import aligned_tensor
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLVideoPixelInputs,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec

from vllm_rbln.config import OptimumRBLNConfig
from vllm_rbln.v1.core.prefix_cache_manager import LinearStateSnapshot

from .base import (
    LinearStateCaptureError,
    LinearStateRestoreError,
    ModelInputForRBLN,
)
from .qwen2_vl import RBLNOptimumQwen2_5_VLForConditionalGeneration, split_by_grid_thw

logger = init_logger(__name__)


class RBLNOptimumQwen3VLForConditionalGeneration(
    RBLNOptimumQwen2_5_VLForConditionalGeneration
):
    """
    Qwen3-VL reuses Qwen2.5-VL classes with the same implementation.
    However, since Qwen3-VL does not require second_per_grid_ts,
    certain methods are overridden to exclude it from the model inputs.

    Qwen3-VL also emits per-layer deepstack features. `embed_multimodal` packs
    them after each item's embeddings along the hidden axis, so the cache and
    the window cut carry them unchanged; `embed_input_ids` strips them and
    `_pack_deepstack` lays them out for the graph.
    """

    def _video_rope_kwargs(
        self, video_features: list[MultiModalFeatureSpec]
    ) -> dict[str, torch.Tensor]:
        # Qwen3-VL's get_rope_index takes no second_per_grid_ts.
        return {}

    def _create_video_pixel_inputs(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.Tensor,
        second_per_grid_ts: torch.Tensor | None = None,
    ):
        return Qwen2_5_VLVideoPixelInputs(
            type="pixel_values_videos",
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
        )

    def _process_image_input(self, image_input) -> list[torch.Tensor]:
        if image_input is None or image_input.get("type") != "pixel_values":
            return []
        grid_thw = image_input["image_grid_thw"]
        embeds, deepstack = self.model.visual(
            image_input["pixel_values"], grid_thw=grid_thw
        )
        return split_by_grid_thw(torch.cat([embeds, *deepstack], dim=-1), grid_thw)

    def _process_video_input(self, video_input) -> list[torch.Tensor]:
        if video_input is None or video_input.get("type") != "pixel_values_videos":
            return []
        grid_thw = video_input["video_grid_thw"]
        embeds, deepstack = self.model.visual(
            video_input["pixel_values_videos"], grid_thw=grid_thw
        )
        return split_by_grid_thw(torch.cat([embeds, *deepstack], dim=-1), grid_thw)

    def _num_deepstack_layers(self) -> int:
        return len(self.model.config.vision_config.deepstack_visual_indexes)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: Any = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scatter each item's leading hidden block; the deepstack blocks go
        through _pack_deepstack."""
        if multimodal_embeddings:
            hidden = multimodal_embeddings[0].shape[-1] // (
                1 + self._num_deepstack_layers()
            )
            multimodal_embeddings = [e[:, :hidden] for e in multimodal_embeddings]
        return super().embed_input_ids(
            input_ids, multimodal_embeddings, is_multimodal=is_multimodal
        )

    def build_prefill_forward_inputs(
        self, model_input: ModelInputForRBLN
    ) -> ModelInputForRBLN:
        model_input = super().build_prefill_forward_inputs(model_input)
        visual_pos_mask, deepstack_embeds = self._pack_deepstack(model_input)
        return replace(
            model_input,
            visual_pos_mask=visual_pos_mask,
            deepstack_embeds=deepstack_embeds,
        )

    def _pack_deepstack(
        self, model_input: ModelInputForRBLN
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The graph's deepstack inputs: the [1, seq] multimodal mask and a
        [num_layers, seq, hidden] tensor with each item's layers at its
        positions."""
        mm_embeds, mask = model_input.mm_embeds, model_input.is_mm_embed
        if not mm_embeds:
            return None, None
        assert mask is not None
        num_layers = self._num_deepstack_layers()
        packed = torch.cat(mm_embeds)
        hidden = packed.shape[-1] // (1 + num_layers)
        # [N, L * hidden] -> [L, N, hidden]
        deepstack = packed[:, hidden:].reshape(-1, num_layers, hidden).transpose(0, 1)
        out = torch.zeros(num_layers, mask.shape[-1], hidden, dtype=self.dtype)
        out[:, mask[0]] = deepstack.to(self.dtype)
        return mask, out

    def forward(self, model_input: ModelInputForRBLN, **kwargs) -> torch.Tensor:
        """Prefill forward that feeds visual_pos_mask + deepstack to the prefill
        decoder; decode is unchanged (delegated to the base)."""
        if not model_input.is_prompt:
            return super().forward(model_input, **kwargs)

        prefill_kwargs = {
            "inputs_embeds": model_input.inputs_embeds,
            "position_embed": model_input.position_embed,
            "block_tables": model_input.block_tables,
            "cache_position": model_input.input_positions,
        }
        if model_input.visual_pos_mask is not None:
            prefill_kwargs["visual_pos_mask"] = model_input.visual_pos_mask
        if model_input.deepstack_embeds is not None:
            prefill_kwargs["deepstack_embeds"] = model_input.deepstack_embeds
        return self.model.prefill_decoder(**prefill_kwargs).logits


class RBLNOptimumQwen3VLMoeForConditionalGeneration(
    RBLNOptimumQwen3VLForConditionalGeneration
):
    """
    Qwen3-VL MoE model shares the same input structure as Qwen3-VL,
    so it inherits from RBLNOptimumQwen3VLForConditionalGeneration without changes.
    """

    pass


class _KVHostLayout(NamedTuple):
    """Where rebel's per-layer KV API puts token t of block b on device slice s
    in a host buffer: byte ``slice_starts[s] + b * block_stride + t * row_bytes``.
    """

    slice_starts: tuple[int, ...]
    block_stride: int
    row_bytes: int
    num_blocks: int
    block_size: int


class RBLNOptimumQwen3_5ForConditionalGeneration(
    RBLNOptimumQwen2_5_VLForConditionalGeneration
):
    """
    Vision-language Qwen3.5 for RBLN.

    Qwen3.5 is a hybrid text backbone (GatedDeltaNet linear_attention layers + gated
    full_attention layers). Its vision encoder returns the merged image embeddings (a
    single tensor). It inherits the multimodal prefill path from Qwen2.5-VL.

    State rows: rows [0, batch_size) are the cache slots, and a prefill writes its
    own (``batch_idx``) while decode row i reads and writes row i (decode_layout),
    so the runner's CR13 batch sort only reorders the running list. Snapshot slot
    s is row batch_size + s, which only a prefill naming it reads or writes.
    """

    # The encoder runs one bucketed call per image or frame, and its patch
    # embedding gives an image the same bits alone as among others.
    encode_mm_items_one_at_a_time = True

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__(vllm_config=vllm_config)
        # Host side of each linear-state snapshot slot (its state stays in the
        # device row): slot -> (the capture it holds, {full-attention KV name:
        # [device slices, boundary tokens x head_dim bytes]}).
        self._snapshot_kv: dict[
            int, tuple[LinearStateSnapshot, dict[str, torch.Tensor]]
        ] = {}
        self._kv_mirrors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._kv_layout: _KVHostLayout | None = None
        rbln_config: OptimumRBLNConfig = vllm_config.additional_config
        if rbln_config.linear_state_snapshot_slots > 0:
            self._kv_mirrors, self._kv_layout = self._alloc_kv_mirrors()

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: Any = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The mixin's result, without concatenating the items and scattering
        them over the whole prompt: each item is copied into its rows. Items
        fill the mask's positions in order, as masked_scatter does, so a video
        split by timestamp tokens or an item the window cut lands the same."""
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return super().embed_input_ids(
                input_ids, multimodal_embeddings, is_multimodal=is_multimodal
            )
        if is_multimodal is None:
            is_multimodal = input_ids == self._image_token_id()
        inputs_embeds = self._embed_text_tokens(input_ids, is_multimodal)
        positions = is_multimodal.nonzero(as_tuple=True)
        self._assert_mm_tokens_match(
            len(positions[0]), sum(len(e) for e in multimodal_embeddings)
        )
        start = 0
        for embeds in multimodal_embeddings:
            rows = tuple(p[start : start + len(embeds)] for p in positions)
            inputs_embeds[rows] = embeds.to(inputs_embeds.dtype)
            start += len(embeds)
        return inputs_embeds

    def _alloc_kv_mirrors(
        self,
    ) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], _KVHostLayout]:
        """Host staging buffers for rebel's per-layer KV API, one per
        full-attention KV tensor (``name -> (buffer, its bytes)``), and where
        the API puts a block's tokens in them.

        get/set_kv_cache_for_layer move tokens ``[offset, offset + size)`` of one
        block, on every device slice, between the device and a host buffer as
        large as the whole layer. Where they land is not documented: rebel
        0.12.0 on RBLN-CR13 starts slice s of block b at (b + s) slice lengths,
        so blocks overlap. The first tensor's reads are therefore traced into a
        buffer filled with two different sentinels, the layout must be affine in
        the block and the token, and its writes must land where it reads.
        Buffers are not shared between tensors because rebel is not known to be
        done with one when set_kv_cache_for_layer returns.
        """
        runtime = self.get_prefill_decoder().runtime
        metas = [
            meta
            for meta in self.model.rbln_config.cache_metas
            if meta.layer_type == "full_attention"
        ]
        probe = metas[0]
        nbytes = runtime.get_kv_cache_size_for_layer(probe.name)
        for meta in metas:
            if (meta.shape, meta.dtype) != (probe.shape, probe.dtype) or (
                runtime.get_kv_cache_size_for_layer(meta.name) != nbytes
            ):
                raise RuntimeError(
                    f"Full-attention KV tensors {probe.name} and {meta.name} "
                    "differ in shape, dtype or host size."
                )
        mirrors = {}
        for meta in metas:
            buffer = aligned_tensor(nbytes // 2, dtype=np.float16)
            mirrors[meta.name] = (buffer, buffer.view(torch.uint8))

        _, _, block_size, head_dim = probe.shape
        # The metas of an auto-sized artifact keep num_full_blocks, not the
        # blocks the runtime allocated.
        num_blocks = self.model.rbln_config.kvcache_num_blocks
        dtype = getattr(torch, probe.dtype)
        row_bytes = head_dim * dtype.itemsize
        chunk = self.model.rbln_config.prefill_chunk_size
        buffer, raw = mirrors[probe.name]
        run = chunk * row_bytes

        def slice_starts(block: int, offset: int) -> list[int]:
            written = torch.zeros_like(raw, dtype=torch.bool)
            for sentinel in (0x00, 0xFF):
                raw.fill_(sentinel)
                runtime.get_kv_cache_for_layer(
                    probe.name, block, offset, chunk, buffer
                )
                written |= raw != sentinel
            runs = written.nonzero().flatten()
            if len(runs) == 0 or len(runs) % run:
                raise RuntimeError(
                    f"Cannot trace the host KV layout of {probe.name}: reading "
                    f"{chunk} tokens of block {block} wrote {len(runs)} bytes."
                )
            runs = runs.view(-1, run)
            if not bool((runs[:, -1] - runs[:, 0] == run - 1).all()):
                raise RuntimeError(
                    f"Cannot trace the host KV layout of {probe.name}: a device "
                    f"slice of block {block} is not contiguous on the host."
                )
            return runs[:, 0].tolist()

        starts = slice_starts(0, 0)
        stride = slice_starts(1, 0)[0] - starts[0] if num_blocks > 1 else 0
        layout = _KVHostLayout(
            tuple(starts), stride, row_bytes, num_blocks, block_size
        )

        def host_runs(block: int, offset: int) -> list[slice]:
            first = block * stride + offset * row_bytes
            return [slice(first + start, first + start + run) for start in starts]

        probes = [(b, 0) for b in (0, 1, num_blocks - 1) if b < num_blocks]
        if 2 * chunk <= block_size:
            probes.append((0, chunk))
        for block, offset in probes:
            expected = [r.start for r in host_runs(block, offset)]
            if slice_starts(block, offset) != expected:
                raise RuntimeError(
                    f"Cannot trace the host KV layout of {probe.name}: block "
                    f"{block}, offset {offset} is not at {expected}."
                )
        # set must write where get reads. Each probe's tokens are swapped for
        # finite values that differ from token to token, read back into another
        # tensor's buffer (rebel may still read the one set was given) and put
        # back. Between a set and the next write to its buffer lies a get.
        pattern = torch.arange(len(starts) * run // dtype.itemsize) % 251
        pattern = pattern.to(dtype).view(torch.uint8).view(len(starts), run)
        check, check_raw = mirrors[metas[-1].name]
        for block, offset in probes:
            runs = host_runs(block, offset)
            runtime.get_kv_cache_for_layer(probe.name, block, offset, chunk, buffer)
            held = torch.stack([raw[r] for r in runs])
            for r, data in zip(runs, pattern):
                raw[r].copy_(data)
            runtime.set_kv_cache_for_layer(probe.name, block, offset, chunk, buffer)
            check_raw.fill_(0xFF)
            runtime.get_kv_cache_for_layer(probe.name, block, offset, chunk, check)
            read_back = torch.stack([check_raw[r] for r in runs])
            for r, data in zip(runs, held):
                raw[r].copy_(data)
            runtime.set_kv_cache_for_layer(probe.name, block, offset, chunk, buffer)
            if not torch.equal(read_back, pattern):
                raise RuntimeError(
                    f"Cannot trace the host KV layout of {probe.name}: "
                    f"set_kv_cache_for_layer does not write block {block}, "
                    f"offset {offset} where get_kv_cache_for_layer reads it."
                )
        return mirrors, layout

    def _snapshot_kv_runs(self, block: int, size: int) -> list[slice]:
        """The host bytes of tokens ``[0, size)`` of ``block``, one run per
        device slice. rebel's per-layer KV API bounds neither: an out-of-range
        one moves memory past the buffers, and a rejected call disables the
        runtime's KV API until restart."""
        layout = self._kv_layout
        assert layout is not None
        chunk = self.model.rbln_config.prefill_chunk_size
        if not (
            0 <= block < layout.num_blocks
            and 0 < size <= layout.block_size
            and size % chunk == 0
        ):
            raise ValueError(
                f"Snapshot KV: block {block} must be in [0, {layout.num_blocks}) "
                f"and size {size} a multiple of {chunk} in (0, {layout.block_size}]."
            )
        first = block * layout.block_stride
        return [
            slice(first + start, first + start + size * layout.row_bytes)
            for start in layout.slice_starts
        ]

    def restore_linear_state_prefix(
        self, snapshot: LinearStateSnapshot, block: int
    ) -> None:
        """Write the snapshot's full-attention KV into ``[0, boundary)`` of
        outer block ``block``; the prefill then resumes from the slot's state
        row (``state_restore_row``).

        The range is checked first, so a ``LinearStateRestoreError`` always
        names a boundary that a full prefill of the same prompt can capture
        again into ``block``."""
        runs = self._snapshot_kv_runs(block, snapshot.boundary)
        held = self._snapshot_kv.get(snapshot.slot)
        if held is None or held[0] != snapshot:
            raise LinearStateRestoreError(
                f"Linear-state snapshot slot {snapshot.slot} holds "
                f"{held[0] if held is not None else 'nothing'}, not {snapshot}."
            )
        runtime = self.get_prefill_decoder().runtime
        for name, (buffer, raw) in self._kv_mirrors.items():
            for run, data in zip(runs, held[1][name]):
                raw[run].copy_(data)
            try:
                runtime.set_kv_cache_for_layer(
                    name, block, 0, snapshot.boundary, buffer
                )
            except RuntimeError as e:
                raise LinearStateRestoreError(
                    f"set_kv_cache_for_layer({name!r}, block={block}, "
                    f"size={snapshot.boundary}) failed: {e}"
                ) from e

    def capture_linear_state_prefix(
        self, snapshot: LinearStateSnapshot, block: int
    ) -> None:
        """Keep the full-attention KV of ``[0, boundary)`` of outer block
        ``block`` for the slot whose state row the prefill just wrote."""
        # The prefill has already replaced the slot's state row, so its old KV
        # is dropped before the copy that may fail.
        self._snapshot_kv.pop(snapshot.slot, None)
        runs = self._snapshot_kv_runs(block, snapshot.boundary)
        runtime = self.get_prefill_decoder().runtime
        kv = {}
        for name, (buffer, raw) in self._kv_mirrors.items():
            try:
                runtime.get_kv_cache_for_layer(
                    name, block, 0, snapshot.boundary, buffer
                )
            except RuntimeError as e:
                raise LinearStateCaptureError(
                    f"get_kv_cache_for_layer({name!r}, block={block}, "
                    f"size={snapshot.boundary}) failed: {e}"
                ) from e
            kv[name] = torch.stack([raw[run] for run in runs])
        self._snapshot_kv[snapshot.slot] = (snapshot, kv)

    def copy_cached_kv_blocks(
        self,
        cached_block_tables: list[int],
        cached_lengths: list[int],
        block_tables: torch.Tensor,
    ) -> None:
        # rebel's copy_kv_cache also copies the GatedDeltaNet state tensors,
        # reading the block id as a state row without a bounds check. A prefix
        # hit on this model is restored from a snapshot and names no outer block.
        if cached_block_tables:
            raise RuntimeError(
                "copy_kv_cache would corrupt the linear-attention state of a "
                f"hybrid model (cached outer blocks {cached_block_tables})."
            )

    def decode_layout(
        self, cache_slot_ids: torch.Tensor, block_tables: torch.Tensor
    ) -> tuple[int, torch.Tensor]:
        # The GatedDeltaNet linear_attention conv/recurrent state is a fixed
        # [max_num_seqs] on-device cache indexed by batch row, so each request
        # is pinned to its scheduler-assigned cache slot for its lifetime.
        return self.decoder_batch_size, cache_slot_ids.to(torch.long)

    def _video_rope_kwargs(
        self, video_features: list[MultiModalFeatureSpec]
    ) -> dict[str, torch.Tensor]:
        return {}

    def _create_video_pixel_inputs(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.Tensor,
        second_per_grid_ts: torch.Tensor | None = None,
    ):
        return Qwen2_5_VLVideoPixelInputs(
            type="pixel_values_videos",
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
        )

    def forward(self, model_input: ModelInputForRBLN, **kwargs) -> torch.Tensor:
        """Prefill writes one state row, named by ``batch_idx``, and reads or
        writes the snapshot rows its restore and captures name; decode arrives
        laid out by row (see decode_layout)."""
        if model_input.is_prompt:
            assert model_input.cache_slot_ids is not None
            prefill_kwargs: dict[str, Any] = {}
            restore = model_input.linear_state_restore
            if restore is not None:
                prefill_kwargs["state_restore_row"] = (
                    self.decoder_batch_size + restore.slot
                )
            if model_input.linear_state_captures:
                prefill_kwargs["state_capture"] = {
                    capture.boundary: self.decoder_batch_size + capture.slot
                    for capture in model_input.linear_state_captures
                }
            return self.model.prefill_decoder(
                inputs_embeds=model_input.inputs_embeds,
                position_embed=model_input.position_embed,
                block_tables=model_input.block_tables,
                cache_position=model_input.input_positions,
                batch_idx=int(model_input.cache_slot_ids[0]),
                **prefill_kwargs,
            ).logits

        self.model.decoder = self.model.decoders[model_input.padded_batch_size]
        return self.model.decoder(
            inputs_embeds=self.model.embed_tokens(model_input.input_tokens),
            cache_position=model_input.input_positions,
            position_embed=model_input.position_embed,
            block_tables=model_input.block_tables,
        ).logits


class RBLNOptimumQwen3_5MoeForConditionalGeneration(
    RBLNOptimumQwen3_5ForConditionalGeneration
):
    """
    Vision-language Qwen3.5-MoE (Qwen3.5/3.6-35B-A3B) for RBLN.

    The sparse MoE blocks are lowered inside the compiled language model, so
    from the serving side it is a plain Qwen3.5: linear-attention state slots
    (decode_layout / batch_idx), mRoPE and the multimodal prefill are shared.
    """

    pass
