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
"""Unit tests for Qwen3.5's linear-attention state slotting.

Qwen3.5's GatedDeltaNet ``linear_attention`` state is a fixed ``[max_num_seqs]``
on-device cache indexed by batch ROW. The scheduler pins each request to a
stable row for its lifetime and ships it as
``ModelInputForRBLN.cache_slot_ids``: prefill writes that row, decode
places the request at ``row == batch_idx``, and the runner gathers the logits
back to running order. No hardware needed.
"""

import types

import pytest
import torch

from optimum.rbln.transformers.cache_utils import CacheMeta
from vllm_rbln.model_executor.models.optimum.base import (
    LinearStateCaptureError,
    LinearStateRestoreError,
)
from vllm_rbln.model_executor.models.optimum.qwen2_vl import (
    RBLNOptimumQwen2_5_VLForConditionalGeneration as Qwen2_5_VL,
)
from vllm_rbln.model_executor.models.optimum.qwen3_vl import (
    RBLNOptimumQwen3_5ForConditionalGeneration as Qwen3_5,
)
from vllm_rbln.v1.core.prefix_cache_manager import LinearStateSnapshot


class TestDecodeLayoutWiring:
    """Exercise the REAL wrapper code (only the model mocked): decode must place
    each running request at its ``batch_idx`` row so it meets its OWN recurrent
    state row, regardless of the running order vLLM hands us. The state cache in
    DRAM is fixed; the INPUT is rearranged to match it, and the runner gathers
    the logits back to running order.
    """

    @staticmethod
    def _bare_qwen3_5(max_batch_size: int) -> Qwen3_5:
        # Uninitialised instance: we only drive the decode-layout methods, which
        # need a few plain attributes (no nn.Module / hardware init).
        obj = Qwen3_5.__new__(Qwen3_5)
        obj.decoder_batch_size = max_batch_size
        # ``dtype`` is a read-only property (-> self.model.rbln_config.dtype); the
        # forward test supplies it via a mocked model instead of setting it here.
        return obj

    def test_decode_layout_pins_the_cache_slots_in_the_full_batch(self):
        # The runner asks the model where each running request sits in the
        # decode batch; Qwen3.5 pins it to its scheduler-assigned cache slot
        # and always runs the full decoder batch.
        obj = self._bare_qwen3_5(max_batch_size=4)

        padded_batch_size, rows = obj.decode_layout(
            torch.tensor([1, 0], dtype=torch.int16),
            torch.tensor([[10], [11]], dtype=torch.int16),
        )

        assert padded_batch_size == 4
        assert rows.dtype == torch.long
        assert rows.tolist() == [1, 0]

    def test_forward_decode_pairs_each_request_with_its_own_row(self):
        # A owns row 0 and B owns row 1, but this step runs them as [B, A].
        # The runner has already placed each request on its own row, so
        # forward must pass the batch through untouched and return the logits
        # as the graph laid them out, by row.
        obj = self._bare_qwen3_5(max_batch_size=2)

        recorded = {}

        def fake_decoder(**kw):
            recorded.update(kw)
            return types.SimpleNamespace(logits=kw["inputs_embeds"][:, 0, :])

        obj.model = types.SimpleNamespace(
            embed_tokens=lambda ids: ids.to(torch.float32).unsqueeze(-1),
            decoders={2: fake_decoder},
            rbln_config=types.SimpleNamespace(dtype=torch.float32),  # -> self.dtype
        )

        model_input = types.SimpleNamespace(
            is_prompt=False,
            running_requests_ids=["B", "A"],  # reversed vs prefill order
            padded_batch_size=2,
            batch_rows=torch.tensor([1, 0]),  # rows of [B, A]
            input_tokens=torch.tensor([[200], [201]]),  # row 0 = A, row 1 = B
            input_positions=torch.tensor([[7], [5]], dtype=torch.int32),
            block_tables=torch.tensor([[11], [10]], dtype=torch.int16),
            position_embed=torch.zeros(2, 2, 1, 1, 1),
            cache_slot_ids=torch.tensor([[0], [1]], dtype=torch.int16),
        )

        logits = obj.forward(model_input)

        # The graph sees the batch BY ROW: row0 == A's row, row1 == B's row.
        assert recorded["inputs_embeds"][0, 0, 0] == 200  # A on row 0
        assert recorded["inputs_embeds"][1, 0, 0] == 201  # B on row 1
        # ...and logits stay BY ROW [A, B] -> [200, 201]; the runner gathers
        # them into running order.
        assert logits[0, 0] == 200
        assert logits[1, 0] == 201

    def test_forward_decode_single_request_pads_other_rows(self):
        # Only B runs (A finished earlier and its row was freed by the
        # scheduler). The batch stays max_num_seqs wide: B on its row (1); the
        # empty row 0 is dummy padding whose output the runner drops. B is
        # unaffected (rows are independent).
        obj = self._bare_qwen3_5(max_batch_size=2)

        recorded = {}

        def fake_decoder(**kw):
            recorded.update(kw)
            return types.SimpleNamespace(logits=kw["inputs_embeds"][:, 0, :])

        obj.model = types.SimpleNamespace(
            embed_tokens=lambda ids: ids.to(torch.float32).unsqueeze(-1),
            decoders={2: fake_decoder},
            rbln_config=types.SimpleNamespace(dtype=torch.float32),
        )

        model_input = types.SimpleNamespace(
            is_prompt=False,
            running_requests_ids=["B"],
            padded_batch_size=2,
            batch_rows=torch.tensor([1]),
            input_tokens=torch.tensor([[0], [201]]),  # row 0 is padding
            input_positions=torch.tensor([[0], [9]], dtype=torch.int32),
            block_tables=torch.tensor([[50], [10]], dtype=torch.int16),
            position_embed=torch.zeros(2, 2, 1, 1, 1),
            cache_slot_ids=torch.tensor([[0], [1]], dtype=torch.int16),
        )
        logits = obj.forward(model_input)

        assert recorded["inputs_embeds"].shape[0] == 2  # still max_num_seqs wide
        assert recorded["inputs_embeds"][1, 0, 0] == 201  # B on its row
        assert recorded["inputs_embeds"][0, 0, 0] == 0  # empty row -> dummy input
        assert logits.shape[0] == 2  # every row comes back, padding included
        assert logits[1, 0] == 201

    def test_forward_prefill_passes_batch_idx(self):
        # Prefill passes the scheduler-assigned row as ``batch_idx`` to the
        # prefill graph (omitting it raises KeyError inside the runtime).
        obj = self._bare_qwen3_5(max_batch_size=2)

        passed = {}

        def fake_prefill(**kw):
            passed.update(kw)
            return types.SimpleNamespace(logits=torch.zeros(1, 1))

        obj.model = types.SimpleNamespace(
            prefill_decoder=fake_prefill,
            rbln_config=types.SimpleNamespace(dtype=torch.float32),
        )

        model_input = types.SimpleNamespace(
            is_prompt=True,
            running_requests_ids=["B"],
            input_tokens=torch.tensor([[1]]),
            input_positions=torch.tensor([[0]], dtype=torch.int32),
            block_tables=torch.tensor([10], dtype=torch.int16),
            inputs_embeds=torch.zeros(1, 1, 1),
            position_embed=torch.zeros(2, 1, 1, 1, 1),
            cache_slot_ids=torch.tensor([1], dtype=torch.int16),
            linear_state_restore=None,
            linear_state_captures=(),
        )
        obj.forward(model_input)

        assert passed["batch_idx"] == 1
        assert "state_restore_row" not in passed
        assert "state_capture" not in passed


# Host row (head_dim elements) of token t of block b on device slice s, for
# num_blocks blocks of `slices` slices of block_size tokens.
HOST_LAYOUTS = {
    "block_major": lambda b, s, t, num_blocks, slices, block_size: (
        (b * slices + s) * block_size + t
    ),
    # rebel 0.12.0 on RBLN-CR13: one slice length per block, so blocks overlap.
    "overlapping_blocks": lambda b, s, t, num_blocks, slices, block_size: (
        (b + s) * block_size + t
    ),
    "not_affine": lambda b, s, t, num_blocks, slices, block_size: (
        ((3 * b) % num_blocks * slices + s) * block_size + t
    ),
    "strided_tokens": lambda b, s, t, num_blocks, slices, block_size: (
        (b + s) * block_size + 2 * t
    ),
}


class _FakeKVRuntime:
    """rebel's per-layer KV API over device tensors of [num_blocks, device
    slices, block_size, head_dim] 2-byte elements, with a host buffer as large
    as the layer that places each block's tokens by `layout` (`set_layout` for
    writes). Querying a linear-attention state name or a block past the cache
    is past the real runtime's buffers."""

    def __init__(
        self,
        names,
        num_blocks=4,
        slices=2,
        block_size=16,
        head_dim=2,
        layout="overlapping_blocks",
        set_layout=None,
    ):
        gen = torch.Generator().manual_seed(0)
        shape = (num_blocks, slices, block_size, head_dim)
        self.device = {
            name: torch.randint(-(2**15), 2**15, shape, generator=gen).to(torch.int16)
            for name in names
        }
        self.layout = HOST_LAYOUTS[layout]
        self.set_layout = HOST_LAYOUTS[set_layout or layout]
        self.calls: list[tuple] = []
        self.failing: set[str] = set()  # "get" / "set" raise like rebel

    def _host_rows(self, layout, name, host, block, s, offset, size):
        assert name in self.device, f"KV API called with {name}"
        num_blocks, slices, block_size, head_dim = self.device[name].shape
        assert 0 <= block < num_blocks, f"block {block} is past the KV cache"
        rows = torch.tensor(
            [
                layout(block, s, t, num_blocks, slices, block_size)
                for t in range(offset, offset + size)
            ]
        )
        return host.view(torch.int16).view(-1, head_dim), rows

    def get_kv_cache_size_for_layer(self, name):
        assert name in self.device, f"KV API called with {name}"
        return self.device[name].numel() * 2

    def get_kv_cache_for_layer(self, name, block, offset, size, host):
        self.calls.append(("get", name, block, offset, size))
        if "get" in self.failing:
            raise RuntimeError("INIT_INTERNAL")
        for s, data in enumerate(self.device[name][block]):
            host_rows, rows = self._host_rows(
                self.layout, name, host, block, s, offset, size
            )
            host_rows[rows] = data[offset : offset + size]

    def set_kv_cache_for_layer(self, name, block, offset, size, host):
        self.calls.append(("set", name, block, offset, size))
        if "set" in self.failing:
            raise RuntimeError("INIT_INTERNAL")
        for s, data in enumerate(self.device[name][block]):
            host_rows, rows = self._host_rows(
                self.set_layout, name, host, block, s, offset, size
            )
            data[offset : offset + size] = host_rows[rows]

    def _copy_kv_cache(self, src, dst, size):
        self.calls.append(("copy", src, dst, size))


def _meta(name, layer_type, shape, is_auto=False):
    return CacheMeta.from_serialized(
        {
            "name": name,
            "layer_index": 0,
            "shape": shape,
            "layer_type": layer_type,
            "is_auto": is_auto,
            "dtype": "bfloat16",
        }
    )


KV_NAMES = ["past_key_values_2", "past_key_values_3"]


def _fake_model(runtime: _FakeKVRuntime, kv_metas=None) -> types.SimpleNamespace:
    """Layer 0 linear, layer 1 full attention (one logical KV head kept on 2
    device slices, 4 outer blocks of 16 tokens, prefill chunk 4)."""
    if kv_metas is None:
        kv_metas = [_meta(n, "full_attention", [4, 1, 16, 2]) for n in KV_NAMES]
    return types.SimpleNamespace(
        rbln_config=types.SimpleNamespace(
            prefill_chunk_size=4,
            kvcache_num_blocks=4,
            cache_metas=[
                _meta("conv_state_0", "linear_attention", [6, 3, 8]),
                _meta("recurrent_state_0", "linear_attention", [6, 8, 8]),
                *kv_metas,
            ],
        ),
        prefill_decoder=types.SimpleNamespace(runtime=runtime),
    )


def _snapshot_qwen3_5(runtime: _FakeKVRuntime, kv_metas=None) -> Qwen3_5:
    """Uninitialised wrapper over a fake runtime (see _fake_model)."""
    obj = Qwen3_5.__new__(Qwen3_5)
    obj.model = _fake_model(runtime, kv_metas)
    obj._snapshot_kv = {}
    obj._kv_mirrors, obj._kv_layout = obj._alloc_kv_mirrors()
    runtime.calls.clear()  # the layout trace
    return obj


class TestLinearStateSnapshotKV:
    """The worker half of hybrid prefix caching: the full-attention KV of a
    snapshot moves through rebel's per-layer KV API only, for the
    ``full_attention`` cache_metas, at offset 0 of one outer block."""

    @pytest.mark.parametrize(
        "layout, slice_starts, block_stride",
        [
            # 16 tokens x (2 x 2-byte) rows = 64 bytes per slice of a block.
            pytest.param("block_major", (0, 64), 128, id="block_major"),
            pytest.param("overlapping_blocks", (0, 64), 64, id="overlapping"),
        ],
    )
    def test_the_host_layout_is_traced(self, layout, slice_starts, block_stride):
        runtime = _FakeKVRuntime(KV_NAMES, layout=layout)
        device = {name: kv.clone() for name, kv in runtime.device.items()}

        obj = _snapshot_qwen3_5(runtime)

        assert obj._kv_layout.slice_starts == slice_starts
        assert obj._kv_layout.block_stride == block_stride
        for name, kv in device.items():
            assert torch.equal(runtime.device[name], kv)

    @pytest.mark.parametrize(
        "runtime_kwargs, error",
        [
            pytest.param(
                {"layout": "not_affine"}, "block 3, offset 0 is not at", id="not_affine"
            ),
            pytest.param(
                {"layout": "strided_tokens"},
                "not contiguous on the host",
                id="strided_tokens",
            ),
            pytest.param(
                {"layout": "overlapping_blocks", "set_layout": "block_major"},
                "set_kv_cache_for_layer does not write block 1",
                id="set_elsewhere",
            ),
        ],
    )
    def test_a_layout_the_snapshots_cannot_use_is_refused(self, runtime_kwargs, error):
        with pytest.raises(RuntimeError, match=error):
            _snapshot_qwen3_5(_FakeKVRuntime(KV_NAMES, **runtime_kwargs))

    def test_full_attention_tensors_of_another_geometry_are_refused(self):
        kv_metas = [
            _meta(KV_NAMES[0], "full_attention", [4, 1, 16, 2]),
            _meta(KV_NAMES[1], "full_attention", [4, 2, 16, 1]),
        ]

        with pytest.raises(RuntimeError, match="differ in shape"):
            _snapshot_qwen3_5(_FakeKVRuntime(KV_NAMES), kv_metas)

    def test_an_auto_sized_artifact_is_traced_within_its_runtime_blocks(self):
        # Its metas keep num_full_blocks (8 here); the runtime holds the 4
        # kvcache_num_blocks the compile could fit.
        runtime = _FakeKVRuntime(KV_NAMES, num_blocks=4)
        kv_metas = [
            _meta(n, "full_attention", [8, 1, 16, 2], is_auto=True) for n in KV_NAMES
        ]

        obj = _snapshot_qwen3_5(runtime, kv_metas)

        assert obj._kv_layout.num_blocks == 4
        with pytest.raises(ValueError):
            obj.capture_linear_state_prefix(LinearStateSnapshot(0, 8, 1), block=4)

    @pytest.mark.parametrize("slots", [0, 2])
    def test_only_an_artifact_with_snapshot_slots_uses_the_kv_api(
        self, monkeypatch, slots
    ):
        runtime = _FakeKVRuntime(KV_NAMES)

        def load(self, vllm_config):
            self.model = _fake_model(runtime)

        monkeypatch.setattr(Qwen2_5_VL, "__init__", load)
        additional_config = types.SimpleNamespace(linear_state_snapshot_slots=slots)

        obj = Qwen3_5(types.SimpleNamespace(additional_config=additional_config))

        assert bool(runtime.calls) == bool(slots)
        assert (obj._kv_layout is not None) == bool(slots)

    @pytest.mark.parametrize("layout", ["block_major", "overlapping_blocks"])
    def test_capture_then_restore_into_another_block_reproduces_the_prefix(
        self, layout
    ):
        runtime = _FakeKVRuntime(KV_NAMES, layout=layout)
        obj = _snapshot_qwen3_5(runtime)
        snapshot = LinearStateSnapshot(slot=1, boundary=8, generation=3)
        prefix = {n: runtime.device[n][1, :, :8].clone() for n in KV_NAMES}
        target_tail = {n: runtime.device[n][2, :, 8:].clone() for n in KV_NAMES}

        obj.capture_linear_state_prefix(snapshot, block=1)
        for n in KV_NAMES:
            runtime.device[n][1].zero_()  # the source block is reused
        obj.restore_linear_state_prefix(snapshot, block=2)

        for n in KV_NAMES:
            assert torch.equal(runtime.device[n][2, :, :8], prefix[n])
            assert torch.equal(runtime.device[n][2, :, 8:], target_tail[n])
        assert runtime.calls == [
            *(("get", n, 1, 0, 8) for n in KV_NAMES),
            *(("set", n, 2, 0, 8) for n in KV_NAMES),
        ]

    @pytest.mark.parametrize(
        "held, wanted",
        [
            pytest.param(None, LinearStateSnapshot(0, 8, 1), id="never_captured"),
            pytest.param(
                LinearStateSnapshot(0, 8, 1),
                LinearStateSnapshot(0, 8, 2),
                id="older_generation",
            ),
        ],
    )
    def test_restore_rejects_a_capture_the_worker_does_not_hold(self, held, wanted):
        runtime = _FakeKVRuntime(KV_NAMES)
        obj = _snapshot_qwen3_5(runtime)
        if held is not None:
            obj.capture_linear_state_prefix(held, block=0)
        runtime.calls.clear()

        with pytest.raises(LinearStateRestoreError):
            obj.restore_linear_state_prefix(wanted, block=1)
        assert runtime.calls == []

    def test_failed_capture_leaves_no_restorable_snapshot(self):
        # The prefill already overwrote the slot's state row, so the slot's
        # previous KV must not survive a capture that fails.
        runtime = _FakeKVRuntime(KV_NAMES)
        obj = _snapshot_qwen3_5(runtime)
        old = LinearStateSnapshot(0, 8, 1)
        obj.capture_linear_state_prefix(old, block=0)
        runtime.failing.add("get")

        with pytest.raises(LinearStateCaptureError, match="INIT_INTERNAL"):
            obj.capture_linear_state_prefix(LinearStateSnapshot(0, 12, 2), block=1)
        with pytest.raises(LinearStateRestoreError):
            obj.restore_linear_state_prefix(old, block=1)

    def test_restore_reports_a_rebel_error_as_a_restore_failure(self):
        runtime = _FakeKVRuntime(KV_NAMES)
        obj = _snapshot_qwen3_5(runtime)
        snapshot = LinearStateSnapshot(0, 8, 1)
        obj.capture_linear_state_prefix(snapshot, block=0)
        runtime.failing.add("set")

        with pytest.raises(LinearStateRestoreError, match="INIT_INTERNAL"):
            obj.restore_linear_state_prefix(snapshot, block=1)

    @pytest.mark.parametrize(
        "block, boundary",
        [
            pytest.param(4, 8, id="block_past_the_cache"),
            pytest.param(-1, 8, id="negative_block"),
            pytest.param(1, 6, id="not_a_chunk_multiple"),
            pytest.param(1, 20, id="past_the_block_end"),
        ],
    )
    def test_out_of_range_transfer_raises_before_any_kv_call(self, block, boundary):
        # Slot 0 holds nothing, so the restore also shows that the range is
        # checked first: the runner re-captures the snapshot of every restore
        # that fails with LinearStateRestoreError.
        runtime = _FakeKVRuntime(KV_NAMES)
        obj = _snapshot_qwen3_5(runtime)
        snapshot = LinearStateSnapshot(0, boundary, 1)

        with pytest.raises(ValueError):
            obj.capture_linear_state_prefix(snapshot, block=block)
        with pytest.raises(ValueError):
            obj.restore_linear_state_prefix(snapshot, block=block)
        assert runtime.calls == []

    def test_outer_block_copy_is_refused(self):
        # rebel's copy_kv_cache rewrites the linear-attention state rows too.
        runtime = _FakeKVRuntime(KV_NAMES)
        obj = _snapshot_qwen3_5(runtime)
        block_tables = torch.tensor([1, -1], dtype=torch.int16)

        obj.copy_cached_kv_blocks([], [], block_tables)
        with pytest.raises(RuntimeError, match="linear-attention state"):
            obj.copy_cached_kv_blocks([2], [8], block_tables)
        assert runtime.calls == []

    @pytest.mark.parametrize(
        "start, restore, captures, restore_row, state_capture",
        [
            pytest.param(
                8,
                LinearStateSnapshot(1, 8, 5),
                (LinearStateSnapshot(0, 16, 6),),
                5,
                {16: 4},
                id="hit",
            ),
            # The restore of slot 1 failed: the whole prompt is prefilled and
            # writes slot 1's row again besides the planned capture.
            pytest.param(
                0,
                None,
                (LinearStateSnapshot(1, 8, 5), LinearStateSnapshot(0, 16, 6)),
                None,
                {8: 5, 16: 4},
                id="failed_restore",
            ),
        ],
    )
    def test_prefill_passes_the_snapshot_state_rows(
        self, start, restore, captures, restore_row, state_capture
    ):
        # Snapshot slot s is state row batch_size + s (batch_size 4 here), after
        # the live rows; the request's own cache slot stays the write row.
        obj = TestDecodeLayoutWiring._bare_qwen3_5(max_batch_size=4)
        passed = {}

        def fake_prefill(**kw):
            passed.update(kw)
            return types.SimpleNamespace(logits=torch.zeros(1, 1))

        obj.model = types.SimpleNamespace(
            prefill_decoder=fake_prefill,
            rbln_config=types.SimpleNamespace(dtype=torch.float32),
        )
        obj.forward(
            types.SimpleNamespace(
                is_prompt=True,
                running_requests_ids=["A"],
                input_tokens=torch.tensor([[1]]),
                input_positions=torch.tensor([[start]], dtype=torch.int32),
                block_tables=torch.tensor([10], dtype=torch.int16),
                inputs_embeds=torch.zeros(1, 1, 1),
                position_embed=torch.zeros(2, 1, 1, 1, 1),
                cache_slot_ids=torch.tensor([2], dtype=torch.int16),
                linear_state_restore=restore,
                linear_state_captures=captures,
            )
        )

        assert passed["batch_idx"] == 2
        assert passed.get("state_restore_row") == restore_row
        assert passed["state_capture"] == state_capture
