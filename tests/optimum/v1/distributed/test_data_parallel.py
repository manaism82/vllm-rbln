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

"""Data parallel ranks on the optimum model path: the front process sizes each
rank's share of the NPUs, and the worker narrows its process to that share."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.worker.worker_base import WorkerBase

import vllm_rbln.v1.worker.utils as worker_utils
from vllm_rbln.config import OptimumRBLNConfig
from vllm_rbln.platform.optimum_impl import place_data_parallel_ranks
from vllm_rbln.v1.worker import optimum_worker
from vllm_rbln.v1.worker.optimum_worker import RBLNOptimumWorker

ENV = "RBLN_VISIBLE_DEVICES"


@pytest.fixture(autouse=True)
def isolated_environ(monkeypatch):
    # The worker writes the device and thread variables into os.environ, and
    # monkeypatch restores only the ones that were set before the test.
    with patch.dict(os.environ):
        monkeypatch.delenv(ENV, raising=False)
        monkeypatch.delenv("RBLN_NPUS_PER_DEVICE", raising=False)
        yield


@pytest.fixture
def eight_npus(monkeypatch):
    monkeypatch.setattr(
        worker_utils, "get_rbln_owned_card_indices", lambda: list(range(8))
    )


def _front_config(
    model_dir,
    *,
    data_parallel_size=2,
    data_parallel_size_local=None,
    assigned_physical_gpu_ids=None,
    overrides=None,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=data_parallel_size,
            data_parallel_size_local=(
                data_parallel_size
                if data_parallel_size_local is None
                else data_parallel_size_local
            ),
            assigned_physical_gpu_ids=assigned_physical_gpu_ids,
        ),
        model_config=SimpleNamespace(model=str(model_dir)),
        additional_config=OptimumRBLNConfig(optimum_overrides=overrides or {}),
    )


def _compiled(tmp_path, lm_devices=1, visual_devices=1):
    """A compiled directory laid out like a Qwen3.5 VLM's `rbln_config.json`."""
    (tmp_path / "rbln_config.json").write_text(
        json.dumps(
            {
                "_compile_cfgs": [{"num_devices": lm_devices}] * 2,
                "visual": {"_compile_cfgs": [{"num_devices": visual_devices}]},
            }
        )
    )
    return tmp_path


def test_a_single_rank_is_left_alone(tmp_path, monkeypatch):
    # Neither --device-ids nor the NPUs this process sees are checked.
    monkeypatch.setattr(worker_utils, "get_rbln_owned_card_indices", lambda: [0])
    config = _front_config(
        _compiled(tmp_path, lm_devices=2),
        data_parallel_size=1,
        assigned_physical_gpu_ids=[0, 2],
    )
    place_data_parallel_ranks(config)
    assert config.additional_config.data_parallel_size_local == 1
    assert config.additional_config.num_devices_per_dp_rank == 1


def test_each_rank_of_a_one_npu_model_holds_one_npu(tmp_path, eight_npus):
    config = _front_config(_compiled(tmp_path), data_parallel_size=8)
    place_data_parallel_ranks(config)
    assert config.additional_config.data_parallel_size_local == 8
    assert config.additional_config.num_devices_per_dp_rank == 1


def test_the_largest_submodule_sizes_the_rank(tmp_path, eight_npus):
    config = _front_config(_compiled(tmp_path, lm_devices=1, visual_devices=2))
    place_data_parallel_ranks(config)
    assert config.additional_config.num_devices_per_dp_rank == 2


@pytest.mark.parametrize(
    "overrides",
    [
        # Language model on two NPUs, the vision encoder on a third of its own.
        pytest.param({"device": [0, 1], "visual": {"device": [2]}}, id="list"),
        pytest.param({"device": 2}, id="int"),
    ],
)
def test_an_npu_the_overrides_place_a_submodule_on_widens_the_rank(
    tmp_path, eight_npus, overrides
):
    config = _front_config(_compiled(tmp_path, lm_devices=2), overrides=overrides)
    place_data_parallel_ranks(config)
    assert config.additional_config.num_devices_per_dp_rank == 3


# Ranks on one host share the cache root even when each is launched on its own.
@pytest.mark.parametrize("local_ranks", [2, 1])
def test_a_model_still_to_be_compiled_is_refused(tmp_path, local_ranks):
    config = _front_config(tmp_path, data_parallel_size_local=local_ranks)
    with pytest.raises(ValueError, match="would compile this model"):
        place_data_parallel_ranks(config)


def _engine_config(data_parallel_size):
    return EngineArgs(
        model="Qwen/Qwen3.5-0.8B",
        model_impl="optimum",
        data_parallel_size=data_parallel_size,
        block_size=4096,
        max_model_len=8192,
        max_num_seqs=1,
    ).create_engine_config()


def test_the_platform_hook_runs_the_placement():
    # A cache miss on a hub model, which the hook refuses only if it runs.
    with (
        patch(
            "vllm_rbln.utils.optimum.converter.dispatch._resolve_rbln_config",
            return_value=None,
        ),
        pytest.raises(ValueError, match="would compile this model"),
    ):
        _engine_config(data_parallel_size=2)


def test_a_cache_hit_is_served_with_data_parallelism(tmp_path, monkeypatch, eight_npus):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    # What serving the model once with a single rank leaves in the cache.
    cached = Path(_engine_config(1).additional_config.cached_model_path)
    cached.mkdir(parents=True)
    (cached / "rbln_config.json").write_text(
        json.dumps(
            {
                "batch_size": 1,
                "max_seq_len": 8192,
                "kvcache_block_size": 4096,
                "kvcache_num_blocks": 3,
                "prefill_chunk_size": 128,
                "_compile_cfgs": [{"num_devices": 1}],
            }
        )
    )
    config = _engine_config(2)
    assert config.model_config.model == str(cached)
    assert config.additional_config.data_parallel_size_local == 2


def test_more_ranks_than_npus_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_utils, "get_rbln_owned_card_indices", lambda: [0, 1])
    config = _front_config(_compiled(tmp_path), data_parallel_size=4)
    with pytest.raises(ValueError, match="need 4 NPUs; this process sees 2"):
        place_data_parallel_ranks(config)


def test_device_ids_cannot_describe_a_multi_npu_rank(tmp_path, eight_npus):
    config = _front_config(
        _compiled(tmp_path, lm_devices=2), assigned_physical_gpu_ids=[0, 2]
    )
    with pytest.raises(ValueError, match="--device-ids"):
        place_data_parallel_ranks(config)


def test_the_engine_core_keeps_the_placement(tmp_path, monkeypatch, eight_npus):
    config = _front_config(_compiled(tmp_path, lm_devices=2))
    place_data_parallel_ranks(config)
    # The hook runs again in the EngineCore of a MoE rank, which keeps the data
    # parallel size, once vLLM has put its own pick in the mapping. A uni
    # executor's worker has narrowed the visible NPUs by then as well.
    config.parallel_config.assigned_physical_gpu_ids = [1]
    monkeypatch.setattr(worker_utils, "get_rbln_owned_card_indices", lambda: [2, 3])
    place_data_parallel_ranks(config)
    assert config.additional_config.data_parallel_size_local == 2
    assert config.additional_config.num_devices_per_dp_rank == 2


def _fake_super_init(
    self, vllm_config, local_rank, rank, distributed_init_method, **kwargs
):
    # WorkerBase.__init__ without the device setup this file does not cover.
    self.vllm_config = vllm_config
    self.parallel_config = vllm_config.parallel_config
    self.model_config = SimpleNamespace(seed=0)
    self.local_rank = local_rank
    self.rank = rank
    self.distributed_init_method = distributed_init_method


def _worker(
    monkeypatch,
    *,
    replicas,
    num_devices=1,
    dp_rank_local=None,
    assigned=None,
):
    monkeypatch.setattr(WorkerBase, "__init__", _fake_super_init)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_rank_local=dp_rank_local,
            assigned_physical_gpu_ids=assigned,
        ),
        profiler_config=SimpleNamespace(torch_profiler_dir=None),
        device_config=SimpleNamespace(device="cpu"),
        additional_config=OptimumRBLNConfig(
            data_parallel_size_local=replicas, num_devices_per_dp_rank=num_devices
        ),
    )
    return RBLNOptimumWorker(
        vllm_config, local_rank=0, rank=0, distributed_init_method="tcp://x"
    )


def test_a_single_local_rank_keeps_the_visible_npus(monkeypatch):
    monkeypatch.setenv(ENV, "4,5")
    _worker(monkeypatch, replicas=1)
    assert os.environ[ENV] == "4,5"


def test_an_unset_variable_stays_unset_for_a_single_local_rank(monkeypatch):
    _worker(monkeypatch, replicas=1)
    assert ENV not in os.environ


@pytest.mark.parametrize(
    "assigned",
    [
        pytest.param(None, id="without-a-vllm-mapping"),
        pytest.param([1], id="vllm-mapping"),
    ],
)
def test_a_rank_takes_its_own_npu(monkeypatch, assigned):
    _worker(monkeypatch, replicas=2, dp_rank_local=1, assigned=assigned)
    assert os.environ[ENV] == "1"


def test_a_rank_takes_its_npu_from_the_visible_pool(monkeypatch):
    monkeypatch.setenv(ENV, "4,5,6,7")
    _worker(monkeypatch, replicas=4, dp_rank_local=2)
    assert os.environ[ENV] == "6"


def test_device_ids_choose_a_one_npu_rank(monkeypatch):
    _worker(monkeypatch, replicas=2, dp_rank_local=1, assigned=[6])
    assert os.environ[ENV] == "6"


def test_a_multi_npu_rank_takes_a_contiguous_slice(monkeypatch):
    # vLLM's mapping holds one NPU per rank, so it cannot describe this one.
    _worker(monkeypatch, replicas=2, num_devices=3, dp_rank_local=1, assigned=[1])
    assert os.environ[ENV] == "3,4,5"
    assert "RBLN_NPUS_PER_DEVICE" not in os.environ


def test_a_dummy_batch_runs_nothing(monkeypatch):
    worker = _worker(monkeypatch, replicas=2, dp_rank_local=1)
    worker.model_runner = Mock()
    worker.execute_dummy_batch()
    assert worker.model_runner.mock_calls == []


@pytest.mark.parametrize(
    "allowed, replicas, threads",
    [
        pytest.param(128, 1, 64, id="bare-metal-one-rank"),
        pytest.param(128, 8, 8, id="bare-metal"),
        pytest.param(16, 2, 4, id="cpuset"),
        pytest.param(4, 8, 2, id="cpuset-fewer-cpus-than-ranks"),
    ],
)
def test_local_ranks_split_the_host_threads(monkeypatch, allowed, replicas, threads):
    for name in ("init_worker_distributed_environment", "set_omp_num_threads"):
        monkeypatch.setattr(optimum_worker, name, Mock())
    for name in ("set_random_seed", "ensure_ec_transfer_initialized"):
        monkeypatch.setattr(optimum_worker, name, Mock())
    monkeypatch.setattr(optimum_worker, "RBLNOptimumModelRunner", Mock())
    monkeypatch.setattr(
        optimum_worker.os, "sched_getaffinity", lambda _: range(allowed)
    )
    monkeypatch.setattr(optimum_worker.os, "cpu_count", lambda: 128)
    set_threads = Mock()
    monkeypatch.setattr(optimum_worker.torch, "set_num_threads", set_threads)
    monkeypatch.setattr(optimum_worker.numba, "set_num_threads", Mock())
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("NUMEXPR_MAX_THREADS", raising=False)
    monkeypatch.delenv("RBLN_NUM_THREADS", raising=False)

    worker = _worker(
        monkeypatch, replicas=replicas, dp_rank_local=0 if replicas > 1 else None
    )
    worker.init_device()

    assert os.environ["RBLN_NUM_THREADS"] == str(threads)
    set_threads.assert_any_call(threads)
