# Copyright 2026 Individual Contributor: Jongho Baik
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

"""Megatron pinned parameter buffer planning and storage lifecycle."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from verl.workers.engine.megatron.utils import megatron_utils as utils


def _ddp_chunk(param):
    buffer = SimpleNamespace(param_data=param, grad_data=torch.ones_like(param))
    chunk = Mock(spec=utils.DDP)
    chunk.buffers = [buffer]
    chunk.expert_parallel_buffers = []
    chunk.module = torch.nn.Identity()
    chunk.modules.return_value = ()
    return chunk


@pytest.mark.parametrize(
    "mib, expected",
    [
        (80, (80,)),  # Small buffer
        (128, (128,)),
        (129, (128, 1)),
        (192, (128, 64)),
        (193, (193,)),  # A second block would round to 128 MiB
        (512, (512,)),
        (600, (512, 88)),
        (8704, (8192, 512)),
    ],
)
@pytest.mark.parametrize("element_size", [1, 2, 4])
def test_param_offload_sizes(mib, expected, element_size):
    elements_per_mib = 1024**2 // element_size
    sizes = utils._param_offload_sizes(mib * elements_per_mib, element_size)
    assert sizes == tuple(n * elements_per_mib for n in expected)


@pytest.mark.parametrize("override", [None, "pinned_max_round_threshold_mb", "pinned_max_cached_size_mb"])
def test_respect_allocator_policy(monkeypatch, override):
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        monkeypatch.delenv(name, raising=False)
    if override:
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", f"{override}:16")

    with FakeTensorMode():
        param = torch.empty(600 * 1024**2, dtype=torch.uint8, device="cuda")
        utils.offload_megatron_model_to_cpu([_ddp_chunk(param)])
        host = param.cpu_data
        parts = host if isinstance(host, tuple) else (host,)
        expected_mib = [600] if override else [512, 88]
        assert [part.nbytes for part in parts] == [n * 1024**2 for n in expected_mib]


@pytest.mark.parametrize("split", [False, True])
def test_param_offload_round_trip(monkeypatch, split):
    # Exercise the real storage resize and copy paths on small CPU tensors.
    # Replace only the pinned allocations and accelerator-specific operations.
    param = torch.arange(11, dtype=torch.float32)
    initial = param.clone()
    chunk = _ddp_chunk(param)
    buffer = chunk.buffers[0]
    monkeypatch.setattr(utils, "get_torch_device", lambda: SimpleNamespace(empty_cache=lambda: None))
    monkeypatch.setattr(utils, "get_device_id", lambda: 0)
    host = (torch.empty(8), torch.empty(3)) if split else torch.empty_like(param)
    allocate = Mock(return_value=host)
    monkeypatch.setattr(utils, "_allocate_param_offload_buffer", allocate)
    empty_like = torch.empty_like
    monkeypatch.setattr(torch, "empty_like", lambda t, **kw: empty_like(t, device="cpu"))

    utils.offload_megatron_model_to_cpu([chunk])
    assert param.untyped_storage().nbytes() == 0
    snapshot = utils.copy_megatron_model_to_cpu([chunk])
    saved = snapshot["model_chunk_0"]["buffer_states"][0][0]["param_data"]
    assert torch.equal(saved, initial)
    utils.load_megatron_model_to_gpu([chunk])
    assert torch.equal(param, initial)
    assert torch.count_nonzero(buffer.grad_data) == 0

    param.add_(10)
    utils.offload_megatron_model_to_cpu([chunk])
    allocate.assert_called_once()
    assert param.cpu_data is host
    assert torch.equal(saved, initial)
    if split:
        state = snapshot["model_chunk_0"]["buffer_states"][0][0]
        state["param_data"] = saved[:9]
        with pytest.raises(RuntimeError, match="split_sizes"):
            utils.restore_megatron_model_from_cpu([chunk], snapshot)
        assert torch.equal(torch.cat(host), initial + 10)
        state["param_data"] = saved
    utils.restore_megatron_model_from_cpu([chunk], snapshot)
    utils.load_megatron_model_to_gpu([chunk])
    assert torch.equal(param, initial)
