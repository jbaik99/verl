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

"""CUDA regression test for persistent pinned Megatron parameter buffers."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_pinned_param_offload():
    from verl.workers.engine.megatron.utils import megatron_utils as utils

    if any(
        "pinned_max_" in os.getenv(key, "")
        for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
    ):
        pytest.skip("requires default pinned allocator thresholds")

    mib = 1024**2
    param = torch.empty(160 * mib, dtype=torch.uint8, device="cuda")
    chunk = Mock(spec=utils.DDP)
    chunk.module = torch.nn.Identity()
    chunk.buffers = [SimpleNamespace(param_data=param, grad_data=param.new_empty(0))]
    chunk.expert_parallel_buffers = []
    chunk.modules.return_value = ()

    host = None
    for _ in range(2):
        expected = torch.randint_like(param, 0, 256)
        param.copy_(expected)
        utils.offload_megatron_model_to_cpu([chunk])
        assert param.untyped_storage().nbytes() == 0
        if host is None:
            host = param.cpu_data
            assert isinstance(host, tuple)
            assert [part.nbytes for part in host] == [128 * mib, 32 * mib]
            assert all(part.is_pinned() for part in host)
        assert param.cpu_data is host
        utils.load_megatron_model_to_gpu([chunk], load_grad=False, load_frozen_params=False)
        torch.cuda.synchronize()
        assert torch.equal(param, expected)
