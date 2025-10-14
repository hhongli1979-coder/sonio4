# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Test reshape_and_cache_nz op in SWFT"""
import mindspore as ms
import numpy as np
import ms_custom_ops
import pytest
from swft.core import compile_ms_cell


TOKENS_LEN = 10001
NUM_HEADS = 1
HEAD_SIZE = 576
NUM_BLOCKS = 16384
BLOCK_SIZE = 16
CORE_NUM = 8


class ReshapeAndCacheNzNet(ms.nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self, kv_in, kvcache_out, slot_mapping, token_len):
        ms_custom_ops.reshape_and_cache_nz(kv_in, kvcache_out, slot_mapping, token_len)
        return kvcache_out


def gen_data():
    slot_mapping = np.random.choice(range(
        0, NUM_BLOCKS * BLOCK_SIZE, 1), [TOKENS_LEN], replace=False).astype(np.int32)
    kvcache_out = np.zeros(
        [NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS, HEAD_SIZE], dtype=np.float16)
    kv_in = np.random.uniform(-1, 1, [TOKENS_LEN,
                              NUM_HEADS, HEAD_SIZE]).astype(np.float16)
    for i in range(TOKENS_LEN):
        x = slot_mapping[i] // BLOCK_SIZE
        y = slot_mapping[i] % BLOCK_SIZE
        kvcache_out[x][y] = kv_in[i].reshape([NUM_HEADS, HEAD_SIZE])
    kvcache_out = kvcache_out.reshape(
        [NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS * HEAD_SIZE // 16, 16]).transpose(0, 2, 1, 3)
    tokens_len = TOKENS_LEN
    return slot_mapping, kv_in, tokens_len, kvcache_out


@pytest.mark.level0
@pytest.mark.platform_ascend310p
@pytest.mark.env_onecard
@pytest.mark.parametrize('run_mode', [ms.context.GRAPH_MODE, ms.context.PYNATIVE_MODE])
def test_swft_reshape_and_cache_nz(run_mode):
    ms.set_context(mode=run_mode)
    np_slot_mapping, np_kv_in, np_token_len, np_kvcache_out = gen_data()
    slot_mapping = ms.Tensor(np_slot_mapping)
    kv_in = ms.Tensor(np_kv_in)
    kvcache_out = ms.Tensor(np.zeros(np_kvcache_out.shape).astype(np_kvcache_out.dtype))
    token_len = np_token_len

    Net = compile_ms_cell(ReshapeAndCacheNzNet)
    net = Net()
    out = net(kv_in, kvcache_out, slot_mapping, token_len)
    assert np.allclose(out.numpy(), np_kvcache_out)
