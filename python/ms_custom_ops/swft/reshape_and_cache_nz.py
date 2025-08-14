#!/usr/bin/env python3
# coding: utf-8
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

from swft.core import *
from swft.api import *


TOKENS_LEN = 10001
NUM_HEADS = 1
HEAD_SIZE = 576
NUM_BLOCKS = 16384
BLOCK_SIZE = 16
CORE_NUM = 8


set_context("310P")


@ms_jit(core_num=CORE_NUM, nz_args=[1])
def reshape_and_cache_nz(kv_in, kvcache_out, slot_mapping, token_len):
    block_idx = get_block_idx()
    percore_size = ((token_len + CORE_NUM - 1) // CORE_NUM)
    token_num = Scalar("INT32", 0)
    if (block_idx + 1) * percore_size < token_len:
        token_num = percore_size.copy()
    elif block_idx * percore_size < token_len:
        token_num = (token_len - block_idx * percore_size).copy()
    else:
        token_num = Scalar("INT32", 0).copy()
    maxpercore_size = 128
    tile_num = token_num // maxpercore_size
    res_num = token_num % maxpercore_size
    for i in dynamic_loop(tile_num):
        ub_slot = slice_to_ub(slot_mapping, [block_idx * percore_size + i * maxpercore_size], [maxpercore_size])
        for j in dynamic_loop(maxpercore_size):
            offset = move_to_scalar(ub_slot[j])
            x = offset // BLOCK_SIZE
            y = offset % BLOCK_SIZE
            k_ub = slice_to_ub(kv_in, [block_idx * percore_size + i * maxpercore_size + j, 0, 0], [1, NUM_HEADS, HEAD_SIZE])
            k_ub = change_view(k_ub, new_shape=[1, 1, NUM_HEADS * HEAD_SIZE], new_format = "NZ")
            insert_to_gm(kvcache_out, k_ub, [x, y, 0], [1, 1, NUM_HEADS * HEAD_SIZE])
    if res_num > 0:
        ub_slot = slice_to_ub(slot_mapping, [block_idx * percore_size + token_num - res_num], [maxpercore_size])
        for j in dynamic_loop(res_num):
            # 从gm将slot_mapping第n个token的slot值读入ub
            offset = move_to_scalar(ub_slot[j])
            x = offset // BLOCK_SIZE
            y = offset % BLOCK_SIZE
            # 将kv_in的第i个token读入ub
            k_ub = slice_to_ub(
                kv_in, [block_idx * percore_size + token_num - res_num + j, 0, 0], [1, NUM_HEADS, HEAD_SIZE])
            k_ub = change_view(
                k_ub, new_shape=[1, 1, NUM_HEADS * HEAD_SIZE], new_format="NZ")
            insert_to_gm(kvcache_out, k_ub, [x, y, 0], [
                1, 1, NUM_HEADS * HEAD_SIZE])
