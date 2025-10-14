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
import os
import tempfile
import numpy as np
import pytest

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.common.np_dtype import bfloat16

import ms_custom_ops


np.random.seed(42)
ms.set_device("Ascend")


# Global constants
DYNAMIC_ITER_STEP = 3  # The number of iterations for dynamic shape
IDX_ARR_SIZE = 1024  # Fixed size of idx_arr
DEFAULT_NUM_TOKENS = 512
DEFAULT_EXPERT_NUM = 256
DEFAULT_GROUP_NUM = 8
DEFAULT_K = 8
DEFAULT_K_INNER = 2


class GroupTopkCell(nn.Cell):
    def __init__(self):
        super().__init__()

    def construct(self, token, idx_arr, group_num, k, k_inner):
        ms_custom_ops.group_topk(token, idx_arr, group_num, k, k_inner)
        return token


def numpy_topk(arr, k, axis=-1):
    sorted_indices = np.argsort(arr, axis=axis)
    if axis < 0:
        axis = arr.ndim + axis
    topk_indices = np.take(sorted_indices, np.arange(-k, 0), axis=axis)
    topk_values = np.take_along_axis(arr, topk_indices, axis=axis)
    return topk_values, topk_indices


def compute_np_golden_result(inputx, token_num, expert_num, group_num, k, k_inner):
    token_input = inputx.reshape((token_num, group_num, expert_num // group_num))
    output = np.copy(token_input)
    token_input = token_input.astype(np.float32)
    group_tensor, _ = numpy_topk(token_input, k_inner)
    group_tensor = np.sum(group_tensor, axis=-1)
    sort_index = np.argsort(-group_tensor, kind='stable')
    cols_to_use = np.arange(k, group_num, dtype=np.int64)
    row_indices = np.repeat(
        np.arange(sort_index.shape[0]), cols_to_use.shape[0])
    col_indices = sort_index[:, cols_to_use].reshape(-1)
    output[row_indices, col_indices] = 0
    return np.reshape(output, (token_num, expert_num))


def get_ms_dtype(np_dtype):
    if np_dtype == np.float16:
        ms_dtype = ms.float16
    elif np_dtype == bfloat16:
        ms_dtype = ms.bfloat16
    else:
        ms_dtype = ms.float32
    return ms_dtype


def run_group_topk_common(token_num, expert_num, input_param, token_dtype, net):
    input_shape = (token_num, expert_num)
    token_input = np.random.uniform(-2, 2, input_shape).astype(token_dtype)
    index_array = np.arange(IDX_ARR_SIZE, dtype=np.int32)
    token_input_tensor = ms.Tensor(token_input, dtype=get_ms_dtype(token_dtype))
    index_array_tensor = ms.Tensor(index_array, dtype=ms.int32)

    ms_out = net(token_input_tensor, index_array_tensor, *input_param)
    golden_out = compute_np_golden_result(token_input, token_num, expert_num, *input_param)

    np.testing.assert_allclose(
        ms_out.astype(ms.float32).asnumpy(), golden_out.astype(np.float32), rtol=1e-2, atol=1e-2)


def run_group_topk_dynamic(token_num, expert_num, input_param, token_dtype, net):
    token_input_dyn = ms.Tensor(shape=[None, None], dtype=get_ms_dtype(token_dtype))
    index_array_dyn = ms.Tensor(shape=[None], dtype=ms.int32)
    net.set_inputs(token_input_dyn, index_array_dyn, *input_param)

    for item in range(DYNAMIC_ITER_STEP):
        token_num = token_num + item
        run_group_topk_common(token_num, expert_num, input_param, token_dtype, net)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.parametrize('token_dtype', [np.float16, bfloat16])
@pytest.mark.parametrize('token_num, expert_num, input_param',
                         [(64, 1024, [8, 3, 2]), (359, 256, [8, 4, 2])])
@pytest.mark.parametrize('is_dynamic', [False, True])
def test_group_topk_graph_mode(token_dtype, token_num, expert_num, input_param, is_dynamic):
    """
    Feature: group_topk st
    Description: under graph mode
        - token_dtype: the dtype of token input
        - input_param: list of [group_num, k, k_inner]
        - is_dynamic: whether to apply dynamic shape
    Expectation: success
    """
    ms.set_context(mode=ms.GRAPH_MODE,
                   jit_config={"jit_level": "O0", "infer_boost": "on"})

    net = GroupTopkCell()

    if is_dynamic:
        run_group_topk_dynamic(token_num, expert_num, input_param, token_dtype, net)
    else:
        run_group_topk_common(token_num, expert_num, input_param, token_dtype, net)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.parametrize('token_dtype', [np.float16, bfloat16])
@pytest.mark.parametrize('token_num, expert_num, input_param',
                         [(7, 1024, [8, 3, 2]), (41, 256, [16, 4, 3]), (512, 256, [8, 8, 2])])
def test_group_topk_pynative_mode(token_dtype, token_num, expert_num, input_param):
    """
    Feature: group_topk st
    Description: under pynative mode
        - token_dtype: the dtype of token input
        - input_param: list of [group_num, k, k_inner]
    Expectation: success
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    net = GroupTopkCell()
    run_group_topk_common(token_num, expert_num, input_param, token_dtype, net)


def generate_default_test_inputs():
    token = ms.Tensor(np.random.rand(DEFAULT_NUM_TOKENS, DEFAULT_EXPERT_NUM), ms.float16)
    idx_arr = ms.Tensor(np.arange(IDX_ARR_SIZE, dtype=np.int32))
    group_num = DEFAULT_GROUP_NUM
    k = DEFAULT_K
    k_inner = DEFAULT_K_INNER
    return token, idx_arr, group_num, k, k_inner


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
def test_group_topk_token_value_3d():
    """
    Feature: group_topk st
    Description: test token value with 3 dimension.
    Expectation: success
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    _, idx_arr, group_num, k, k_inner = generate_default_test_inputs()
    token1 = ms.Tensor(np.random.rand(4097, 2, 512), ms.float16)
    expert_num = token1.shape[-1]
    token2 = token1.reshape(-1, expert_num)

    _ = ms_custom_ops.group_topk(token1, idx_arr, group_num, k, k_inner)
    _ = ms_custom_ops.group_topk(token2, idx_arr, group_num, k, k_inner)
    np.testing.assert_allclose(token1.reshape(-1, expert_num).asnumpy(), token2.asnumpy())


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
def test_group_topk_idx_arr_mismatch_1024():
    """
    Feature: group_topk st
    Description: test idx_arr value smaller than 1024, but greater than expert_num.
    Expectation: success
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    token1, idx_arr1, group_num, k, k_inner = generate_default_test_inputs()
    token2 = ms.Tensor(token1.asnumpy(), ms.float16)
    idx_arr2 = ms.Tensor(np.arange(512, dtype=np.int32))

    _ = ms_custom_ops.group_topk(token1, idx_arr1, group_num, k, k_inner)
    _ = ms_custom_ops.group_topk(token2, idx_arr2, group_num, k, k_inner)
    np.testing.assert_allclose(token1.asnumpy(), token2.asnumpy())


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
@pytest.mark.parametrize('jit_mode', [False, True])
def test_group_topk_default_k_inner(jit_mode):
    """
    Feature: group_topk st
    Description: test default value of k_inner.
    Expectation: success
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    token1, idx_arr, group_num, k, _ = generate_default_test_inputs()
    token2 = ms.Tensor(token1.asnumpy(), ms.float16)
    k_inner = 1

    if jit_mode:
        group_topk_func = ms.jit(ms_custom_ops.group_topk)
    else:
        group_topk_func = ms_custom_ops.group_topk

    _ = group_topk_func(token1, idx_arr, group_num, k, k_inner=k_inner)
    _ = group_topk_func(token2, idx_arr, group_num, k)
    np.testing.assert_allclose(token1.asnumpy(), token2.asnumpy())


def search_key_word_in_file(file_path, key_word):
    """
    Search for error keywords in the program execution log.
    """
    key_word_found = False
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            for line in f:
                if key_word in line:
                    key_word_found = True
                    break
        os.remove(file_path)
    return key_word_found


def group_topk_exception_check(token, idx_arr, group_num, k, k_inner, key_word):
    """
    Execute group_topk and verify the corresponding error message.
    """
    with tempfile.NamedTemporaryFile(delete=False, mode='w+', suffix='.log') as log_file:
        log_file_path = log_file.name

        original_stdout = os.dup(1)
        original_stderr = os.dup(2)
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)

        try:
            _ = ms_custom_ops.group_topk(token=token, idx_arr=idx_arr, group_num=group_num,
                                         k=k, k_inner=k_inner)
            assert False
        except Exception as e:
            assert "Tiling error" in str(e), "Abnormal information mismatch."

        finally:
            os.dup2(original_stdout, 1)
            os.dup2(original_stderr, 2)
            os.close(original_stdout)
            os.close(original_stderr)

            key_word_found = search_key_word_in_file(log_file_path, key_word)
            assert key_word_found, f"Cannot find '{key_word}' in ERROR information."


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
def test_group_topk_k_value_error():
    """
    Feature: group_topk st
    Description: test k value error, k > group_num.
    Expectation: catch exception
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.runtime.launch_blocking()

    token, idx_arr, _, _, k_inner = generate_default_test_inputs()
    group_num = 4
    k = 5

    error_info = "Should be k <= group_num < expert, but k=5, group_num=4, expert=256"
    group_topk_exception_check(token, idx_arr, group_num, k, k_inner, error_info)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
def test_group_topk_idx_arr_value_error():
    """
    Feature: group_topk st
    Description: test idx_arr value error, expert > idx_arr.size.
    Expectation: catch exception
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.runtime.launch_blocking()

    token, _, group_num, k, k_inner = generate_default_test_inputs()
    idx_arr = ms.Tensor(np.arange(128, dtype=np.int32))

    error_info = "Should be expert <= idx_arr.size, but expert=256, idx_arr.size=128"
    group_topk_exception_check(token, idx_arr, group_num, k, k_inner, error_info)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
def test_group_topk_expert_num_greater_than_1024():
    """
    Feature: group_topk st
    Description: test expert_num value error, expert_num > 1024.
    Expectation: catch exception
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.runtime.launch_blocking()

    _, idx_arr, group_num, k, k_inner = generate_default_test_inputs()
    token = ms.Tensor(np.random.rand(512, 2048), ms.float16)

    error_info = "Should be expert <= idx_arr.size, but expert=2048, idx_arr.size=1024"
    group_topk_exception_check(token, idx_arr, group_num, k, k_inner, error_info)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
def test_group_topk_expert_num_value_error():
    """
    Feature: group_topk st
    Description: test expert_num value error, expert_num cannot be divided by group_num.
    Expectation: catch exception
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.runtime.launch_blocking()

    _, idx_arr, group_num, k, k_inner = generate_default_test_inputs()
    token = ms.Tensor(np.random.rand(512, 255), ms.float16)

    error_info = "The number of experts should be divisible by the number of groups, but expert=255, group_num=8"
    group_topk_exception_check(token, idx_arr, group_num, k, k_inner, error_info)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
def test_group_topk_token_value_error():
    """
    Feature: group_topk st
    Description: test token value error, whose dimension > 3.
    Expectation: catch exception
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.runtime.launch_blocking()

    _, idx_arr, group_num, k, k_inner = generate_default_test_inputs()
    token = ms.Tensor(np.random.rand(2, 256, 512, 256), ms.float16)

    error_info = "The input0'shape should be 2 dim or 3 dim, input1's shape should be 1 dim"
    group_topk_exception_check(token, idx_arr, group_num, k, k_inner, error_info)


@pytest.mark.level0
@pytest.mark.platform_ascend910b
@pytest.mark.env_onecard
def test_group_topk_k_inner_value_error():
    """
    Feature: group_topk st
    Description: test k_inner value error, k_inner > expert_num/group_num.
    Expectation: catch exception
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.runtime.launch_blocking()

    token, idx_arr, group_num, k, k_inner = generate_default_test_inputs()
    k_inner = token.shape[1]/group_num + 1

    try:
        _ = ms_custom_ops.group_topk(token=token, idx_arr=idx_arr, group_num=group_num,
                                     k=k, k_inner=k_inner)
        assert False
    except Exception as e:
        assert "incompatible function arguments" in str(e), "Abnormal information mismatch."
