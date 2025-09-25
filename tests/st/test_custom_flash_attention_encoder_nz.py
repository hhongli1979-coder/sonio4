import math
import numpy as np
import pytest
import mindspore as ms
import ms_custom_ops
from mindspore import Tensor, context, ops, nn
from mindspore.common.np_dtype import bfloat16 as np_bfloat16

from test_custom_flash_attention_encoder import (
    FlashAttentionTestSuite,
    TestCase,
    MASK_NONE,
    MASK_NORM,
    MASK_ALIBI,
    MASK_SWA_NORM,
    MASK_SWA_COMPRESS,
    CACHE_NORM,
    CACHE_SWA,
)


class FlashAttentionEncoderNzNet(nn.Cell):
    def __init__(self, heads: int, scale_value: float, kv_heads: int, mask_type: int,
                 kernel_type: int, window_size: int, cache_type: int, cache_mode: int = 1):
        super().__init__()
        self.heads = heads
        self.scale_value = scale_value
        self.kv_heads = kv_heads
        self.mask_type = mask_type
        self.kernel_type = kernel_type
        self.window_size = window_size
        self.cache_type = cache_type
        self.cache_mode = cache_mode
        self._is_pynative = (context.get_context("mode") == context.PYNATIVE_MODE)

    def construct(self, q, k, v, mask, alibi_slopes, q_seq_lens, kv_seq_lens):
        if self._is_pynative:
            q_lens_cpu = q_seq_lens.move_to("CPU")
            kv_lens_cpu = kv_seq_lens.move_to("CPU")
        else:
            q_lens_cpu = ops.move_to(q_seq_lens, "CPU")
            kv_lens_cpu = ops.move_to(kv_seq_lens, "CPU")
        return ms_custom_ops.flash_attention_encoder(
            q, k, v, None, mask, alibi_slopes, None, None, None, None, None, None,
            q_lens_cpu, kv_lens_cpu,
            self.heads, self.scale_value, self.kv_heads, self.mask_type,
            self.kernel_type, self.window_size, self.cache_type, self.cache_mode)


def _ms_tensor(x: np.ndarray) -> Tensor:
    if x is None:
        return None
    return Tensor(x.astype(np.float32)).astype(ms.bfloat16) if x.dtype == np_bfloat16 else Tensor(x)


def _run_nz_test(test_case: TestCase, run_mode: int, rng_seed: int, dynamic: bool = False):
    context.set_context(device_target="Ascend", mode=run_mode)
    test_suite = FlashAttentionTestSuite(rng_seed)

    # Build ALIBI slopes if needed
    alibi_slopes = (
        FlashAttentionTestSuite._get_alibi_slopes(test_case.heads)
        if (test_case.mask_type == MASK_ALIBI or getattr(test_case, 'use_alibi', False))
        else None
    )
    q_data, k_data, v_data = test_suite.build_inputs(
        test_case.q_seq, test_case.kv_seq,
        test_case.heads, test_case.head_dim, test_case.np_dtype,
        test_case.kv_heads, test_case.layout
    )

    mask_np = test_suite.build_operator_mask(
        test_case.mask_type, test_case.max_seq, test_case.np_dtype, test_case.batch,
        window_size=test_case.window_size, heads=test_case.heads, head_dim=test_case.head_dim,
        alibi_slopes=alibi_slopes
    )

    if test_case.layout == 'TND':
        q_golden = q_data.reshape(q_data.shape[0], -1).astype(np.float32)
        k_golden = k_data.reshape(k_data.shape[0], -1).astype(np.float32)
        v_golden = v_data.reshape(v_data.shape[0], -1).astype(np.float32)
    else:
        q_golden = q_data.astype(np.float32)
        k_golden = k_data.astype(np.float32)
        v_golden = v_data.astype(np.float32)

    golden = test_suite.compute_golden_attention(
        q_golden, k_golden, v_golden,
        test_case.q_seq, test_case.kv_seq, test_case.heads, test_case.scale_value,
        kv_heads=test_case.kv_heads, mask=mask_np, mask_type=test_case.mask_type,
        alibi_slopes=alibi_slopes, window_size=test_case.window_size, np_dtype=test_case.np_dtype
    ).astype(test_case.np_dtype)

    net = FlashAttentionEncoderNzNet(
        test_case.heads, test_case.scale_value, test_case.kv_heads, test_case.mask_type,
        test_case.kernel_type, test_case.window_size, test_case.cache_type, cache_mode=1
    )

    if dynamic:
        # Reuse dynamic shape setup from original suite
        test_suite.set_dynamic_shapes(net, test_case)

    ms_dtype = ms.float16 if test_case.np_dtype == np.float16 else ms.bfloat16

    # Convert upstream ND tensors to NZ before calling operator
    q_ms = _ms_tensor(q_data).astype(ms_dtype)
    k_ms = _ms_tensor(k_data).astype(ms_dtype)
    v_ms = _ms_tensor(v_data).astype(ms_dtype)
    q_nz = ms_custom_ops.trans_data(q_ms, transdata_type=1)
    k_nz = ms_custom_ops.trans_data(k_ms, transdata_type=1)
    v_nz = ms_custom_ops.trans_data(v_ms, transdata_type=1)
    if mask_np is not None:
        mask_ms = _ms_tensor(mask_np).astype(ms_dtype)
        mask_nz = ms_custom_ops.trans_data(mask_ms, transdata_type=1)
    else:
        mask_nz = None

    out_nz = net(
        q_nz, k_nz, v_nz,
        mask_nz,
        _ms_tensor(alibi_slopes.astype(np.float32)) if alibi_slopes is not None else None,
        _ms_tensor(test_case.q_seq), _ms_tensor(test_case.kv_seq)
    )

    # Convert NZ output back to ND for validation
    out_nd = ms_custom_ops.trans_data(out_nz, transdata_type=0)
    out_np = (out_nd.float().asnumpy() if test_case.np_dtype == np_bfloat16 else out_nd.asnumpy()).astype(np.float32)
    assert test_suite.validate_output(out_np, golden.astype(np.float32), test_case.np_dtype, test_case.heads, int(test_case.q_seq.max()))


def _flash_attention_nz_test(func):
    decorators = [
        pytest.mark.level0,
        pytest.mark.platform_ascend310p,
        pytest.mark.env_onecard,
        pytest.mark.parametrize('run_mode', [context.GRAPH_MODE, context.PYNATIVE_MODE]),
        pytest.mark.parametrize('dynamic', [True, False]),
        pytest.mark.parametrize('np_dtype', [np.float16])
    ]
    for d in reversed(decorators):
        func = d(func)
    return func


@_flash_attention_nz_test
def test_flash_attention_encoder_th_nz_nomask(run_mode, dynamic, np_dtype):
    test_case = TestCase('TH', 2, 64, [20, 12], [20, 12], np_dtype)
    _run_nz_test(test_case, run_mode, 3061, dynamic)


@_flash_attention_nz_test
def test_flash_attention_encoder_th_nz_norm_mask(run_mode, dynamic, np_dtype):
    test_case = TestCase('TH', 2, 64, [20, 12], [20, 12], np_dtype, mask_type=MASK_NORM)
    _run_nz_test(test_case, run_mode, 3062, dynamic)


@_flash_attention_nz_test
def test_flash_attention_encoder_th_nz_alibi_mask(run_mode, dynamic, np_dtype):
    test_case = TestCase('TH', 4, 32, [24, 16], [24, 16], np_dtype, mask_type=MASK_ALIBI, use_alibi=True)
    _run_nz_test(test_case, run_mode, 3063, dynamic)


@_flash_attention_nz_test
def test_flash_attention_encoder_th_nz_swa_norm(run_mode, dynamic, np_dtype):
    test_case = TestCase('TH', 2, 64, [20, 12], [20, 12], np_dtype,
                         mask_type=MASK_SWA_NORM, window_size=16, cache_type=CACHE_SWA)
    _run_nz_test(test_case, run_mode, 3064, dynamic)


@_flash_attention_nz_test
def test_flash_attention_encoder_th_nz_swa_compress(run_mode, dynamic, np_dtype):
    test_case = TestCase('TH', 2, 64, [20, 12], [20, 12], np_dtype,
                         mask_type=MASK_SWA_COMPRESS, window_size=8, cache_type=CACHE_SWA)
    _run_nz_test(test_case, run_mode, 3065, dynamic)
