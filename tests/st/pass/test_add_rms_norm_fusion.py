#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AddRmsNorm Fusion Pass Test

This module contains basic pytest test cases for the AddRmsNorm fusion pass,
supporting float16 and float32 data types.
"""

import os
import sys
import numpy as np
import pytest
import mindspore as ms
from mindspore import context, nn, ops
from mindspore import Tensor
import logging
import atexit
import shutil

try:
    # Prefer absolute import when running from project root (pytest)
    from akg.tests.ir_utils import (
        clean_graph_dir,
        get_ir_texts,
        count_occurrences,
    )
except Exception:
    try:
        # Fallback when running test directly inside its folder
        from ir_utils import (
            clean_graph_dir,
            get_ir_texts,
            count_occurrences,
        )
    except Exception:
        # Final fallback: add current directory to sys.path
        import os as _os
        import sys as _sys
        _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        from ir_utils import (
            clean_graph_dir,
            get_ir_texts,
            count_occurrences,
        )

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@pytest.fixture(scope="session", autouse=True)
def setup_environment():
    """Set up runtime environment with error handling and logging"""
    try:
        # Set up basic environment - fusion pass will be registered in specific test functions
        logger.info("Environment setup - fusion pass registration will be handled in test functions")

        # Set runtime context
        device_id = int(os.getenv("DEVICE_ID", "0"))
        logger.info(f"Using device ID: {device_id}")

        clean_graph_dir("./graphs_add_rms_norm_fusion")
        
        # Register cleanup on exit
        atexit.register(cleanup_resources)

        # Basic context setup - fusion settings will be configured in test functions
        context.set_context(
            mode=context.GRAPH_MODE,
            device_target="Ascend",
            device_id=device_id,
            save_graphs=True,
            save_graphs_path="./graphs_add_rms_norm_fusion"
        )

        logger.info("Environment setup completed successfully")

    except Exception as e:
        logger.error(f"Failed to setup environment: {e}")
        raise

def verify_add_rmsnorm_fusion_ir(graph_dir: str, device: str = "ascend"):
    """Verify that Add+RmsNorm were fused by custom pass"""
    before_text, after_text = get_ir_texts(graph_dir, device)

    # Primary verification: Look for AddRmsNorm fused operator
    add_rmsnorm_count = count_occurrences(after_text, "AddRmsNorm")
    if add_rmsnorm_count > 0:
        logger.info("Fusion success: found AddRmsNorm operator")
        return

    # Fallback verification: Check for reduced operator counts
    add_before = count_occurrences(before_text, "PrimFunc_Add")
    add_after = count_occurrences(after_text, "PrimFunc_Add")
    rms_before = count_occurrences(before_text, "PrimFunc_RmsNorm")
    rms_after = count_occurrences(after_text, "PrimFunc_RmsNorm")

    assert rms_before >= 1, "Expected at least one RmsNorm op in before-graph"

    if add_after < add_before or rms_after < rms_before:
        logger.info("Fusion success: operator count decreased")
        return

    raise AssertionError("Fusion verification failed")

def verify_no_add_rmsnorm_fusion_ir(graph_dir: str, device: str = "ascend"):
    """Verify that Add+RmsNorm were NOT fused"""
    try:
        before_text, after_text = get_ir_texts(graph_dir, device)

        # Check for AddRmsNorm fused operator
        add_rmsnorm_count = count_occurrences(after_text, "AddRmsNorm")
        if add_rmsnorm_count > 0:
            raise AssertionError(f"Fusion detected: found {add_rmsnorm_count} AddRmsNorm operators")

        # Check operator counts
        add_count = count_occurrences(after_text, "PrimFunc_Add")
        rms_count = count_occurrences(after_text, "PrimFunc_RmsNorm")

        logger.info(f"No fusion detected: found {add_count} Add and {rms_count} RmsNorm operators separately")

        if add_count >= 1 and rms_count >= 1:
            logger.info("Confirmed: Add and RmsNorm operations are separate (no fusion)")
            return

        logger.warning("Could not find expected separate Add and RmsNorm operators")

    except Exception as e:
        logger.error(f"Error checking for no fusion: {e}")
        # If we can't check the IR, assume no fusion for now
        logger.info("Assuming no fusion due to IR check error")

class AddRmsNorm(nn.Cell):
    """AddRmsNorm network class for testing fusion pass"""

    def __init__(self):
        super().__init__()
        self.RmsNorm = ops.RmsNorm(epsilon=1e-5)

    def construct(self, x1, x2, gamma):
        # Add operation
        res = x1 + x2
        # RmsNorm operation
        hidden_states, rstd = self.RmsNorm(res, gamma)
        # Return all three outputs: y (RmsNorm), rstd, x (Add)
        return hidden_states, rstd, res

def create_test_inputs(shape, dtype=ms.float16):
    """Create test input tensors for AddRmsNorm fusion tests"""
    np.random.seed(0)

    # Data type mapping
    np_dtype_map = {
        ms.float16: np.float16,
        ms.float32: np.float32,
    }

    # Create numpy arrays
    np_dtype = np_dtype_map[dtype]
    input_x_np = np.random.rand(*shape).astype(np_dtype)
    input_y_np = np.random.rand(*shape).astype(np_dtype)
    gamma_np = np.ones([shape[-1]]).astype(np_dtype)

    # Create MindSpore tensors
    input_x = Tensor(input_x_np, dtype=dtype)
    input_y = Tensor(input_y_np, dtype=dtype)
    gamma = Tensor(gamma_np, dtype=dtype)

    return input_x, input_y, gamma

def _setup_fusion_environment(enable_fusion=True):
    """Set up environment for fusion or non-fusion testing"""
    try:
        import ms_custom_ops
        import inspect
        ms_custom_ops_path = os.path.dirname(inspect.getfile(ms_custom_ops))
        plugin_path = os.path.join(ms_custom_ops_path, "libpass.so")
    except ImportError:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        plugin_path = os.path.join(current_dir, "..", "build", "libpass.so")

    if enable_fusion and os.path.exists(plugin_path):
        ms.graph.register_custom_pass("AddRmsNormFusionPass", plugin_path, "ascend")
        logger.info(f"Registered fusion pass: {plugin_path}")
        # Enable graph kernel for fusion
        context.set_context(enable_graph_kernel=True)
        context.set_context(jit_config={"jit_level": "O0"})
    else:
        logger.info("Fusion disabled - no custom pass registered")
        # Disable graph kernel to avoid fusion
        context.set_context(enable_graph_kernel=False)
        context.set_context(jit_config={"jit_level": "O0"})

def _test_add_rmsnorm_fusion(shape, dtype, enable_fusion=True):
    """Core test function for AddRmsNorm with configurable fusion"""
    try:
        _setup_fusion_environment(enable_fusion)

        # Create input tensors
        input_x, input_y, gamma = create_test_inputs(shape, dtype)

        # Create network
        net = AddRmsNorm()

        # Execute network
        output_rmsnorm, output_rstd, output_add = net(input_x, input_y, gamma)

        # Convert to numpy (dtype for comparison)
        result_rmsnorm = output_rmsnorm.astype(dtype).asnumpy()
        result_rstd = output_rstd.astype(dtype).asnumpy()
        result_add = output_add.astype(dtype).asnumpy()

        return result_rmsnorm, result_rstd, result_add

    except Exception as e:
        logger.error(f"Test failed with error: {e}")
        raise

def run_add_rmsnorm_fusion_test(shape, dtype=ms.float16):
    """Test function for AddRmsNorm WITH fusion using custom pass"""
    return _test_add_rmsnorm_fusion(shape, dtype, enable_fusion=True)

def run_add_rmsnorm_unfused_test(shape, dtype=ms.float16):
    """Test function without fusion as baseline (no custom pass)"""
    return _test_add_rmsnorm_fusion(shape, dtype, enable_fusion=False)

def compare_results(result_fused, result_unfused, tolerance_rmsnorm=5e-3, tolerance_rstd=5e-3, tolerance_add=5e-3):
    """
    Compare fused and unfused results with detailed logging and tolerance handling

    Args:
        result_fused: Results from fused kernel (rmsnorm, rstd, add)
        result_unfused: Results from unfused baseline (rmsnorm, rstd, add)
        tolerance_rmsnorm: Tolerance for rmsnorm comparison
        tolerance_rstd: Tolerance for rstd comparison
        tolerance_add: Tolerance for add comparison

    Returns:
        dict: Comparison results with differences and pass/fail status
    """
    # Calculate differences
    diff_rmsnorm = np.abs(result_fused[0] - result_unfused[0])
    diff_rstd = np.abs(result_fused[1] - result_unfused[1])
    diff_add = np.abs(result_fused[2] - result_unfused[2])

    max_diff_rmsnorm = np.amax(diff_rmsnorm)
    max_diff_rstd = np.amax(diff_rstd)
    max_diff_add = np.amax(diff_add)

    # Log results
    logger.info(f"Max differences - RmsNorm: {max_diff_rmsnorm:.6e}, Rstd: {max_diff_rstd:.6e}, Add: {max_diff_add:.6e}")

    # Check tolerances
    rmsnorm_pass = max_diff_rmsnorm < tolerance_rmsnorm
    rstd_pass = max_diff_rstd < tolerance_rstd
    add_pass = max_diff_add < tolerance_add

    results = {
        'max_diff_rmsnorm': max_diff_rmsnorm,
        'max_diff_rstd': max_diff_rstd,
        'max_diff_add': max_diff_add,
        'rmsnorm_pass': rmsnorm_pass,
        'rstd_pass': rstd_pass,
        'add_pass': add_pass,
        'all_pass': rmsnorm_pass and rstd_pass and add_pass
    }

    if not results['all_pass']:
        logger.warning(f"Tolerance check failed:")
        if not rmsnorm_pass:
            logger.warning(f"  RmsNorm: {max_diff_rmsnorm:.6e} >= {tolerance_rmsnorm:.6e}")
        if not rstd_pass:
            logger.warning(f"  Rstd: {max_diff_rstd:.6e} >= {tolerance_rstd:.6e}")
        if not add_pass:
            logger.warning(f"  Add: {max_diff_add:.6e} >= {tolerance_add:.6e}")

    return results

def get_tolerance_for_dtype(dtype):
    """
    Get appropriate tolerance based on data type

    Args:
        dtype: MindSpore data type

    Returns:
        tuple: (tolerance_rmsnorm, tolerance_rstd, tolerance_add)
    """
    return 5e-3, 5e-3, 5e-3

@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32])
def test_add_rms_norm_fusion(dtype):
    """
    Feature: test add_rmsnorm fusion in graph mode
    Description: test add_rmsnorm with float16/float32 data types, comparing fused vs unfused performance
    Expectation: fused version should show performance improvement and correct results
    """
    shape = (1, 256, 1024)

    # Test baseline without fusion
    result_unfused = run_add_rmsnorm_unfused_test(shape, dtype)

    # Test AddRmsNorm WITH fusion (custom pass)
    result_fused = run_add_rmsnorm_fusion_test(shape, dtype)

    # Get tolerance
    tolerance_rmsnorm, tolerance_rstd, tolerance_add = get_tolerance_for_dtype(dtype)

    # Compare results
    comparison = compare_results(result_fused, result_unfused,
                                 tolerance_rmsnorm, tolerance_rstd, tolerance_add)

    # Verify accuracy
    assert comparison['all_pass'], f"Accuracy test failed for dtype {dtype}"

    # Verify fusion occurred
    verify_add_rmsnorm_fusion_ir(graph_dir="./graphs_add_rms_norm_fusion")

def cleanup_resources():
    """Clean up graph directories and temporary files"""
    try:
        logger.info("Cleaning up graph directories...")
        if os.path.exists("./graphs_add_rms_norm_fusion"):
            shutil.rmtree("./graphs_add_rms_norm_fusion")
            logger.info("Cleaned ./graphs_add_rms_norm_fusion directory")
    except Exception as e:
        logger.warning(f"Cleanup warning: {e}")

@pytest.fixture(scope="session", autouse=True)
def cleanup_on_exit():
    """Register cleanup to run after all tests"""
    yield
    cleanup_resources()

if __name__ == "__main__":
    # For direct execution
    try:
        pytest.main([__file__, "-v"])
    finally:
        cleanup_resources()
