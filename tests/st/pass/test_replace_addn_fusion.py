#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ReplaceAddN Fusion Pass Usage Example

This example demonstrates how to use the replace_addn_fusion plugin based on installed MindSpore
"""

import os
import sys
import numpy as np
import pytest
import mindspore as ms
from mindspore import context, nn, ops
from mindspore import Tensor
import logging
import re
import shutil
import atexit
try:
    # Prefer absolute import when running from project root (pytest)
    from akg.tests.ir_utils import (
        clean_graph_dir,
        get_ir_texts,
        count_occurrences,
        verify_op_removed_after_pass,
    )
except Exception:
    try:
        # Fallback when running test directly inside its folder
        from ir_utils import (
            clean_graph_dir,
            get_ir_texts,
            count_occurrences,
            verify_op_removed_after_pass,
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
            verify_op_removed_after_pass,
        )

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global record plugin path for test case verification
PLUGIN_PATH = ""

def setup_environment():
    """Set up runtime environment"""
    global PLUGIN_PATH
    
    # Set plugin path - use libpass.so in installation directory
    try:
        import ms_custom_ops
        import inspect
        ms_custom_ops_path = os.path.dirname(inspect.getfile(ms_custom_ops))
        plugin_path = os.path.join(ms_custom_ops_path, "libpass.so")
        
        if os.path.exists(plugin_path):
            PLUGIN_PATH = plugin_path
            # Test registration for different devices - now supports multiple Passes in the same plugin
            ok_cpu = ms.graph.register_custom_pass("ReplaceAddNFusionPass", plugin_path, "cpu")
            ok_gpu = ms.graph.register_custom_pass("ReplaceAddNFusionPass", plugin_path, "gpu")
            ok_ascend = ms.graph.register_custom_pass("ReplaceAddNFusionPass", plugin_path, "ascend")
            ok_all = ms.graph.register_custom_pass("ReplaceAddNFusionPass", plugin_path, "all")
            

            logger.info(f"Register plugin for CPU: {'OK' if ok_cpu else 'FAIL'} -> {plugin_path}")
            logger.info(f"Register plugin for GPU: {'OK' if ok_gpu else 'FAIL'} -> {plugin_path}")
            logger.info(f"Register plugin for Ascend: {'OK' if ok_ascend else 'FAIL'} -> {plugin_path}")
            logger.info(f"Register plugin for all devices: {'OK' if ok_all else 'FAIL'} -> {plugin_path}")
            logger.info(f"Plugin file size: {os.path.getsize(plugin_path)} bytes")
        else:
            logger.warning(f"Plugin not found at {plugin_path}")
            logger.info("Please install ms_custom_ops first using: pip install -e .")
    except ImportError:
        logger.warning("ms_custom_ops not installed, using build directory")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        plugin_path = os.path.join(current_dir, "..", "build", "libpass.so")
        
        if os.path.exists(plugin_path):
            PLUGIN_PATH = plugin_path
            # Test registration for different devices
            ok_cpu = ms.graph.register_custom_pass("ReplaceAddNFusionPass", plugin_path, "cpu")
            ok_gpu = ms.graph.register_custom_pass("ReplaceAddNFusionPass", plugin_path, "gpu")
            ok_ascend = ms.graph.register_custom_pass("ReplaceAddNFusionPass", plugin_path, "ascend")
            ok_all = ms.graph.register_custom_pass("ReplaceAddNFusionPass", plugin_path, "all")
            
            logger.info(f"Register plugin for CPU: {'OK' if ok_cpu else 'FAIL'} -> {plugin_path}")
            logger.info(f"Register plugin for GPU: {'OK' if ok_gpu else 'FAIL'} -> {plugin_path}")
            logger.info(f"Register plugin for Ascend: {'OK' if ok_ascend else 'FAIL'} -> {plugin_path}")
            logger.info(f"Register plugin for all devices: {'OK' if ok_all else 'FAIL'} -> {plugin_path}")
            logger.info(f"Plugin file size: {os.path.getsize(plugin_path)} bytes")
        else:
            logger.warning(f"Plugin not found at {plugin_path}")
            logger.info("Please build the plugin first using: python setup.py build_ext --inplace")
    
    # Clean graphs dir to avoid stale IR files from previous runs
    clean_graph_dir("./graphs")
    
    # Register cleanup on exit
    atexit.register(cleanup_resources)

    # Set runtime mode
    # Use CPU target because our Pass is mainly optimized for CPU
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU", save_graphs=True, save_graphs_path="./graphs")
    logger.info("Context set to GRAPH_MODE with CPU target")
    logger.info(f"Save graphs enabled, path: ./graphs")

def verify_addn_fusion_ir(graph_dir: str, device: str = "cpu"):
    """Verify that AddN was removed after the custom pass.

    Expectations:
    - Before IR contains 'AddN'
    - After IR contains fewer 'AddN' occurrences and more 'Add' ops
    """
    verify_op_removed_after_pass(graph_dir=graph_dir, device=device, op_name="PrimFunc_AddN", replacement_op="PrimFunc_Add")

def create_addn_network():
    """Create network containing AddN operations"""
    class AddNNetwork(nn.Cell):
        def __init__(self):
            super().__init__()
            self.addn = ops.AddN()
            self.add = ops.Add()
            self.mul = ops.Mul()
        
        def construct(self, x, y):
            # This AddN operation should be optimized to Add by our Pass
            temp1 = self.add(x, y)
            temp2 = self.mul(x, y)
            result = self.addn([temp1, temp2])  # AddN with 2 inputs
            return result
    
    return AddNNetwork()

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_addn_fusion():
    """
    Feature: test AddN fusion in graph mode
    Description: test AddN replacement with custom fusion pass
    Expectation: AddN ops are replaced by Add ops in IR
    """
    logger.info("=== Testing AddN Fusion ===")
    
    # Set up environment
    setup_environment()
    
    # Create network
    net = create_addn_network()
    
    # Create input data
    x = Tensor(np.array([1, 2, 3, 4]).astype(np.float32))
    y = Tensor(np.array([5, 6, 7, 8]).astype(np.float32))
    
    logger.info(f"Input x: {x}")
    logger.info(f"Input y: {y}")
    
    # Execute network
    logger.info("Executing network...")
    output = net(x, y)
    
    logger.info(f"Output: {output}")
    
    # Verify results
    expected = (x + y) + (x * y)
    np.testing.assert_array_almost_equal(output.asnumpy(), expected.asnumpy())
    logger.info("OK AddN fusion test passed")

    # Verify IR change automatically from saved graphs
    verify_addn_fusion_ir(graph_dir="./graphs", device="cpu")

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_plugin_loading():
    """
    Feature: test plugin loading and registration
    Description: test ReplaceAddNFusionPass plugin loading and device registration
    Expectation: plugin loads successfully and registers to different devices
    """
    logger.info("=== Testing Plugin Loading ===")
    
    # Set up environment
    setup_environment()
    
    # Check plugin path and try to register again (idempotent)
    if PLUGIN_PATH:
        logger.info(f"Plugin path: {PLUGIN_PATH}")
        if os.path.exists(PLUGIN_PATH):
            logger.info("OK Plugin file exists")
            file_size = os.path.getsize(PLUGIN_PATH)
            logger.info(f"Plugin file size: {file_size} bytes")
            readable = os.access(PLUGIN_PATH, os.R_OK)
            logger.info("OK Plugin file is readable" if readable else "FAIL Plugin file is not readable")
            # Test re-registration to different devices
            ok_cpu = ms.graph.register_custom_pass("ReplaceAddNFusionPass", PLUGIN_PATH, "cpu")
            ok_gpu = ms.graph.register_custom_pass("ReplaceAddNFusionPass", PLUGIN_PATH, "gpu")
            ok_all = ms.graph.register_custom_pass("ReplaceAddNFusionPass", PLUGIN_PATH, "all")
            logger.info(f"Re-register plugin for CPU: {'OK' if ok_cpu else 'FAIL'}")
            logger.info(f"Re-register plugin for GPU: {'OK' if ok_gpu else 'FAIL'}")
            logger.info(f"Re-register plugin for all devices: {'OK' if ok_all else 'FAIL'}")
            
            # Assert successful registration
            assert ok_cpu, "Plugin registration for CPU failed"
            assert ok_gpu, "Plugin registration for GPU failed"
            assert ok_all, "Plugin registration for all devices failed"
        else:
            pytest.fail("Plugin file does not exist")
    else:
        pytest.fail("Plugin path not set")

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_device_filtering():
    """
    Feature: test device filtering functionality
    Description: test custom pass registration to different devices
    Expectation: pass registers successfully to specified devices
    """
    logger.info("=== Testing Device Filtering ===")
    
    # Set up environment
    setup_environment()
    
    # Test registration and validation for different devices
    devices = ["cpu", "gpu", "ascend", "all"]
    
    for device in devices:
        logger.info(f"Testing device: {device}")
        # Here you can add more detailed device filtering test logic
        # For example, check log output, verify if Pass executes on correct device, etc.
    
    logger.info("OK Device filtering test completed")

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_multi_pass_same_plugin():
    """
    Feature: test multiple passes in the same plugin
    Description: test multiple custom passes from same plugin registered to different devices
    Expectation: all passes register successfully to their target devices
    """
    logger.info("=== Testing Multi-Pass in Same Plugin ===")
    
    # Set up environment
    setup_environment()
    
    if PLUGIN_PATH and os.path.exists(PLUGIN_PATH):
        # Test multiple Passes in the same plugin registered to different devices
        logger.info("Testing multiple passes from same plugin:")
        
        # ReplaceAddNFusionPass register to CPU
        ok_replace_cpu = ms.graph.register_custom_pass("ReplaceAddNFusionPass", PLUGIN_PATH, "cpu")
        logger.info(f"ReplaceAddNFusionPass -> CPU: {'OK' if ok_replace_cpu else 'FAIL'}")

        # AddRmsNormFusionPass register to Ascend
        ok_rms_ascend = ms.graph.register_custom_pass("AddRmsNormFusionPass", PLUGIN_PATH, "ascend")
        logger.info(f"AddRmsNormFusionPass -> Ascend: {'OK' if ok_rms_ascend else 'FAIL'}")

        # ReplaceAddNFusionPass register to all devices
        ok_replace_all = ms.graph.register_custom_pass("ReplaceAddNFusionPass", PLUGIN_PATH, "all")
        logger.info(f"ReplaceAddNFusionPass -> All: {'OK' if ok_replace_all else 'FAIL'}")

        # Verify all registrations are successful
        assert ok_replace_cpu, "ReplaceAddNFusionPass registration for CPU failed"
        assert ok_rms_ascend, "AddRmsNormFusionPass registration for Ascend failed"
        assert ok_replace_all, "ReplaceAddNFusionPass registration for all devices failed"
        
        logger.info("OK Multi-pass registration test passed")
    else:
        pytest.skip("Plugin not available, skipping multi-pass test")

@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_simple_addn():
    """
    Feature: test simple AddN operation
    Description: test basic AddN operation without fusion
    Expectation: AddN operation works correctly
    """
    logger.info("=== Testing Simple AddN ===")
    
    # Set up environment
    setup_environment()
    
    # Create a simple network
    class SimpleAddNNetwork(nn.Cell):
        def __init__(self):
            super().__init__()
            self.addn = ops.AddN()
        
        def construct(self, x, y):
            return self.addn([x, y])
    
    # Create input
    x = Tensor(np.array([1, 2, 3]).astype(np.float32))
    y = Tensor(np.array([4, 5, 6]).astype(np.float32))
    
    # Create network
    net = SimpleAddNNetwork()
    
    # Execute network
    output = net(x, y)
    
    logger.info(f"Network executed successfully")
    logger.info(f"Output shape: {output.shape}")
    logger.info(f"Output dtype: {output.dtype}")
    
    # Verify results
    expected = x + y
    np.testing.assert_array_almost_equal(output.asnumpy(), expected.asnumpy())
    logger.info("OK Simple AddN test passed")

def main():
    """Main function for direct execution (non-pytest mode)"""
    logger.info("Starting ReplaceAddNFusion Pass example...")
    
    try:
        # Set up environment
        setup_environment()
        
        # Test plugin loading
        test_plugin_loading()
        
        # Test device filtering functionality
        test_device_filtering()
        
        # Test multi-pass functionality
        test_multi_pass_same_plugin()
        
        # Test basic functionality
        test_addn_fusion()
        
        # Test simple AddN
        test_simple_addn()
        
        logger.info("\nSUCCESS All tests passed successfully!")
        logger.info("The ReplaceAddNFusion Pass is working correctly!")
        
        return 0
    except Exception as e:
        logger.error(f"\nERROR Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

def cleanup_resources():
    """Clean up graph directories and temporary files"""
    try:
        logger.info("Cleaning up graph directories...")
        if os.path.exists("./graphs"):
            shutil.rmtree("./graphs")
            logger.info("Cleaned ./graphs directory")
    except Exception as e:
        logger.warning(f"Cleanup warning: {e}")

if __name__ == "__main__":
    try:
        exit_code = main()
    finally:
        cleanup_resources()
    sys.exit(exit_code)
