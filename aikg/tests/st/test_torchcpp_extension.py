#!/usr/bin/env python3
"""
测试 PyTorch C++ Extension 的基本功能
这个脚本用于验证 C++ 扩展是否能正确编译和运行
"""

import os
import sys
import torch
from torch.utils.cpp_extension import load as load_ext

def test_cpp_extension():
    """测试 C++ 扩展的编译和运行"""
    print("开始测试 PyTorch C++ Extension...")
    
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    cpp_file = os.path.join(current_dir, "../resources/relu_op/relu_torchcpp.cpp")
    
    if not os.path.exists(cpp_file):
        print(f"错误: 找不到 C++ 源文件: {cpp_file}")
        return False
    
    try:
        print("正在编译 C++ 扩展...")
        
        # 设置编译标志
        extra_cflags = ['-O3']
        
        # 尝试使用 load_ext (需要 ninja)
        try:
            ext_module = load_ext(
                name="test_relu_extension",
                sources=[cpp_file],
                extra_cflags=extra_cflags,
                verbose=True
            )
            print("C++ 扩展使用 load_ext 编译成功!")
        except RuntimeError as e:
            if 'Ninja is required' in str(e):
                print("Ninja 未安装，尝试使用 load_inline (setuptools)...")
                try:
                    from torch.utils.cpp_extension import load_inline
                    with open(cpp_file, 'r') as f:
                        cpp_source = f.read()
                    ext_module = load_inline(
                        name="test_relu_extension_inline",
                        cpp_sources=[cpp_source],
                        extra_cflags=extra_cflags,
                        verbose=True
                    )
                    print("C++ 扩展使用 load_inline 编译成功!")
                except Exception as e2:
                    print(f"setuptools 编译也失败: {e2}")
                    print("\n解决方案:")
                    print("1. 安装 ninja: conda install ninja 或 pip install ninja")
                    print("2. 或者确保系统有完整的 C++ 编译环境")
                    return False
            else:
                raise e
        
        # 检查是否导出了期望的函数
        if not hasattr(ext_module, 'relu_torchcpp_torch'):
            print("错误: C++ 扩展未导出 'relu_torchcpp_torch' 函数")
            available_funcs = [name for name in dir(ext_module) if not name.startswith('_')]
            print(f"可用的函数: {available_funcs}")
            return False
        
        print("找到 'relu_torchcpp_torch' 函数")
        
        # 测试函数调用
        print("测试函数调用...")
        relu_func = getattr(ext_module, 'relu_torchcpp_torch')
        
        # 创建测试输入
        x = torch.randn(10, 10, dtype=torch.float32)
        print(f"输入张量形状: {x.shape}, 数据类型: {x.dtype}")
        
        # 调用 C++ 函数
        output = relu_func(x)
        print(f"输出张量形状: {output.shape}, 数据类型: {output.dtype}")
        
        # 验证输出
        expected = torch.relu(x)
        if torch.allclose(output, expected, atol=1e-6):
            print("✓ 输出结果正确!")
        else:
            print("✗ 输出结果不正确!")
            print(f"最大误差: {torch.max(torch.abs(output - expected))}")
            return False
        
        # 测试 float16
        print("测试 float16 数据类型...")
        x_half = x.half()
        output_half = relu_func(x_half)
        expected_half = torch.relu(x_half)
        
        if torch.allclose(output_half, expected_half, atol=1e-3):
            print("✓ float16 输出结果正确!")
        else:
            print("✗ float16 输出结果不正确!")
            return False
        
        print("所有测试通过!")
        return True
        
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_cpp_extension()
    sys.exit(0 if success else 1)
