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

import importlib.util
import sys
import os
import contextlib
import torch
import json
import numpy as np
import ast
import shutil
import time
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

class TensorDump:
    def __init__(self, target_file: str, output_dir: str, save_bin: bool = False):
        self.target_file = target_file
        self.output_dir = output_dir
        self.save_bin = save_bin
        self.variable_names = defaultdict(list)
        self.original_run_methods = {}
        self.kernel_call_counters = defaultdict(int)
        self.module = None
    
        self.initialize(target_file)

    def initialize(self, target_file):
        """初始化转储器"""
        if not os.path.exists(target_file):
            raise FileNotFoundError(f"File not found: {target_file}")

        # 准备输出目录
        self.prepare_output_directory()
        # 导入模块
        logger.info(f"Importing: {target_file}")
        module_name = os.path.splitext(os.path.basename(target_file))[0] 
        self.module = self.import_module_from_path(module_name, target_file)
        if self.module is None:
            raise ImportError(f"Failed to import: {target_file}")
        # 查找内核
        kernel_names = [name for name in dir(self.module) if name.startswith('triton_')]
        logger.info(f"Found {len(kernel_names)} triton kernels")
        # 提取变量名
        self.extract_variable_names_from_code()

    def prepare_output_directory(self):
        """准备输出目录，清空旧内容"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        else:
            for item in os.listdir(self.output_dir):
                item_path = os.path.join(self.output_dir, item)
                if os.path.isfile(item_path):
                    os.remove(item_path)
                else:
                    shutil.rmtree(item_path)

    def save_tensor(self, kernel_name, variables, call_index):
        """保存张量数据"""
        if kernel_name not in self.variable_names:
            raise ValueError(f"Kernel {kernel_name} not found in variable names")
        if call_index >= len(self.variable_names[kernel_name]):
            raise ValueError(f"Call index {call_index} exceeds kernel call count")

        # 创建内核目录
        kernel_dir = os.path.join(self.output_dir, kernel_name)
        os.makedirs(kernel_dir, exist_ok=True)

        # 保存元数据
        metadata_path = os.path.join(kernel_dir, "metadata.json")
        metadata = {}
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse metadata file: {metadata_path}")
        
        # 获取变量名列表
        var_names = self.variable_names[kernel_name][call_index]
        
        # 保存张量数据
        tensor_count = 0
        for i, value in enumerate(variables):
            if isinstance(value, torch.Tensor):
                # 使用原变量名
                var_name = var_names[i]
                try:
                    # 记录元数据
                    metadata[var_name] = {
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
                    }

                    if self.save_bin:
                        file_name = f"{var_name}.bin"
                        file_path = os.path.join(kernel_dir, file_name)

                        # 确保张量在CPU上
                        if value.is_cuda or value.device.type == "npu":
                            value = value.cpu()
                        # 保存二进制数据
                        tensor_data = value.detach().numpy()
                        with open(file_path, "wb") as f:
                            np.save(f, tensor_data, allow_pickle=False)
                    logger.info(f"Saving tensor {var_name}: shape={value.shape}, dtype={value.dtype}")
                    tensor_count += 1
                except Exception as e:
                    raise RuntimeError(f"Failed to save tensor {var_name}: {e}")
        # 保存元数据
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    @contextlib.contextmanager
    def intercept_kernels(self):
        """临时替换triton kernel的run方法，在内核执行后保存张量"""
        # 保存原始run方法
        for name, obj in self.module.__dict__.items():
            if name.startswith("triton_") and hasattr(obj, "run"):
                self.original_run_methods[name] = obj.run
        
        # 创建替换方法
        def make_wrapper(kernel_name, original_run):
            def wrapper(*args, **kwargs):
                # 1. 获取调用索引
                call_index = self.kernel_call_counters[kernel_name]
                self.kernel_call_counters[kernel_name] += 1

                # 2. 确保设备同步
                if torch.npu.is_available():
                    torch.npu.synchronize()
                
                # TODO
                # 既是输入又是输出的tensor在run执行前也应保存数据

                # 3. 执行原始run方法
                result = original_run(*args, **kwargs)

                # 4. 再次同步确保内核完成
                if torch.npu.is_available():
                    torch.npu.synchronize()

                # 5. 保存张量数据
                self.save_tensor(kernel_name, args, call_index)

                return result
            return wrapper
        
        #替换run方法
        for name, original_run in self.original_run_methods.items():
            self.module.__dict__[name].run = make_wrapper(name, original_run)

        try:
            yield
        finally:
            # 恢复原始run方法
            for name, original_run in self.original_run_methods.items():
                self.module.__dict__[name].run = original_run

    @staticmethod
    def import_module_from_path(module_name, module_path):
        """从路径导入模块"""
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None:
            raise ImportError(f"Failed to import module from path: {module_path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            raise ImportError(f"Failed to import module: {module_path}") from e
        return module
    
    def extract_variable_names_from_code(self):
        """从call函数中提取kernel调用和张量变量名"""
        with open(self.target_file, "r") as f:
            source_code = f.read()
        
        try:
            tree = ast.parse(source_code)
        except SyntaxError as e:
            raise SyntaxError(f"Syntax error in source code: {e}")
        
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "call":
                for stmt in node.body:
                    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                        call = stmt.value
                        if isinstance(call.func, ast.Attribute) and call.func.attr == "run" and isinstance(call.func.value, ast.Name):
                            kernel_name = call.func.value.id
                            
                            # 提取张量变量名
                            names = []
                            for arg in call.args:
                                if isinstance(arg, ast.Name):
                                    names.append(arg.id)
                                elif isinstance(arg, ast.Attribute):
                                    attr_chain = []
                                    current_arg = arg
                                    while isinstance(current_arg, ast.Attribute):
                                        attr_chain.append(current_arg.attr)
                                        current_arg = current_arg.value
                                    if isinstance(current_arg, ast.Name):
                                        attr_chain.append(current_arg.id)
                                    names.append(".".join(reversed(attr_chain)))
                            
                            # 注册到dumper
                            self.variable_names[kernel_name].append(names)
    
    def run(self):
        """执行模块并转储张量"""
        logger.info("Executing module with tensor dump...")
        try:
            with self.intercept_kernels():
                if hasattr(self.module, "benchmark_compiled_module"):
                    logger.info("Calling benchmark_compiled_module(times=1, repeat=1)")

                    # 确保NPU设备初始化
                    if torch.npu.is_available():
                        torch.npu.synchronize()
                    self.module.benchmark_compiled_module(times=1, repeat=1)
        except Exception as e:
            raise RuntimeError("Execution failed") from e
        
        # 最终同步确保所有操作完成
        if torch.npu.is_available():
            torch.npu.synchronize()
        
        logger.info(f"Execution completed! All kernel tensors saved to {self.output_dir}/")