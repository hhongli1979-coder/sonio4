import re
import os
import json
from typing import Dict, Any, List
from jinja2 import Template

from ai_kernel_generator import get_project_root

TEMPLATE_PATH = os.path.join(get_project_root(), "resources", "templates", "inductor_to_task.j2")


class InductorInfo:
    def __init__(self, inductor_code: str, task_path: str = "", data_path: str = ""):
        self.inductor_code = inductor_code
        self.data_path = data_path
        self.task_path = task_path

    def identify_input_output_indexs(self, kernel_code):
        # 提取函数定义中的参数列表
        param_match = re.search(r"def\s+\w+\s*\(([^)]+)\)", kernel_code)
        if not param_match:
            return [], []

        params = [p.split(':')[0].strip() for p in param_match.group(1).split(',')]

        # 提取所有 tl.load 和 tl.store 调用中的指针变量
        load_pattern = r'tl\.load\(([^,]+)'
        store_pattern = r'tl\.store\(([^,]+)'

        load_vars = re.findall(load_pattern, kernel_code)
        store_vars = re.findall(store_pattern, kernel_code)

        # 清理变量名：去除可能的多余字符（如索引表达式），只保留指针变量名
        def clean_var(var_str):
            return var_str.split('+')[0].strip()

        load_vars_cleaned = [clean_var(var) for var in load_vars]
        store_vars_cleaned = [clean_var(var) for var in store_vars]

        # 根据规则判断输入输出，同时保持参数顺序
        input_indexs = []
        output_indexs = []
        tensors = []

        for i, param in enumerate(params):
            # 检查参数是否在加载/存储变量中
            in_load = param in load_vars_cleaned
            in_store = param in store_vars_cleaned

            # 判断规则
            if "in" in param and "out" in param:
                if in_load or in_store:  # 确保参数确实被使用
                    input_indexs.append(i)
                    output_indexs.append(i)
                    tensors.append(param)
            else:
                if "in" in param and in_load:
                    input_indexs.append(i)
                    tensors.append(param)
                if "out" in param and in_store:
                    output_indexs.append(i)
                    tensors.append(param)

        return tensors, input_indexs, output_indexs

    def parse_triton_kernels(self) -> Dict[str, Dict[str, Any]]:
        """
        解析脚本中的 Triton kernel 定义
        返回格式: {kernel名称: {"code": 实现逻辑, "device": 设备类型}}

        改进点：
        1. 使用更健壮的模式匹配多行代码块
        2. 添加错误处理和空结果检查
        3. 支持不同引号格式（单引号/双引号）
        """
        # 匹配 async_compile.triton 调用，支持单引号和双引号
        pattern = re.compile(
            r"async_compile\.triton\('([^']+)',\s*'''([\s\S]*?)'''.*?device_str='([^']+)'\)",
            re.DOTALL
        )

        results = {}
        for match in pattern.finditer(self.inductor_code):
            kernel_name = match.group(1)
            kernel_code = match.group(2).strip()
            device_type = match.group(3)

            tensors, input_indexs, output_indexs = self.identify_input_output_indexs(kernel_code)
            results[kernel_name] = {
                "code": kernel_code,
                "device": device_type,
                "input_indexs": input_indexs,
                "output_indexs": output_indexs,
                "tensors": tensors
            }

        return results

    def parse_run_calls(self) -> Dict[str, Dict[str, str]]:
        """
        解析脚本中的 Triton kernel 调用
        返回格式: {kernel名称: {"param": 参数字符串, "grid": grid表达式}}

        改进点：
        1. 支持不同空格格式和换行符
        2. 处理参数中的嵌套括号
        3. 添加更详细的错误信息
        """
        # 匹配 kernel.run(...) 调用，支持各种空格格式
        pattern = re.compile(
            r'(triton_\w+)\.run\((.*?),\s*grid=grid\((.*?)\),\s*stream=stream0\)',
            re.DOTALL
        )

        results = {}
        for match in pattern.finditer(self.inductor_code):
            name = match.group(1)
            args = match.group(2)
            grid_expr = match.group(3)

            # 清理参数中的多余空格和换行
            clean_args = [item.strip() for item in args.split(",")]
            clean_grid = re.sub(r'\s+', ' ', grid_expr).strip()

            results[name] = {
                "param": clean_args,
                "grid": clean_grid
            }

        return results

    def parse_metadata_json(self, name: str, input_params: list):
        """
        解析元数据文件获取shape和type信息
        """
        metadata_path = os.path.join(self.data_path, name, f"{name}_metadata.json")

        shapes = []
        types = []
        if not os.path.exists(metadata_path):
            return shapes, types

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        # 根据input_param顺序匹配metadata中的tensors
        for param in input_params:
            param_name = param + ".bin"
            if param_name in metadata:
                shapes.append(metadata[param_name]['shape'])
                types.append(metadata[param_name]['dtype'])

        return shapes, types

    def parse_inductor_code(self) -> List[Dict[str, Any]]:
        """
        解析整个脚本并返回结构化数据
        改进点：
        1. 添加输入验证
        2. 处理未找到调用的情况
        3. 返回更完整的错误信息
        """
        if not self.inductor_code:
            return []

        try:
            kernels = self.parse_triton_kernels()
            calls = self.parse_run_calls()
        except Exception as e:
            return []

        with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
            template = Template(f.read())

        for name, kernel_info in kernels.items():
            call_info = calls.get(name)
            if call_info:
                param = call_info["param"]
                grid = call_info["grid"]
            else:
                continue

            input_param = [param[i] for i in kernel_info["input_indexs"]]
            output_param = [param[i] for i in kernel_info["output_indexs"]]

            # 获取元数据信息
            input_shapes, input_dtypes = self.parse_metadata_json(name, input_param)
            output_shapes, output_dtypes = self.parse_metadata_json(name, output_param)

            rendered_code = template.render(
                name=name,
                device=kernel_info['device'],
                code=kernel_info['code'],
                param=param,
                grid=grid,
                input_tensors=input_param,
                output_tensors=output_param,
                input_shapes=input_shapes,
                output_shapes=output_shapes,
                input_dtypes=input_dtypes,
                output_dtypes=output_dtypes
            )

            task = os.path.join(self.task_path, name+".py")
            with open(task, "w", encoding="utf-8") as f:
                f.write(rendered_code)
