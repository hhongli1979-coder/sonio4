import re
import os
import json
from typing import Dict, Any, List, Tuple
from jinja2 import Template
import logging

from ai_kernel_generator import get_project_root
from ai_kernel_generator.utils.inductor_tools.tensor_dumper import TensorDumper

logger = logging.getLogger(__name__)

TEMPLATE_PATH = os.path.join(get_project_root(), "resources", "templates", "inductor_to_task.j2")


class CodeSplitter:
    """
    解析Inductor生成的Triton内核并生成可执行任务

    属性说明:
        inductor_code (str): 包含Triton内核的原始Inductor生成代码
        data_path (str): 存储张量元数据和中间文件的目录路径
        task_path (str): 生成任务文件的输出目录（默认为data_path）
    """

    def __init__(self, target_file: str, data_path: str, task_path: str = ""):
        self.target_file = target_file
        self.data_path = data_path
        self.task_path = task_path

    def identify_input_output_indexs(self, kernel_code: str) -> Tuple[List[str], List[int], List[int]]:
        """
        从内核参数中识别输入/输出张量索引

        参数:
            kernel_code (str): Triton内核函数代码

        返回:
            tuple: (张量名称列表, 输入索引列表, 输出索引列表)
        """
        try:
            # 从内核定义中提取函数参数
            param_match = re.search(r"def\s+\w+\s*\(([^)]+)\)", kernel_code)
            if not param_match:
                return [], [], []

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

        except Exception as e:
            logger.error(f"识别输入输出索引失败: {str(e)}")
            return [], [], []

    def parse_triton_kernels(self) -> Dict[str, Dict[str, Any]]:
        """
        从Inductor代码中提取Triton内核定义

        返回:
            Dict: {
                内核名称: {
                    "code": 内核实现代码,
                    "device": 目标设备类型,
                    "input_indexs": 输入参数索引,
                    "output_indexs": 输出参数索引,
                    "tensors": 张量名称列表
                }
            }
        """
        try:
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
                only_output_indexs = [x for x in output_indexs if x not in input_indexs]
                results[kernel_name] = {
                    "code": kernel_code,
                    "device": device_type,
                    "input_indexs": input_indexs,
                    "output_indexs": output_indexs,
                    "only_output_indexs": only_output_indexs,
                    "tensors": tensors
                }

            return results

        except Exception as e:
            logger.error(f"解析Triton内核失败: {str(e)}")
            return {}

    def parse_run_calls(self) -> Dict[str, Dict[str, str]]:
        """
        解析Inductor代码中的Triton内核执行调用

        返回:
            Dict: {
                内核名称: {
                    "param": 调用参数列表,
                    "grid": grid维度表达式
                }
            }

        注意:
            - 支持匹配单行和多行调用模式
            - 处理包含嵌套括号的参数列表
        """
        try:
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

        except Exception as e:
            logger.error(f"解析内核执行调用失败: {str(e)}")
            return {}

    def parse_metadata_json(self, name: str, input_params: list) -> Tuple[List[List[int]], List[str]]:
        """
        从JSON元数据文件加载张量形状和数据类型信息

        参数:
            name (str): 内核名称，用于构建元数据文件路径
            input_params (list): 输入参数名称列表，用于匹配元数据条目

        返回:
            tuple: (shapes, types) - 包含形状列表和数据类型列表的元组

        说明:
            1. 元数据文件路径格式: {data_path}/{name}/{name}_metadata.json
            2. 自动设置task_path为data_path如果未显式指定
            3. 参数名称需要添加.bin后缀才能匹配元数据中的键
        """
        shapes = []
        types = []

        try:
            # 构建元数据文件路径
            metadata_path = os.path.join(self.data_path, name, "metadata.json")

            # 元数据文件不存在时返回空结果
            if not os.path.exists(metadata_path):
                logger.warning(f"元数据文件不存在: {metadata_path}")
                return shapes, types

            # 加载JSON元数据
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            # 遍历输入参数匹配元数据条目
            for param in input_params:
                if param in metadata:
                    # 提取形状和数据类型
                    shapes.append(metadata[param]['shape'])
                    types.append(metadata[param]['dtype'])
                else:
                    logger.warning(f"参数 {param} 在元数据中未找到")

            return shapes, types

        except json.JSONDecodeError as e:
            logger.error(f"JSON解析错误: {metadata_path} - {str(e)}")
            return [], []
        except IOError as e:
            logger.error(f"文件操作错误: {metadata_path} - {str(e)}")
            return [], []
        except Exception as e:
            logger.error(f"解析元数据失败: {str(e)}")
            return [], []

    def run(self) -> None:
        """
        主执行流程：解析Inductor代码并生成可执行任务

        处理流程:
        1. 输入验证 → 2. 张量元数据导出 → 3. 内核解析 → 4. 模板渲染

        异常处理:
            - 空代码输入直接返回
            - 内核解析失败时记录错误日志
            - 文件操作错误抛出IOError
        """
        try:
            with open(self.target_file, "r", encoding="utf-8") as f:
                self.inductor_code = f.read()

            # 输入验证：检查inductor代码是否为空
            if not self.inductor_code:
                logger.warning("输入代码为空，跳过处理")
                return

            # 初始化张量导出器并运行（不保存二进制文件）
            dumper = TensorDumper(self.target_file, self.data_path, save_bin=False)
            dumper.run()

            # 解析所有Triton内核定义
            kernels = self.parse_triton_kernels()
            # 解析内核执行调用
            calls = self.parse_run_calls()

            # 加载Jinja2模板文件
            with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
                template_content = f.read()
            template = Template(template_content)

            # 遍历所有解析到的内核
            for name, kernel_info in kernels.items():
                # 获取对应的执行调用信息
                call_info = calls.get(name)
                if not call_info:
                    logger.warning(f"内核 {name} 缺少执行调用信息，跳过")
                    continue

                # 提取输入输出参数索引
                param = call_info["param"]
                grid = call_info["grid"]
                input_param = [param[i] for i in kernel_info["input_indexs"]]
                output_param = [param[i] for i in kernel_info["output_indexs"]]
                only_output_param = [param[i] for i in kernel_info["only_output_indexs"]]

                # 加载输入输出张量元数据
                input_shapes, input_dtypes = self.parse_metadata_json(name, input_param)
                output_shapes, output_dtypes = self.parse_metadata_json(name, output_param)

                # 使用模板生成可执行代码
                rendered_code = template.render(
                    name=name,
                    device=kernel_info['device'],
                    code=kernel_info['code'],
                    param=param,
                    grid=grid,
                    input_tensors=input_param,
                    output_tensors=output_param,
                    only_output_tensors=only_output_param,
                    input_shapes=input_shapes,
                    output_shapes=output_shapes,
                    input_dtypes=input_dtypes,
                    output_dtypes=output_dtypes
                )

                # 设置任务输出路径（如果未指定则使用data_path）
                task_file = self.task_path if self.task_path else os.path.join(self.data_path, name)
                # 写入生成的任务文件
                task_file = os.path.join(task_file, name + "_triton.py")
                with open(task_file, "w", encoding="utf-8") as f:
                    f.write(rendered_code)
                    
                logger.info(f"拆分后的triton已保存到 {task_file}")

        except Exception as e:
            logger.error(f"处理内核 {name} 失败: {str(e)}")
            return
