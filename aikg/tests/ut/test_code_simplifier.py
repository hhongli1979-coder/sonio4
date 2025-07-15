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

import re
import pytest
import os
from pathlib import Path
from ai_kernel_generator.core.agent.utils.code_simplifier import CodeSimplifier
from ai_kernel_generator.utils.common_utils import ParserFactory

@pytest.mark.level0
@pytest.mark.parametrize("op_path", ["LPUBMHSXXVFQ7BDK3IAADV3T3CHA5H2FEZOFBYWLTFDGN66FMHGQ"])
def test_triton_to_ascendc_code_simplifier(op_path):
    home_path = Path.home()
    common_path = home_path / ".triton" / "cache" / op_path

    ascendc_file = ""
    triton_file = ""
    for root, _, files in os.walk(common_path):
        for file in files:
            if file.endswith(".ascendc"):
                ascendc_file = os.path.join(root, file)

            if file.endswith("_triton.py"):
                triton_file = os.path.join(root, file)

    with open(ascendc_file, "r", encoding="utf-8") as f:
        ascendc_code = f.read()

    if not triton_file:
        # 解析关联的mlir文件
        mlir_file = Path(ascendc_file).with_suffix('.mlir')
        if not mlir_file.exists():
            raise FileNotFoundError(f"MLIR文件 {mlir_file} 不存在")
                
        with open(mlir_file, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
            
        # 增强正则匹配精确度
        pattern = r'#loc = loc\("([^"]+)"'
        match = re.match(pattern, first_line)
        if not match:
            raise ValueError(f"MLIR文件首行格式错误: {first_line}")
        triton_file = match.group(1)

    with open(triton_file, "r", encoding="utf-8") as f:
        triton_code = f.read()
    
    # 初始化优化器
    simplifier = CodeSimplifier(simplified_code=ascendc_code, impl_type_code=triton_code,
                                simplified_type="AscendC", impl_type="triton",
                                model_config="deepseek_r1_default")
    
    # 执行优化
    simplified_code, _, _ = simplifier.run()
    parsed_result = ParserFactory.robust_parse(simplified_code, ParserFactory.get_code_parser())
    res_code = parsed_result.code
    
    file_path = common_path / "simplified_ascendc_code.ascendc"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(str(res_code))
