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

import os
import pytest
from ai_kernel_generator.core.agent.utils.triton2torch_converter import Triton2TorchConverter
from ai_kernel_generator.core.verifier.kernel_verifier import KernelVerifier
from ai_kernel_generator.config.config_validator import load_config
from ai_kernel_generator import get_project_root

@pytest.mark.level0
@pytest.mark.use_model
@pytest.mark.asyncio
async def test_triton2torch_converter():
    framework = "torch"
    dsl = "triton"
    backend = "ascend"
    arch = "ascend910b4"
    config = load_config(dsl)

    op_name = "op_name"
    triton_code_path = f"path/to/{op_name}/{op_name}_triton.py"
    with open(triton_code_path, "r", encoding="utf-8") as f:
        triton_code = f.read()

    convertor = Triton2TorchConverter(
        triton_code=triton_code,
        model_config=config.get("agent_model_config", {})
    )
    convertor_content, _, _ = await convertor.run()
    parsed_content = convertor.converter_parser.parse(convertor_content)
    torch_code = parsed_content.torch_code

    impl_func_name = "Model"
    template_path = os.path.join(get_project_root(), "resources", "templates", "inductor_kernel_verify_template.j2")

    verifier = KernelVerifier(
        op_name=op_name,
        framework_code=torch_code,
        framework=framework,
        dsl=dsl,
        backend=backend,
        arch=arch,
        impl_func_name=impl_func_name,
        template_path=template_path,
        config=config
    )
    task_info = {"coder_code": triton_code}
    verify_res, verify_log = verifier.run(task_info)
    assert verify_res, f"验证失败: {verify_log}"
