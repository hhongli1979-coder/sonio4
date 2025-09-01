import textwrap
from ai_kernel_generator import get_project_root
from ai_kernel_generator.config.config_validator import load_config
from ai_kernel_generator.core.verifier.kernel_verifier import KernelVerifier
from ai_kernel_generator.utils.common_utils import create_log_dir
device_id = 0
# op_name = "mingptnewgelu"
# op_name = "relu"
op_name = "matmul"

# framework = "numpy"
framework = "mindspore"
dsl = "air"
backend = "ascend"
arch = "ascend910b4"
config = load_config(dsl)  # unused
if framework == "mindspore":
    # op_task_file = f"{get_project_root()}/../../benchmark/kernelbench/mindspore/88_mingptnewgelu/88_mingptnewgelu_mindspore.py"
    op_task_file = f"{get_project_root()}/../../benchmark/kernelbench/mindspore/19_relu/19_relu_mindspore.py"
    op_task_file = f"{get_project_root()}/../../benchmark/kernelbench/mindspore/1_square_matrix_multiplication_/1_square_matrix_multiplication__mindspore.py"
elif framework == "numpy":
    op_task_file = f"{get_project_root()}/../../benchmark/kernelbench/numpy/88_mingptnewgelu/88_mingptnewgelu_numpy.py"
with open(op_task_file, "r", encoding="utf-8") as f:
    op_task_str = textwrap.dedent(f.read())
# 读取实现代码
kernel_path = f"{get_project_root()}/../../examples/air/matmul/aikg_kernelbench_1_square_matrix_multiplication_/Itask_00_S01_verify/aikg_kernelbench_1_square_matrix_multiplication__air.py"
# kernel_path = f"{get_project_root()}/../../examples/air/0827/20250827_010433/passed_cases/aikg_kernelbench_88_mingptnewgelu/Itask_23_S01_verify/aikg_kernelbench_88_relu_air.py"
# kernel_path = f"{get_project_root()}/../../examples/air/0827/20250827_010433/passed_cases/aikg_kernelbench_88_mingptnewgelu/Itask_23_S01_verify/aikg_kernelbench_88_mingptnewgelu_air.py"
with open(kernel_path, "r", encoding="utf-8") as f:
    kernel_code = f.read()

log_dir = create_log_dir(f'{op_name}_{framework}_{backend}_{arch}_{dsl}_profiling_test')
impl_func_name = f"{op_name}_{dsl}_{framework}"
verifier = KernelVerifier(
    op_name=op_name,
    framework_code=op_task_str,
    task_id="profiling_test_001",
    framework=framework,
    dsl=dsl,
    backend=backend,
    arch=arch,
    impl_func_name=impl_func_name,
    config=config
)
task_info = {}
task_info["coder_code"] = kernel_code

# 先进行验证，确保验证通过
result, error_log = verifier.run(task_info, device_id=device_id)
assert result, f"验证失败: {error_log}"

# 进行性能分析
profile_settings = {
    "run_times": 50,
    "warmup_times": 5
}
gen_time, base_time, speedup = verifier.run_profile(
    current_step=0, device_id=device_id, profile_settings=profile_settings)

print(f"orig performance is {base_time:.2f} us")
print(f"aikg performance is {gen_time:.2f} us")
print(f"speedup is {speedup:.2f}x")