# Project Overview

This project is a benchmark suite for AI kernel performance testing, specifically designed to evaluate operations under both static and dynamic shapes. It uses PyTorch for implementing test cases and provides scripts for running individual or batch tests.

## Structure

- `static_shape/`: Contains test cases with fixed tensor dimensions.
- `dynamic_shape/`: Contains test cases with variable tensor dimensions.
- `test_all_cases.py`: Script to run all static shape test cases.
- `test_single_case.py`: Script to run a single static shape test case with a timeout.
- `test_all_cases_dynamic.py`: Script to run all dynamic shape test cases.
- `test_single_case_dynamic.py`: Script to run a single dynamic shape test case with a timeout.

Each subdirectory under `static_shape/` and `dynamic_shape/` represents a category of operations (e.g., `norm`, `matmul`, `reduction`).

## Technologies

- Python 3.x
- PyTorch

## Test Case Format

Test cases are Python files that define:

1. A `Model` class inheriting from `torch.nn.Module` with a `forward` method.
2. A `get_inputs()` or `get_inputs_dyn_list()` function that returns input tensors.
3. A `get_init_inputs()` function that returns initialization parameters for the model.

# Running Tests

## Static Shape Tests

### Run All Static Shape Tests

```bash
python3 test_all_cases.py
```

### Run a Single Static Shape Test

```bash
python3 test_single_case.py <path_to_case_file.py> [timeout_seconds]
```

### Run New/Modified Static Shape Tests Only

```bash
python3 test_all_cases.py --new-only
```

### Run Static Shape Tests from a File List

```bash
python3 test_all_cases.py --file-list <path_to_file_list.txt>
```

## Dynamic Shape Tests

### Run All Dynamic Shape Tests

```bash
python3 test_all_cases_dynamic.py
```

### Run a Single Dynamic Shape Test

```bash
python3 test_single_case_dynamic.py <path_to_case_file.py> [timeout_seconds]
```

### Run New/Modified Dynamic Shape Tests Only

```bash
python3 test_all_cases_dynamic.py --new-only
```

### Run Dynamic Shape Tests from a File List

```bash
python3 test_all_cases_dynamic.py --file-list <path_to_file_list.txt>
```

# Development

## Adding New Test Cases

1. Create a new Python file in the appropriate subdirectory under `static_shape/` or `dynamic_shape/`.
2. Implement the `Model` class, `get_inputs()` (or `get_inputs_dyn_list()` for dynamic cases), and `get_init_inputs()` functions as described in the Test Case Format section.
3. Ensure the file name does not contain "test" to avoid being skipped by the test runners.

## Test Case Conventions

- Use descriptive names for test case files.
- Include comments explaining the purpose and typical use cases for the operation being tested.
- Use realistic tensor shapes that represent actual usage scenarios in AI models.
- For dynamic shape cases, provide a variety of shapes in `get_inputs_dyn_list()` to cover different scenarios.

# Main Task

I am currently working on an AI-generated operator task. For this purpose, I want to have a more comprehensive benchmark to verify the effectiveness of the generated operators. I have already collected a batch of benchmark torch scripts. Their basic logic is:

```python
class Model(nn.Module):
    def __init__(self, ...):
        ...

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        ...
        return outputs

def get_inputs():
    ... # Equivalent to the actual input of the model
    return inputs

def get_init_inputs():
    ... # Equivalent to the parameters of the model
    return params
```

Then, a torch Model is run based on these Models as the expected result. This is one benchmark case.

## Standards

1. The shape of the cases cannot be too small, otherwise there is no need for performance tuning. Please set reasonable shapes. For example, the conventional large model shapes are some numbers between 100~10000. Please allocate shapes according to experience.
2. The meaning of the cases cannot be unclear. For example, some `torch.ops` their meaning is only understandable by looking up the documentation through the operator name. Please help me analyze whether each case is simple and easy to understand. If it is difficult to understand, actively check the web torch official documentation and add explanations in the comments.
3. Cases should only contain torch and python's original syntax. Do not mix in other software, such as numpy.
4. I hope the scenario is a large model scenario, and the supported data types are all kinds of floats and ints. If other types appear, then the cases should not be included.
5. Keep the output all in English, no Chinese.
6. If there are similar but distinct cases, try to keep them all, and distinguish the names, for example: `matmul_001`, `matmul_002`.
7. No test code is needed, only generate cases.
8. Data types should not be special, such as fp8, mxfp4, etc. should not be included; bf16 can be included. If it is a special data type, the file name should be prefixed with `depreciated_xxx.py`.
9. In `get_init_inputs`, the return is a list (like: `return [param0, param1, ...]`), not a dict of params. If unclear, please check the existing cases yourself.
10. In `dynamic_shape`, `get_inputs()` is upgraded to `get_inputs_dyn_list()`, which returns multiple original `get_inputs` results, forming a list.
11. In `dynamic_shape`, `get_init_inputs()` should remain unchanged, still in the form of `return [param0, param1, ...]`.
12. In `static_shape`, except for tensors which can use rand/randn, etc., all other shape and dim-related parameters should be fixed.
13. Do not write comments about shape.





我目前在做一个AI生成算子任务，为此我希望有一个更全面的benchmark验证我生成算子的效果，我当前已经收集了一批benchmark torch脚本了。它们的基础逻辑是：
class Model(nn.Module):
    def __init__(self, ...):
        ...

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        ...
        return outputs

def get_inputs():
    ... # 相当于model的实际input
    return inputs

def get_init_inputs():
    ... # 相当于model的入参
    return params

然后根据这些Model来跑一个torch Model作为expect。这就是benchmark的一个cases。
我设定标准如下：
（1）cases的shape不能太小，否则没有性能调优的必要了。请设置合理的Shape，例如常规的大模型shape都是100~10000之间的一些数，请根据经验分配shape；
（2）cases的含义不能不清楚，例如有些torch.ops它的含义只通过算子名，不查文档是理解不了的。请帮我分析每个cases是不是简单易懂。如果难懂，就去主动查网页torch官方文档，在注释里补充明白；
（3）cases里只能包含torch、python原始语法等，不要混入别的软件，例如numpy不要；
（4）我希望的场景是大模型场景，支持的数据类型都是各类的float、int之类的，如果出现其他类型，则cases不要；
（5）保持输出全是英文，不要有中文；
（6）如果存在类型相似但是有区别的cases都尝试保留，名字做一下区分即可，例如：matmul_001, matmul_002
（7）不需要测试代码只要生成cases即可；
（8）数据类型不要特殊的，例如fp8、mxfp4之类的不要；bf16可以要；是特殊数据类型的话，文件名统一加前缀depreciated_xxx.py
（9）get_init_inputs里return的是一个list(like: return [param0, param1, ...])，不是params of dict，如果不清楚，请自行查看现有cases。
（10）dynamic_shape get_inputs() 升级成 get_inputs_dyn_list()，里面return的是多个原来get_inputs的结果，构成一个list；
（11）dynamic_shape get_init_inputs ()不要有变化，还是原来的return [param0, param1, ...]的形式；
（12）static_shape里的参数除了tensor内部可以用rand/randn之类的，其他都shape、dim相关的都应该是固定的。
（13）不要写关于shape的注释。
