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