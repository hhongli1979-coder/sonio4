# FlagGems算子实现指南

## 🎯 目标

将FlagGems的17个fused算子转换为KernelBench格式，用于性能对比：
- **Model类**：原生PyTorch实现（从FlagGems测试中提取的golden/reference实现）
- **ModelFlaggems类**：FlagGems优化实现（调用flag_gems API）

## 📋 17个算子列表

```python
FLAGGEMS_OPS = [
    "apply_rotary_pos_emb",      # FlagGems/src/flag_gems/fused/rotary_embedding.py
    "concat_and_cache_mla",      # FlagGems/src/flag_gems/fused/concat_and_cache_mla.py
    "cross_entropy_loss",        # FlagGems/src/flag_gems/fused/cross_entropy_loss.py
    "flash_mla",                 # FlagGems/src/flag_gems/fused/flash_mla.py
    "fused_add_rms_norm",        # FlagGems/src/flag_gems/fused/fused_add_rms_norm.py
    "gelu_and_mul",              # FlagGems/src/flag_gems/fused/gelu_and_mul.py
    "instance_norm",             # FlagGems/src/flag_gems/fused/instance_norm.py
    "moe_align_block_size",      # FlagGems/src/flag_gems/fused/moe_align_block_size.py
    "outer",                     # FlagGems/src/flag_gems/fused/outer.py
    "reshape_and_cache",         # FlagGems/src/flag_gems/fused/reshape_and_cache.py
    "reshape_and_cache_flash",   # FlagGems/src/flag_gems/fused/reshape_and_cache_flash.py
    "rwkv_ka_fusion",            # FlagGems/src/flag_gems/fused/rwkv_ka_fusion.py
    "rwkv_mm_sparsity",          # FlagGems/src/flag_gems/fused/rwkv_mm_sparsity.py
    "silu_and_mul",              # FlagGems/src/flag_gems/fused/silu_and_mul.py
    "skip_layer_norm",           # FlagGems/src/flag_gems/fused/skip_layernorm.py
    "topk_softmax",              # FlagGems/src/flag_gems/fused/topk_softmax.py
    "weight_norm",               # FlagGems/src/flag_gems/fused/weight_norm.py
]
```

---

## 📝 实现步骤

### 步骤1: 找到FlagGems的测试文件

每个算子在FlagGems中都有对应的测试，位置：
- **测试文件**: `FlagGems/tests/test_*.py`
- **搜索方法**: `grep -r "def test_<算子名>" FlagGems/tests/`

**示例**：
```bash
# 查找 fused_add_rms_norm 的测试
grep -r "def test.*fused_add_rms_norm" FlagGems/tests/
# 结果: FlagGems/tests/test_norm_ops.py:602
```

### 步骤2: 分析测试结构（含附加参数）

FlagGems的测试通常包含三部分（有些算子还会额外生成缩放因子、kv_cache_dtype等非张量参数）：

```python
def test_xxx():
    # 1. 准备输入数据
    x = torch.randn(...)
    y = torch.randn(...)
    
    # 2. 调用FlagGems实现
    gems_output = flag_gems.xxx(x, y)
    
    # 3. Reference实现（golden）
    ref_output = <原生PyTorch实现>
    
    # 4. 对比
    torch.testing.assert_close(gems_output, ref_output)
```

**我们要提取**：
- **输入数据的生成逻辑** → `get_inputs()`
  - 包括所有张量和与输入强相关的标量（例如 `k_scale`、`v_scale`、`scale` 等）
- **初始化参数** → `get_init_inputs()`
  - 保存不随调用变化的配置（例如 `kv_cache_dtype`、`H/N`、`block_size` 等）
- **Reference实现** → `Model.forward()`（精确复制测试里的golden逻辑）
- **FlagGems调用** → `ModelFlaggems.forward()`（传入全部 FlagGems API 需要的参数）

### 步骤3: 编写算子文件（含特殊形态）

每个算子一个文件：`aikg/benchmark/aikgbench/flaggems/<算子名>.py`

**文件模板**：

```python
import torch
import torch.nn as nn

# ============================================================================
# FlagGems参考信息
# ============================================================================
# 源文件: FlagGems/src/flag_gems/fused/<算子名>.py:行号
# 测试文件: FlagGems/tests/test_*.py:行号
# FlagGems API调用:
#   flag_gems.<算子名>(参数列表)
# ============================================================================

class Model(nn.Module):
    """原生PyTorch实现（从FlagGems测试的reference部分提取）"""
    
    def __init__(self, <非tensor参数>):
        super(Model, self).__init__()
        # 保存非tensor参数
        self.<参数1> = <参数1>
        self.<参数2> = <参数2>

    def forward(self, <tensor输入>):
        """
        精确复制FlagGems测试中的reference实现
        不要自己"简化"或"优化"
        """
        # 从FlagGems测试中复制的reference代码
        ...
        return output

class ModelFlaggems(nn.Module):
    """FlagGems优化实现"""
    
    def __init__(self, <非tensor参数>):
        super(ModelFlaggems, self).__init__()
        self.<参数1> = <参数1>
        self.<参数2> = <参数2>
    
    def forward(self, <tensor输入>):
        """调用FlagGems API"""
        import flag_gems
        with flag_gems.use_gems():
            output = flag_gems.<算子名>(<所有参数>)
        return output

def get_inputs():
    """
    生成测试输入（所有tensor参数）
    从FlagGems测试中复制输入生成逻辑
    """
    # 从FlagGems测试中复制
    x = torch.randn(...)
    y = torch.randn(...)
    return [x, y, ...]

def get_init_inputs():
    """
    生成初始化参数（所有非tensor参数）
    """
    param1 = ...
    param2 = ...
    return [param1, param2, ...]
```

---

## 🔍 关键原则

### 1. **精确复制，不要改动**

❌ **错误做法**：
```python
# FlagGems测试中的reference
ref_output = x * torch.rsqrt(variance + eps)

# 你自己"简化"成
output = x / torch.sqrt(variance + eps)  # ❌ 不要自己改！
```

✅ **正确做法**：
```python
# 完全按照FlagGems测试复制
output = x * torch.rsqrt(variance + eps)  # ✅ 精确复制
```

### 2. **参数分类**

**Tensor参数** → `forward()` 的输入
- `torch.Tensor` 类型
- 会在每次调用时变化的数据

**非Tensor参数** → `__init__()` 的输入（或与每次调用强相关但来自测试的 scale/dtype）
- 标量：`int`, `float`, `bool`, `str`
- 元组：`(1024, 4096)` 等shape
- 其他配置参数

**示例**：
```python
# FlagGems API
flag_gems.fused_add_rms_norm(x, residual, normalized_shape, weight, eps)

# 参数分类
# Tensor: x, residual, weight
# 非Tensor: normalized_shape (tuple), eps (float)

class Model(nn.Module):
    def __init__(self, normalized_shape, eps):  # 非Tensor
        ...
    
    def forward(self, x, residual, weight):  # Tensor
        ...
```

### 3. **返回值必须一致**

Model和ModelFlaggems必须返回**完全相同格式**的输出：

```python
# 如果FlagGems返回单个值
return output

# 如果FlagGems返回多个值
return output1, output2, output3

# 如果是in-place操作，返回修改后的输入
return modified_input
```

### 4. **Shape必须正确（尤其是KV Cache/MoE/RWKV）**

不要猜测shape，从FlagGems测试中找到**确切的shape**：

```python
# ❌ 错误：自己猜测
key_cache = torch.zeros(1024, 32, 128)

# ✅ 正确：从测试中找到确切shape
x = 16 // torch.tensor([], dtype=dtype).element_size()
key_cache = torch.randn(num_blocks, num_heads, head_size // x, block_size, x)
```

---

## 📖 完整示例（含新增案例指引）

### 示例：fused_add_rms_norm
### 示例：reshape_and_cache / reshape_and_cache_flash

- 额外参数：`kv_cache_dtype`、`k_scale`、`v_scale`（测试文件: `tests/test_attention_ops.py`）
- `Model.forward()` 需按 slot_mapping 填充 cache；`key_cache` 的 shape 要保持 `[num_blocks, num_heads, head_size/x, block_size, x]`
- `ModelFlaggems.forward()` 调用 `flag_gems.reshape_and_cache*` 时必须传入 dtype 和 scale

### 示例：concat_and_cache_mla

- 额外参数：`kv_cache_dtype`、`scale`
- 参考逻辑在 `tests/test_attention_ops.py::test_concat_and_cache_mla`，需要按 slot_mapping 将 `kv_c` 与 `k_pe` 写入 cache

### 示例：flash_mla

- 额外参数：`max_seqlen_pad`、`block_size`、`b`、`s_q`、`cache_seqlens`、`h_q`、`h_kv`、`d`、`dv`、`causal`
- 直接复制测试文件 `ref_mla` 的实现，确保输出为 `(B, S_q, H_q, D_v)`

### 示例：moe_align_block_size

- FlagGems 返回 `(sorted_token_ids, expert_ids, num_tokens_post_pad)`，`Model` 也需要返回三个张量

### 示例：rwkv系列

- `rwkv_ka_fusion`：需要 `H` 与 `N`（分别对应 head 和每head长度）
- `rwkv_mm_sparsity`：输入 shape 为 `k: [n]`、`V_: [n, embedding_dim]`，参考逻辑为 `k @ V_`


#### 1. 找到测试
```bash
grep -r "def test.*fused_add_rms_norm" FlagGems/tests/
# 结果: tests/test_norm_ops.py:602
```

#### 2. 查看测试代码

```python
# FlagGems/tests/test_norm_ops.py:602-637
@pytest.mark.parametrize("shape", [(1024, 4096)])
def test_fused_add_rms_norm(shape):
    # 输入生成
    inp = torch.randn(shape, dtype=torch.float32, device=device)
    residual = torch.randn(shape, dtype=torch.float32, device=device)
    layer_shape = (shape[-1],)
    weight = torch.randn(layer_shape, dtype=torch.float32, device=device)
    eps = 1e-5
    
    # FlagGems实现
    res_out, res_new_residual = flag_gems.fused_add_rms_norm(
        inp, residual, list(layer_shape), weight=weight, eps=eps
    )
    
    # Reference实现（golden）
    x = inp + residual
    variance = x.pow(2).mean(-1, keepdim=True)
    hidden_states = x * torch.rsqrt(variance + eps)
    ref_out = weight * hidden_states
    ref_new_residual = x
    
    # 对比
    torch.testing.assert_close(res_out, ref_out)
    torch.testing.assert_close(res_new_residual, ref_new_residual)
```

#### 3. 编写算子文件

```python
import torch
import torch.nn as nn

# FlagGems参考：
# 源文件: FlagGems/src/flag_gems/fused/fused_add_rms_norm.py:57-82
# 测试文件: FlagGems/tests/test_norm_ops.py:602-637

class Model(nn.Module):
    def __init__(self, normalized_shape, weight, eps):
        super(Model, self).__init__()
        self.normalized_shape = normalized_shape
        self.weight = weight
        self.eps = eps

    def forward(self, inp, residual):
        # 从测试中复制的reference实现
        x = inp + residual
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden_states = x * torch.rsqrt(variance + self.eps)
        output = self.weight * hidden_states
        new_residual = x
        return output, new_residual

class ModelFlaggems(nn.Module):
    def __init__(self, normalized_shape, weight, eps):
        super(ModelFlaggems, self).__init__()
        self.normalized_shape = normalized_shape
        self.weight = weight
        self.eps = eps
    
    def forward(self, inp, residual):
        import flag_gems
        with flag_gems.use_gems():
            output, new_residual = flag_gems.fused_add_rms_norm(
                inp, residual, list(self.normalized_shape), 
                weight=self.weight, eps=self.eps
            )
        return output, new_residual

def get_inputs():
    shape = (1024, 4096)
    inp = torch.randn(shape, dtype=torch.float32)
    residual = torch.randn(shape, dtype=torch.float32)
    return [inp, residual]

def get_init_inputs():
    shape = (1024, 4096)
    normalized_shape = (shape[-1],)  # (4096,)
    weight = torch.randn(normalized_shape, dtype=torch.float32)
    eps = 1e-5
    return [normalized_shape, weight, eps]
```

---

## ⚠️ 常见错误

### 错误1: 自己"简化"实现

❌ **错误**：
```python
# FlagGems测试中是完整的cache逻辑
for i in range(num_tokens):
    block_idx = slot // block_size
    cache[block_idx, offset] = key[i]

# 你简化成
return key.reshape(...)  # ❌ 这不是reference实现！
```

✅ **正确**：完整复制测试中的reference代码

### 错误2: Shape猜测

❌ **错误**：
```python
cache = torch.zeros(1024, 32, 128)  # 猜的shape
```

✅ **正确**：
```python
# 从FlagGems测试中找到
x = 16 // torch.tensor([], dtype=dtype).element_size()
cache = torch.randn(num_blocks, num_heads, head_size // x, block_size, x)
```

### 错误3: 返回值不一致

❌ **错误**：
```python
class Model:
    def forward(self, x, cache):
        return x  # 只返回x

class ModelFlaggems:
    def forward(self, x, cache):
        return cache  # 返回cache
```

✅ **正确**：两个类返回相同格式

### 错误4: 参数位置错误

❌ **错误**：
```python
class Model:
    def __init__(self):
        pass
    
    def forward(self, x, eps):  # eps应该在__init__中
        ...
```

✅ **正确**：
```python
class Model:
    def __init__(self, eps):  # 非tensor参数在__init__
        self.eps = eps
    
    def forward(self, x):  # 只有tensor在forward
        ...
```

---

## ✅ 验证清单

对每个算子，检查：

- [ ] 找到了FlagGems的测试文件
- [ ] 精确复制了reference实现（没有自己改动）
- [ ] Tensor参数在`forward()`，非Tensor参数在`__init__()`
- [ ] Model和ModelFlaggems的返回值格式完全一致
- [ ] Shape从测试中提取，没有猜测
- [ ] `get_inputs()`复制了测试中的输入生成逻辑
- [ ] 添加了注释标注FlagGems源文件和测试文件位置
- [ ] 所有 FlagGems API 需要的参数都在 `Model/ModelFlaggems` 中显式声明并传递
- [ ] inplace/多返回值算子与 FlagGems 输出数量一致（如 reshape/cache、moe_align、topk_softmax）

---

## 🚀 测试方法

### 本地快速测试

```python
import torch
import sys
sys.path.insert(0, 'benchmark')

from aikgbench.flaggems.<算子名> import Model, ModelFlaggems, get_inputs, get_init_inputs

# 准备输入
init_params = get_init_inputs()
inputs = get_inputs()

# 测试Model
model = Model(*init_params)
output1 = model(*inputs)
print(f"Model output: {output1}")

# 测试ModelFlaggems（需要GPU和flag_gems）
model_fg = ModelFlaggems(*init_params)
output2 = model_fg(*inputs)
print(f"ModelFlaggems output: {output2}")
```

### 完整测试

```bash
cd /root/akg/aikg
source env.sh
pytest -sv tests/bench/test_flaggems_verifier.py::test_flaggems_accuracy -k "<算子名>"
```

---

## 📚 参考资源

1. **FlagGems源码**: `/Users/qiaolina/Code/FlagGems/src/flag_gems/fused/`
2. **FlagGems测试**: `/Users/qiaolina/Code/FlagGems/tests/`
3. **已有实现**: `/Users/qiaolina/Code/akg/aikg/benchmark/aikgbench/flaggems/`

---

## 🎯 总结

**核心原则**：
1. 从FlagGems测试中**精确提取**reference实现
2. 不要自己"简化"、"优化"或"猜测"
3. Model和ModelFlaggems必须**完全对等**（输入、输出、参数）
4. 遇到复杂shape或逻辑，回到FlagGems测试找答案

**记住**：你的目标不是重新实现算子，而是**精确复制**FlagGems测试中已经验证过的实现！

