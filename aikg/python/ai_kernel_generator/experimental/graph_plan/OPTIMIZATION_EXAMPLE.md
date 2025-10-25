# GraphPlan 优化示例

## 原始代码

```python
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, weight, bias):
        t1 = x * 2.0
        t2 = t1 + bias
        t3 = torch.sigmoid(t2)
        t4 = torch.sum(t3, dim=-1, keepdim=True)
        t5 = torch.matmul(x, weight)
        t6 = torch.relu(t5)
        output = torch.mean(t6, dim=-1)
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(1000, 8192)
    weight = torch.randn(8192, 8192)
    bias = torch.randn(8192)
    return [x, weight, bias]
```

---

## GraphPlan 优化后的代码

```python
import torch
import torch_npu

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, weight, bias):
        # LLM_HINT_START
        # 融合 elementwise 算子 (mul, add, sigmoid) 和 reduce_sum
        # 减少中间张量内存开销，使用 shared memory 优化 reduction
        t1 = x * 2.0
        t2 = t1 + bias
        t3 = torch.sigmoid(t2)
        t4 = torch.sum(t3, dim=-1, keepdim=True)
        # LLM_HINT_END
        
        # LLM_HINT_START
        # matmul 和 relu 融合为 epilogue
        # 利用 matmul 输出寄存器直接应用 relu，避免额外内存访问
        t5 = torch.matmul(x, weight)
        t6 = torch.relu(t5)
        # LLM_HINT_END
        
        # LLM_HINT_START
        # reduce_mean 建议使用算子库实现
        # 库算子针对 NPU 硬件深度优化
        output = torch.mean(t6, dim=-1)
        # LLM_HINT_END
        
        return output

def get_init_inputs():
    return []

def get_inputs():
    x = torch.randn(1000, 8192)
    weight = torch.randn(8192, 8192)
    bias = torch.randn(8192)
    return [x, weight, bias]
```

---

## 优化实现示例

### 第一部分：Elementwise + Reduce Sum 融合（Triton）

```python
import triton
import triton.language as tl

@triton.jit
def fused_elemwise_reduce_kernel(
    x_ptr, bias_ptr, output_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr
):
    # 获取行索引
    row_idx = tl.program_id(0)
    
    # 计算偏移量
    row_start = row_idx * N
    offsets = row_start + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < N
    
    # 加载数据
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    bias = tl.load(bias_ptr + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
    
    # 融合的 elementwise 操作
    t1 = x * 2.0
    t2 = t1 + bias
    t3 = tl.sigmoid(t2)
    
    # Reduce sum（在 shared memory 中完成）
    result = tl.sum(t3, axis=0)
    
    # 存储结果
    tl.store(output_ptr + row_idx, result)
```

**关键优化点：**
- 三个 elementwise 操作在寄存器中完成，无中间张量
- Reduce sum 利用 block-level reduction，使用 shared memory
- 单次内存访问完成整个计算

---

### 第二部分：Matmul + ReLU Epilogue 融合（Triton）

```python
import triton
import triton.language as tl

@triton.jit
def matmul_relu_kernel(
    x_ptr, weight_ptr, output_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    # 获取 block 索引
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    # 计算输出块的偏移量
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    
    # 初始化累加器
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    # Matmul 主循环：沿 K 维度分块计算
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        
        # 加载 x 的块 [BLOCK_M, BLOCK_K]
        x_offs = offs_m[:, None] * K + offs_k[None, :]
        x_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        x_block = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)
        
        # 加载 weight 的块 [BLOCK_K, BLOCK_N]
        w_offs = offs_k[:, None] * N + offs_n[None, :]
        w_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        w_block = tl.load(weight_ptr + w_offs, mask=w_mask, other=0.0)
        
        # 累加矩阵乘法结果
        acc += tl.dot(x_block, w_block)
    
    # 在 epilogue 阶段直接应用 ReLU
    # 此时结果还在寄存器中，无需额外内存访问
    acc = tl.maximum(acc, 0.0)  # ReLU fusion
    
    # 存储最终结果
    output_offs = offs_m[:, None] * N + offs_n[None, :]
    output_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(output_ptr + output_offs, acc, mask=output_mask)
```

**关键优化点：**
- Matmul 计算结果保存在寄存器累加器中
- ReLU 在 epilogue 直接应用到累加器，无需读写内存
- 相比独立 ReLU kernel，节省一次完整的内存往返

---

## 说明

GraphPlan 通过分析代码结构，在关键位置插入 `LLM_HINT` 注释，标识出：
1. **Elementwise + Reduce 融合机会**
2. **Matmul Epilogue 融合机会**
3. **库算子调用建议**

代码结构保持不变，只添加优化建议注释，便于后续优化 pass 处理。

