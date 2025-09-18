# Triton 专家技巧与优化建议

本文档提供 Triton 开发的技巧、性能优化和问题排查指南。

## 1. 特定算子优化

### matmul 算子

**注意**：swizzle优化和合理的切分是提升matmul算子性能的关键。

#### swizzle优化：矩阵乘法中，数据重排可以提升内存带宽利用率，并减少缓存未命中，提高数据重用率。

不同场景的swizzle方案不同，可参考的方案如下：
- **nZ方向**：增强行方向（M维度）的内存访问局部性，以swizzle_cnt=4为例
[0,  2,  4,  6]
[1,  3,  5,  7]
[14, 12, 10, 8]
[15, 13, 11, 9]
参考代码如下：
```python
in_batch_idx = block_idx % (NUM_BLOCKS_M * NUM_BLOCKS_N)
in_batch_idx = block_idx % NUM_BLOCKS
tile_block_loop = (NUM_BLOCKS_M + SWIZZLE_COUNT - 1) // SWIZZLE_COUNT
tile_block_idx = in_batch_idx // (SWIZZLE_COUNT * NUM_BLOCKS_N)
in_tile_block_idx = in_batch_idx % (SWIZZLE_COUNT * NUM_BLOCKS_N)

n_row = SWIZZLE_COUNT
if tile_block_idx == tile_block_loop - 1:
    n_row = NUM_BLOCKS_M - SWIZZLE_COUNT * tile_block_idx
task_m_idx = tile_block_idx * SWIZZLE_COUNT + in_tile_block_idx % n_row
task_n_idx = in_tile_block_idx // n_row
if tile_block_idx % 2 != 0:
    task_n_idx = NUM_BLOCKS_N - task_n_idx - 1
```
- **zN方向**：增强列方向（N维度）的内存访问局部性，以swizzle_cnt=2为例
[0, 1,  8,  9]
[2, 3,  10, 11]
[4, 6,  12, 13]
[6, 7,  14, 15]

参考代码如下：
```python
in_batch_idx = block_idx % (NUM_BLOCKS_M * NUM_BLOCKS_N)
tile_block_loop = (NUM_BLOCKS_N + SWIZZLE_COUNT - 1) // SWIZZLE_COUNT
tile_block_idx = in_batch_idx // (SWIZZLE_COUNT * NUM_BLOCKS_M)
in_tile_block_idx = in_batch_idx % (SWIZZLE_COUNT * NUM_BLOCKS_M)

n_col = SWIZZLE_COUNT
if tile_block_idx == tile_block_loop - 1:
    n_col = NUM_BLOCKS_N - SWIZZLE_COUNT * tile_block_idx

task_m_idx = in_tile_block_idx // n_col
task_n_idx = tile_block_idx * SWIZZLE_COUNT + in_tile_block_idx % n_col
if tile_block_idx % 2 != 0:
    task_m_idx = NUM_BLOCKS_M - task_m_idx - 1
```
- **对角线方向**：解决Bank冲突问题，提高缓存利用率​。以swizzle_cnt=4为例
[0,  4,  8, 12]
[13, 1,  5,  9]
[10, 14, 2,  6]
[7,  11, 15, 3]
参考代码如下：
```python
curThresholdM = SWIZZLE_COUNT if block_idx < (NUM_BLOCKS_M // SWIZZLE_COUNT * SWIZZLE_COUNT) * NUM_BLOCKS_N else NUM_BLOCKS_M % SWIZZLE_COUNT
curThresholdM_thresholdN = curThresholdM * SWIZZLE_COUNT
curThresholdN = SWIZZLE_COUNT if block_idx % (NUM_BLOCKS_N * SWIZZLE_COUNT) < (curThresholdM * NUM_BLOCKS_N) // curThresholdM_thresholdN * curThresholdM_thresholdN else NUM_BLOCKS_N % SWIZZLE_COUNT
localRelativeBlock = block_idx % (SWIZZLE_COUNT * NUM_BLOCKS_N) % (SWIZZLE_COUNT * curThresholdM)
task_m_idx = localRelativeBlock % curThresholdM + block_idx // (SWIZZLE_COUNT * NUM_BLOCKS_N) * SWIZZLE_COUNT
#求最小公倍数，方便求基本块的坐标
x, y = curThresholdM, curThresholdN if curThresholdM > curThresholdN else curThresholdN, curThresholdM
while y != 0:
    x, y = y, x % y
lcm = curThresholdM * curThresholdN // x
task_n_idx = (localRelativeBlock + (localRelativeBlock // lcm)) % curThresholdN + block_idx % (SWIZZLE_COUNT * NUM_BLOCKS_N) // curThresholdM_thresholdN * SWIZZLE_COUNT        
```
#### Ascend后端切分优化：充分发挥带宽，算子行宽为512B的整数倍，且单次行数尽量大，以fp16和bf16为例：
- **A、B都不转置**：分块行宽分别为K0和N0，则M0=128，K0=256，N0=256
- **A不转置，B转置**：分块行宽都是K0，则K0=256，M0和N0影响较小
- **A、B都转置**：分块行宽分别为M0和K0，则M0=256，K0=256，N0=128
- **A转置，B不转置**：分块行宽分别为M0和N0，则左右矩阵均无法同时满足512B的整数倍，需根据实际情况调整

## 2. 性能优化

### 块大小选择策略
- **基础**: 2的幂（256, 512, 1024）
- **Ascend后端**: 可考虑16的倍数
- **调优**: 平衡并行度与资源占用，避免过大或过小

### 内存访问优化
- **2D数据**: 优先使用 `tl.make_block_ptr` 配合 `boundary_check`，自动优化内存合并
- **步幅设计**: 仔细设计stride参数，错误设置会严重影响性能
- **数据布局**: 保持内存访问的连续性和局部性

### 算子拆分策略
- **复杂算子**: 拆分为多个简单kernel，避免单个kernel过于复杂

## 3. 数值稳定性技巧

### 防溢出处理
```python
# 归一化前先减去最大值
max_val = tl.max(data, axis=0)
stable_data = data - max_val
exp_data = tl.exp(stable_data)
```

### 精度提升
- **中间计算**: 关键步骤转为float32提升精度
- **累加操作**: 使用高精度累加器防止精度丢失

## 4. API使用限制与替代方案

### 禁止使用的语法
- 禁止 `return`, `break`, `continue` → 使用mask控制
- 禁止 lambda表达式 → 使用内联函数或tl.where
- 禁止 链式布尔运算 → 分步计算mask
- 禁止 张量直接索引 → 使用tl.load/tl.store

### tl.constexpr 正确用法
- **仅在内核参数中使用**: `BLOCK_SIZE: tl.constexpr`
- **不可在host侧使用**: 启动函数中不可用tl.constexpr

## 5. 调试与排查清单

### 内存访问问题
- [ ] 所有load/store是否都有mask或boundary_check？
- [ ] stride参数设置是否正确？
- [ ] 数组索引是否越界？

### 控制流问题  
- [ ] 是否误用了return/break/continue？
- [ ] 复杂条件是否用mask组合实现？
- [ ] tl.constexpr是否只在内核参数中使用？

### 原子操作问题
- [ ] 并发写入是否使用了原子操作？
- [ ] 原子操作的数据类型是否匹配？

### 性能问题
- [ ] BLOCK_SIZE是否为2的幂？
- [ ] 内存访问是否连续？
- [ ] 网格大小是否合理？

## 6. 常见错误速查

| 错误类型 | 症状 | 解决方案 |
|---------|------|---------|
| 越界访问 | 运行时错误或结果异常 | 添加mask或boundary_check |
| 控制流错误 | 编译失败 | 移除return/break，使用mask |
| 类型不匹配 | 编译警告或错误 | 检查tl.constexpr类型 |
| 数据错位 | 计算结果错误 | 验证stride设置 |
| 竞争条件 | 结果不确定 | 使用原子操作 |

## 7. 开发建议

### 代码风格
- 添加充分的注释说明计算逻辑
- 使用描述性的变量名
- 保持内核函数简洁明了

