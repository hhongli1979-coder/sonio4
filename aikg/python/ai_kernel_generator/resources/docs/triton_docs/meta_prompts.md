# Triton Meta Prompts

## Suggestion 1
grid级别的设置需要考虑启动和运算开销：将2D的grid设置修改为1D的grid，之后在内核中进行处理，能够显著降低启动开销。
对于二维输入数据，由于数据是连续存储的，可以将数据处理成（看成）一维形式，统一连续提取、计算，这样可以获得更灵活的切分、操作方式。

## Suggestion 2
在每个核内进行计算时，对于无需进行for循环的场景（例如进行一次搬运就可以完成计算的vector类计算），可以通过切分并添加额外for循环的手段来隐藏搬运计算开销，编译器会自动将核内for循环进行多级流水处理。
同时，可以尝试在核内计算时尝试更大/更小的Block_size，来平衡并行度和资源占用。

## Suggestion 3
对于复杂的算子，例如某些融合算子，在不同计算阶段需要进行不同轴上的reduce操作的情况，我们可以将复杂的算子拆开进行处理：有的时候一味的融合并不能带来性能收益，反而拆开按顺序单独计算、多次调用不同kernel能够带来更好的性能。
设计按顺序执行的elementwise操作和reduce操作时，也可以将这部分拆开作为两个kernel，设置不同的grid和blocksize。

## Suggestion 4
当硬件是NPU时，由于物理核数的限制，我们设置核间并行数小于等于虚拟核数时，可能会比设置核间并行数远远超过虚拟核数时性能要更好，因为设置核间并行数远远超过虚拟核数时，编译器自行处理的启动开销会更高。
同时，可以尝试在核内计算时尝试更大/更小的Block_size，来平衡并行度和资源占用。

## Suggestion 5
可以尝试在核内计算时尝试更大/更小的Block_size，来平衡并行度和资源占用。
当硬件是NPU时，每次的数据搬运都是以256Bytes为单位的，所以在数据读取和存储时，考虑将数据对齐到256Bytes的倍数，或许可以提升性能。
数据搬运的带宽性能上限大概是256*256Bytes，可以参照这个上限来设计数据搬运的策略。

## Suggestion 6
可以通过添加autotune来优化性能，所以可以在生成时列出多组参数来进行生成，并添加@llm_hint("autotune", autotune_configs)来提示LLM进行优化，列出autotune_configs的具体配置。

## Suggestion 7
在矩阵乘法中，数据重排可以提升内存带宽利用率，并减少缓存未命中，提高数据重用率。
可以尝试通过swizzle提升matmul算子的性能，但是不同场景的swizzle方案不同，可参考的方案如下：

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