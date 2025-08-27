# Air API 参考

## 硬件约束

- AI Core数量: 最多16个，通过`GetBlockIdx()`获取，范围[0, 15]
- buffer 大小: LocalTensor vecin/vecout/veccalc 总和小于192KB
- Tile大小: 32字节的倍数，建议128
- Kernel参数: 仅GlobalTensor，不支持标量参数
- LocalTensor size: 必须是编译时常量，需定义在函数顶层

## 基本语法

```air
def relu_custom(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const TILE_LENGTH: i32 = 128;
    const USED_CORES: i32 = 15;
    const blockIdx = GetBlockIdx();
    
    if blockIdx < USED_CORES {
        for i in 2 {
            const offset = blockIdx * 256 + i * TILE_LENGTH;
            const x_local = LocalTensor(VECIN, x, TILE_LENGTH, offset);
            const z_local = LocalTensor(VECOUT, z, TILE_LENGTH, offset);
            Relu(z_local, x_local, TILE_LENGTH);
        }
    }
}
```

## 向量操作

**一元函数**: `Abs`, `Exp`, `Ln`, `Sqrt`, `Rsqrt`, `Reciprocal`, `Relu`, `Tanh`  
语法: `Function(dst, src, count)`

**二元函数**: `Add`, `Sub`, `Mul`, `Div`, `Max`, `Min`  
语法: `Function(dst, src1, src2, count)` (src1, src2 可为标量，自动广播)

## 其他操作

**特殊函数**:
- `Duplicate(dst, scalar, count)` - 标量广播到向量
- `LeakyRelu(dst, src, negative_slope, count)` - LeakyReLU激活
- `Cast(dst, src, "RoundMode::CAST_NONE", count)` - 类型转换

**归约操作**: `ReduceSum`, `ReduceMax`, `ReduceMin`  
语法: `Function(dst, src, work_buffer, count)` (work_buffer: f32需8元素, f16需16元素)

**累积操作**:
```air
CumSum(dst, lastRow, src, (row, col))  // 简化版，row通常为1
```

## 比较操作

- `Compare(dst, src1, src2, mode, count)` - 比较模式: "EQ", "NE", "GT", "GE", "LT", "LE"
- `Select(dst, mask, src1, src2, "SEL_MODE_0", count)` - 条件选择

## 排序操作 (用于ArgMax/ArgMin)

```air
// 典型ArgMax实现
const repeat_times = element_count / 32;
Concat(concat_local, value_local, concat_tmp_local, repeat_times);
Sort(sorted_local, concat_local, index_local, sort_tmp_local, repeat_times);
Extract(dst_value_local, result_buf, sorted_local, repeat_times);
// result_buf[0] = argmax, result_buf[element_count-1] = argmin
```
缓冲区大小: `element_count * 2`

## GlobalTensor访问

### 简单规则
- **单个元素**：`tensor[index]` (读取/写入)
- **批量数据**：`LocalTensor(VECIN/VECOUT, tensor, size, offset)`

```air
// 单个元素访问
const idx: i32 = targets[0];         // 读取
output[0] = result;                  // 写入

// 批量数据访问  
const data = LocalTensor(VECIN, input, 128, offset);  // 加载
const out = LocalTensor(VECOUT, output, 128, offset); // 输出缓冲
```

## LocalTensor元素访问

| 函数       | 说明                                        | 语法                               |
|----------|-------------------------------------------|----------------------------------|
| GetValue | 获取张量元素，tensor 必须是LocalTensor              | `GetValue(tensor, index)`        |
| SetValue | 设置张量元素，tensor 必须是LocalTensor | `SetValue(tensor, index, value)` |

**重要说明**：
- **单个元素**：直接用`tensor[index]`，不要用LocalTensor
- **批量数据**：用LocalTensor批量处理
- **DMA优化**：避免对单个元素使用LocalTensor

## 纯标量操作

### 标量基本运算

| 操作 | 说明   | 语法                | 备注 |
|----|------|-------------------|----|
| 加法 | 标量加法 | `const c = a + b` |    |
| 减法 | 标量减法 | `const c = a - b` |    |
| 乘法 | 标量乘法 | `const c = a * b` |    |
| 除法 | 标量除法 | `const c = a / b` |    |

### 标量变量声明

| 类型  | 语法                  | 备注              |
|-----|---------------------|-----------------|
| 不可变 | `const x: i32 = 10` | 不能重新赋值          |
| 可变  | `mut x: i32 = 10`   | 可以重新赋值，仅支持f32类型 |

### 标量比较运算

| 操作   | 说明     | 语法                 | 
|------|--------|--------------------|
| 等于   | 相等比较   | `const c = a == b` | 
| 不等于  | 不等比较   | `const c = a != b` |  
| 大于   | 大于比较   | `const c = a > b`  |  
| 大于等于 | 大于等于比较 | `const c = a >= b` |  
| 小于   | 小于比较   | `const c = a < b`  | 
| 小于等于 | 小于等于比较 | `const c = a <= b` |

### 标量函数

| 函数 | 说明   | 语法            | 备注        |
|----|------|---------------|-----------|
| sqrt | 平方根  | `const c = sqrt(a)` | 返回标量值 |
| min | 最小值  | `const c = min(a, b)` | 返回标量值 |
| max | 最大值  | `const c = max(a, b)` | 返回标量值 |  

## 内存管理API

### LocalTensor

高阶内存管理接口，自动处理资源申请、同步指令和数据拷贝。

| 函数          | 说明     | 语法                                            |
|-------------|--------|-----------------------------------------------|
| LocalTensor | 创建本地张量 | `LocalTensor(position, source, size, offset)` |

**参数**：

- `position`: VECIN(输入)、VECOUT(输出)、VECCALC(计算)
- `source`: VECIN/VECOUT时为GlobalTensor，VECCALC时为数据类型
- `size`: 元素个数，必须是编译时常量
- `offset`: 偏移量（仅VECIN/VECOUT）

## 系统函数

| 函数          | 说明            | 语法              | 返回值            |``
|-------------|---------------|-----------------|----------------|
| GetBlockIdx | 获取当前AI Core索引 | `GetBlockIdx()` | i32, 范围[0, 15] |
