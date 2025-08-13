# Air API 参考

## 硬件约束
``
| 约束类型             | 限制                                                             | 说明                            |
|------------------|----------------------------------------------------------------|-------------------------------|
| AI Core数量        | 最多16个                                                          | 通过`GetBlockIdx()`获取，范围[0, 15] |
| buffer 大小        | LocalTensor vecin/vecout/veccalc 所有size 加起来小于 192kb（字节）        |                               |                                                      
| Tile大小           | 32字节的倍数，建议128（多个buffer也不会超过ub size限制，且不会太小 导致循环太多的性能问题，且无对齐风险） |
| Kernel参数         | 仅GlobalTensor                                                  | 不支持标量参数                       |
| LocalTensor size | 编译时常量                                                          | 需定义在函数顶层                      |

## 基本语法

```air

def relu_custom(x : GlobalTensor<f16>, z : GlobalTensor<f16>) {
    // Air语法要点详解：
    // 1. 函数定义：使用def关键字，参数必须是GlobalTensor类型，不支持标量参数
    //    GlobalTensor<T>中T是数据类型(f16/f32等)，代表全局内存中的张量
    // 2. 变量声明：const关键字声明不可变变量
    //    类型标注使用冒号(:)，i32是32位整数类型
    //    常量命名习惯用大写
    const BLOCK_LENGTH : i32 = 256;  // 每个核心处理的元素总数
    
    // 3. LocalTensor的size参数约束：TILE_LENGTH必须是顶层定义的常量
    const TILE_LENGTH : i32 = 128;   // 每个tile的大小，满足32字节对齐(128*2bytes=256bytes)
    
    const USED_CORES : i32 = 15;     // 实际使用的核心数（最多16个）
    
    // 4. 内置函数：GetBlockIdx()返回当前核心编号[0,15]
    //    每个核心并行执行相同代码，通过blockIdx区分
    const blockIdx = GetBlockIdx();
    
    // 5. 条件语句：标准if语法，用于核心任务分配
    //    这里只让前15个核心工作（共3840个元素，15*256=3840）
    if blockIdx < USED_CORES {
        // 6. 循环语法：for i in count形式，i从0到count-1
        //    这里i从0到1，共2次迭代（每个核心处理2个tile）
        for i in 2 {
            // 7. 运行时计算：
            //    每个核心处理不同的数据段：核心0处理[0,255]，核心1处理[256,511]等
            const offset = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH;
            
            // 8. LocalTensor创建：数据自动搬移的核心机制
            //    参数：(position, source, size, offset)
            //    - VECIN：从GlobalTensor自动加载数据到本地内存
            //    - x：数据源（GlobalTensor）
            //    - TILE_LENGTH：大小必须是顶层定义的常量
            //    - offset：起始位置
            const x_local = LocalTensor(VECIN, x, TILE_LENGTH, offset);
            
            // 9. VECOUT位置：计算结果自动写回GlobalTensor
            //    无需手动调用数据搬移指令，硬件自动完成
            const z_local = LocalTensor(VECOUT, z, TILE_LENGTH, offset);
            
            // 10. 向量操作：Relu是向量函数，一次处理TILE_LENGTH个元素
            //     所有计算函数(Add/Sub/Relu等)都是向量操作，不能用于标量
            Relu(z_local, x_local, TILE_LENGTH);
        }
    }
}
```

## API分类说明

**重要**: Air中所有函数都是**向量操作**，不能用于标量计算。标量运算使用基本运算符（`+`, `-`, `*`, `/`）和比较运算符（
`>`, `<`, `>=`, `<=`, `==`, `!=`）。

## 向量操作（一元）

| 函数         | 说明     | 语法                            |
|------------|--------|-------------------------------|
| Abs        | 绝对值    | `Abs(dst, src, count)`        |
| Exp        | e^x    | `Exp(dst, src, count)`        |
| Ln         | 自然对数   | `Ln(dst, src, count)`         |
| Sqrt       | 平方根    | `Sqrt(dst, src, count)`       |
| Rsqrt      | 平方根倒数  | `Rsqrt(dst, src, count)`      |
| Reciprocal | 倒数     | `Reciprocal(dst, src, count)` |
| Relu       | ReLU激活 | `Relu(dst, src, count)`       |

### 三角函数（向量操作）

| 函数   | 说明   | 语法                      |
|------|------|-------------------------|
| Tanh | 双曲正切 | `Tanh(dst, src, count)` |

## 向量操作（二元）

### 算术运算（向量操作）

| 函数  | 说明  | 语法                            |
|-----|-----|-------------------------------|
| Add | 加法  | `Add(dst, src1, src2, count)` |
| Sub | 减法  | `Sub(dst, src1, src2, count)` |
| Mul | 乘法  | `Mul(dst, src1, src2, count)` |
| Div | 除法  | `Div(dst, src1, src2, count)` |
| Max | 最大值 | `Max(dst, src1, src2, count)` |
| Min | 最小值 | `Min(dst, src1, src2, count)` |

## 标量-向量混合操作

| 函数        | 说明        | 语法                                           |
|-----------|-----------|----------------------------------------------|
| Duplicate | 标量广播到向量   | `Duplicate(dst, scalar, count)`              |
| LeakyRelu | LeakyReLU | `LeakyRelu(dst, src, negative_slope, count)` |

## 归约操作（向量到标量）

| 函数        | 说明    | 语法                                        |
|-----------|-------|-------------------------------------------|
| ReduceSum | 求和归约  | `ReduceSum(dst, src, work_buffer, count)` |
| ReduceMax | 最大值归约 | `ReduceMax(dst, src, work_buffer, count)` |
| ReduceMin | 最小值归约 | `ReduceMin(dst, src, work_buffer, count)` |

**注意**：归约操作需要work_buffer参数，大小通常为 `32bytes`
``

## 比较操作（向量）

| 函数      | 说明     | 语法                                           |
|---------|--------|----------------------------------------------|
| Compare | 比较两个向量 | `Compare(dst, src1, src2, mode, count)`      |
| Select  | 条件选择   | `Select(dst, mask, src1, src2, mode, count)` |

### Compare 比较模式（mode参数必须为字符串）：

- `"EQ"`: 等于
- `"NE"`: 不等于
- `"GT"`: 大于
- `"GE"`: 大于等于
- `"LT"`: 小于
- `"LE"`: 小于等于

### Select 选择模式（mode参数必须为字符串）：

- `"SEL_MODE_0"`

## 数据访问

| 函数       | 说明                                        | 语法                               |
|----------|-------------------------------------------|----------------------------------|
| GetValue | 获取张量元素，tensor 必须是LocalTensor              | `GetValue(tensor, index)`        |
| SetValue | 设置张量元素，tensor 必须是LocalTensor/GlobalTensor | `SetValue(tensor, index, value)` |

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

| 函数          | 说明            | 语法              | 返回值            |
|-------------|---------------|-----------------|----------------|
| GetBlockIdx | 获取当前AI Core索引 | `GetBlockIdx()` | i32, 范围[0, 15] |

## DSL约束

| 约束类型 | 限制                                                | 正确方法                                                                  |
|------|---------------------------------------------------|-----------------------------------------------------------------------|
| 写入次数 | VECIN禁止写入， VECCALC可以写多次， VECOUT 只能写一次（SetValue不算） | 可以在 VECCALC 上写入多次，再一次性搬运到VECOUT，但是air不提供显示搬运，需要用Adds(dst,src,0/0.0)技巧 |
