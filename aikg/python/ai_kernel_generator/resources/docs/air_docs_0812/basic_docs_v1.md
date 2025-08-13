# Air语言基础文档

## 1. 概述

Air是一种用于华为昇腾NPU的张量计算DSL。


### 核心特性
- **内存层次**：Global Memory (GM) ↔ Local Memory (LM)
- **Pipeline模型**：VECIN → VECCALC → VECOUT

## 2. DSL语法特性

Air是专为NPU设计的领域特定语言(DSL)，具有独特的语法特性，语法和主流语言（python/C）都有很大区别，不要使用文档和样例代码里没展示的语法。

### 2.1 函数定义
```air
def kernel_name(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    // 仅接受GlobalTensor参数，不支持标量参数
}
```

### 2.2 变量声明
```air
const TILE_SIZE: i32 = 128;         // 不可变变量
mut sum: f32 = 0.0;                 // 可变变量 仅支持f32
```

### 2.3 循环语法
```air
for i in count {
    // i从0到count-1
}

或

for tile_idx in 1..TILES_PER_CORE {
    // tile_idx从1到TILES_PER_CORE-1
}
```

### 2.4 数组访问
```air
// LocalTensor元素访问
const tile_max_val: f32 = tile_max[0];    // 读取第0个元素，语法糖，相当于 const tile_max_val = GetValue(tile_max, 0);
tile_max[0] = 1.0;                        // 写入第0个元素，语法糖，相当于 SetValue(tile_max, 0, 1.0);
```

### 2.5 条件语句
```air
// 基本 if 语句
if blockIdx < USED_CORES {
    // 执行计算
}

// if-else 语句
if condition {
    // 条件为真时执行
} else {
    // 条件为假时执行
}

// 嵌套的 if-else（Air不支持 else if）
if condition1 {
    // 条件1为真
} else {
    if condition2 {
        // 条件1为假，条件2为真
    } else {
        // 条件1和条件2都为假
    }
}
```

**重要限制**：Air **不支持** `else if` 语法，需要使用嵌套的 if-else 结构来实现多条件分支。

### 2.6 数据类型
- **标量**：`i16`, `i32`, `f16`, `f32`
- **张量**：`GlobalTensor<T>`, `LocalTensor 类型继承自GlobalTensor<T>`，其中T是数据类型

### 2.7 类型转换与运算约束
```air
// 通过类型声明进行隐式转换
const fp16_value: f16 = 1.0;
const fp32_value: f32 = fp16_value;  // 声明为f32，自动转换

// 从LocalTensor读取时的类型转换
const x_local = LocalTensor(VECIN, x, 128, 0);  // x是f16类型
const current_value: f32 = x_local[0];          // 通过类型声明隐式转换

// 混合类型运算（错误示例）
const a: f16 = 1.0;
const b: f32 = 2.0;
// const c = a + b;  // 错误！不支持f16和f32直接运算

// 正确做法：先转换为相同类型
const a: f16 = 1.0;
const b: f32 = 2.0;
const a_f32: f32 = a;  // 先将f16转换为f32
const c = a_f32 + b;   // 现在可以运算（都是f32）
```

**重要约束**：
1. Air仅支持通过类型声明的隐式转换，不支持C风格的`(type)value`或函数式`f32(value)`转换
2. **不支持混合类型运算**：所有参与运算的操作数必须是相同类型
3. 进行运算前必须先通过类型声明将操作数转换为相同类型

## 3. 内存管理

### 3.1 LocalTensor创建
```air
// 基础语法
const tensor = LocalTensor(position, source, size, offset);

// position参数：
// - VECIN: 输入队列（作为向量运算api的输入，会自动从GlobalTensor加载数据）
// - VECOUT: 输出队列（作为向量运算api的输出，会自动将结果写回GlobalTensor）  
// - VECCALC: 计算缓冲区（仅用于临时存储）
```

**核心概念**：LocalTensor通过position参数自动管理数据传输，无需手动调用数据搬移API。

**size参数约束**：
- 必须是kernel函数**顶层**定义的常量

### 3.2 数据处理模式
- **Tile模式**：适用于分块处理

## 4. 标量运算

### 4.1 基本原则
**重要**：Air中所有函数（Add、Sub、Min、Max、Exp、Sqrt等）都是**向量操作**，不能用于标量计算。

### 4.2 标量运算方式
```air
// 基本运算符（要求操作数类型相同）
const a: f32 = 1.0;
const b: f32 = 2.0;
const c = a + b;   // 加法
const c = a - b;   // 减法
const c = a * b;   // 乘法
const c = a / b;   // 除法

// 混合类型需要先转换
const x: f16 = 1.0;
const y: f32 = 2.0;
const x_f32: f32 = x;  // 先转换为相同类型
const z = x_f32 + y;    // 然后才能运算

// 比较运算符（同样要求类型相同）
const result = a > b;   // 大于
const result = a < b;   // 小于
const result = a >= b;  // 大于等于
const result = a <= b;  // 小于等于
const result = a == b;  // 等于
const result = a != b;  // 不等于
```

**注意**：所有运算符都要求操作数类型相同，不支持混合类型的直接运算。

## 5. 编程模式

### 5.1 Tile模式（分块处理）
```air
def relu_custom(x : GlobalTensor<f16>, z : GlobalTensor<f16>) {
    const BLOCK_LENGTH : i32 = 256;
    const TILE_LENGTH : i32 = 128;  // 必须是常量！
    // 实际需要的核心数;
    const USED_CORES : i32 = 15;
    const blockIdx = GetBlockIdx();
    // 只有前15个核心执行计算;
    if blockIdx < USED_CORES {
        // 每个block处理256个元素，需要15个block;
        // 每个block处理2个tile;
        for i in 2 {
            const offset = blockIdx * BLOCK_LENGTH + i * TILE_LENGTH;
            // 注意：TILE_LENGTH是常量，offset可以是运行时值
            const x_local = LocalTensor(VECIN, x, TILE_LENGTH, offset);
            const z_local = LocalTensor(VECOUT, z, TILE_LENGTH, offset);
            Relu(z_local, x_local, TILE_LENGTH);
        }
    }
}
```

**核心调度说明**：
- 昇腾设备最多16个AI Core，`GetBlockIdx()`返回[0, 15]
- 不支持核心间通信，如果逻辑上需要，则只能单核处理

## ⚠️ **重要警告：Air DSL 语法限制**

### **Air 是独立的 DSL，不是 C/Python 的子集**

Air 有自己独特的语法规则，**不能假设其他语言的语法在 Air 中可用**。以下是常见的错误假设：

#### ❌ **Air 不支持的语法（常见错误）**：
```air
// 错误示例 - 这些语法在 Air 中都不支持！

// 1. 位运算符
const val = 1 << 3;        // 错误！不支持 << >> & | ^ 等位运算
const mask = a & 0xFF;     // 错误！

// 2. 三元运算符
const result = a > b ? a : b;  // 错误！不支持三元运算符

// 3. 复合赋值运算符  
x += 1;                    // 错误！不支持 += -= *= /= 等
x++;                       // 错误！不支持自增自减

// 4. else if 语法
if (a > 0) {
} else if (a < 0) {       // 错误！必须用嵌套 if-else
} 

// 5. switch/case 语句
switch (value) {           // 错误！Air 没有 switch
    case 1: ...
}

// 6. while/do-while 循环
while (condition) { }      // 错误！只支持 for 循环
do { } while (condition);  // 错误！

// 7. break/continue 语句
for i in 10 {
    if (i > 5) break;      // 错误！不支持 break/continue
}

// 8. 函数式类型转换
const val = f32(int_val);  // 错误！不支持函数式转换

// 9. C 风格类型转换
const val = (f32)int_val;  // 错误！不支持 C 风格转换

// 10. 指针和引用
const ptr = &variable;     // 错误！Air 没有指针概念
```

#### ✅ **请只使用文档中明确说明的语法**：

1. **变量声明**：只有 `const` 和 `mut`（mut 仅支持 f32）
2. **循环**：只有 `for i in count` 和 `for i in start..end`
3. **条件**：只有 `if` 和 `if-else`（不支持 else if）
4. **运算符**：只有基本算术运算符（`+` `-` `*` `/`）和比较运算符（`>` `<` `>=` `<=` `==` `!=`）
5. **类型转换**：只能通过类型声明进行隐式转换
6. **向量操作**：只能使用文档中列出的 API 函数

### 🔴 **黄金法则**

> **如果文档中没有明确提到某个语法或功能，那么 Air 就不支持它！**

不要基于 C、C++、Python 或其他语言的经验来猜测 Air 的语法。Air 是为特定硬件设计的领域特定语言，有严格的语法限制。

## ⚠️ **LocalTensor 使用约束**

### **VECIN/VECOUT/VECCALC 的关键区别**

不同位置（position）的 LocalTensor 有严格的使用限制：

#### ❌ **VECIN 的限制（最常见错误）**
```air
// 错误！VECIN 不支持元素访问
const x_tile = LocalTensor(VECIN, x, 128, 0);
const val = x_tile[0];  // 错误！VECIN 不支持 GetValue/下标访问
x_tile[0] = 1.0;        // 错误！VECIN 不支持 SetValue

// 正确做法：先搬到 VECCALC
const x_tile = LocalTensor(VECIN, x, 128, 0);
const x_calc = LocalTensor(VECCALC, f32, 128);
Adds(x_calc, x_tile, 0.0, 128);  // 使用向量操作搬运数据
const val = x_calc[0];            // 现在可以访问元素了
```

#### **LocalTensor 位置约束总结**

| Position | 用途 | 支持向量操作 | 支持元素访问 | 写入限制 |
|----------|------|-------------|-------------|----------|
| **VECIN** | 输入队列 | ✅ 可作为向量操作的源 | ❌ 不支持 `[]` 访问 | ❌ 禁止写入 |
| **VECCALC** | 计算缓冲 | ✅ 支持所有向量操作 | ✅ 支持 `[]` 读写 | ✅ 可多次写入 |
| **VECOUT** | 输出队列 | ✅ 可作为向量操作的目标 | ❌ 不支持 `[]` 访问 | ⚠️ 只能写一次 |

#### **典型的数据处理流程**
```air
// 1. 从全局内存加载到 VECIN
const input = LocalTensor(VECIN, global_input, 128, offset);

// 2. 搬到 VECCALC 进行处理（如果需要元素级操作）
const calc_buf = LocalTensor(VECCALC, f32, 128);
Adds(calc_buf, input, 0.0, 128);

// 3. 在 VECCALC 上进行元素级处理
for i in 128 {
    calc_buf[i] = calc_buf[i] * 2.0;  // 只有 VECCALC 支持这种操作
}
``
// 4. 写回到 VECOUT
const output = LocalTensor(VECOUT, global_output, 128, offset);
Adds(output, calc_buf, 0.0, 128);
```

### 🔴 **记住**
> **VECIN 和 VECOUT 只能用于向量操作，不能直接访问元素！**
> 
> 如果需要元素级访问，必须先将数据搬到 VECCALC。
