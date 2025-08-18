# Air语言基础文档

## 概述
Air是华为昇腾NPU的张量计算DSL。

## 核心限制
- **仅支持16个AI Core**：`GetBlockIdx()`返回[0,15]，无核间同步
- **LocalTensor size必须是常量**：编译时确定
- **运算要求类型匹配**：必须先转换到相同类型
- **不支持辅助函数**：只能定义一个kernel函数
- **基本检查**：不能有未定义变量或重名变量

## 基础语法

### 保留关键词（不能作为变量名）
```
def, return, const, mut, true, false, for, in, if, else, as,
Pipe, print, VECIN, VECOUT, GlobalTensor, Tensor,
i8, i16, i32, i64, u8, u16, u32, u64, f16, f32, f64,
index  // ⚠️ 特别注意：index 是关键词，不能作为变量名！
```

### 数据类型
- 标量：`i16`, `i32`, `f16`, `f32`, `f64`
- 张量：`GlobalTensor<T>`, `LocalTensor`

### 变量声明
```air
const TILE_SIZE: i32 = 128;    // 不可变
mut sum: f32 = 0.0;            // 可变标量

// ⚠️ 命名陷阱：避免使用关键词
// const index: i32 = 0;       // 错误！index 是关键词
// const mut: f32 = 1.0;       // 错误！mut 是关键词
// const Tensor: i32 = 5;      // 错误！Tensor 是关键词

// ✅ 正确的变量名
const idx: i32 = 0;           // 使用 idx 代替 index
const tensor_idx: i32 = 5;    // 或其他描述性名称
```

### 循环与条件
```air
for i in count { }             // 0到count-1，不支持step
for i in 1..10 { }            // 1到9
if cond { } else { }          // 不支持else if
```

### 类型转换
```air
// C风格显式转换（仅支持标量）
const b: f32 = (f32)a;  // a必须是标量

// 声明时隐式转换（支持）
const c: f32 = a;  // a自动转换为f32

// 张量元素的类型转换
const converted: f32 = (f32)tensor[0];  // 先取值tensor[0]，再转换为f32

// ⚠️ 字面量默认类型
// 浮点字面量默认为f64，整数字面量默认为i32
const x: f32 = 0.0;  // 0.0是f64，会隐式转换为f32
const y: f32 = (f32)0.0;  // 或显式转换
```

### 标量运算
```air
const c = a + b;   // 要求a和b类型完全相同
const d = a > b;   // 比较运算

// 复合赋值（支持）
mut x: f32 = 10.0;
x += 5.0;   // x = x + 5.0
x -= 3.0;   // x = x - 3.0
x *= 2.0;   // x = x * 2.0
x /= 4.0;   // x = x / 4.0
++x;        // x = x + 1
--x;        // x = x - 1
```

## 内存模型

### Pipeline：VECIN → VECCALC → VECOUT

| Position | 向量操作 | 元素访问 | 写入 |
|----------|---------|---------|------|
| VECIN    | ✅源     | ❌      | ❌   |
| VECCALC  | ✅全部   | ✅读写   | ✅多次|
| VECOUT   | ✅目标   | ❌      | ⚠️一次|

### LocalTensor使用
```air
// 输入：自动从GlobalTensor加载
const input = LocalTensor(VECIN, global_x, 128, offset);

// 计算：支持元素访问
const calc = LocalTensor(VECCALC, f32, 128);
calc[0] = 1.0;  // 仅VECCALC支持

// 输出：自动写回GlobalTensor
const output = LocalTensor(VECOUT, global_z, 128, offset);
```

## 编程模式示例

### Tile分块处理
```air
def kernel(x: GlobalTensor<f16>, z: GlobalTensor<f16>) {
    const TILE_SIZE: i32 = 128;  // 必须常量
    const blockIdx = GetBlockIdx();
    
    if blockIdx < 15 {  // 15个核心处理
        for i in 2 {    // 每核心2个tile
            const offset = blockIdx * 256 + i * TILE_SIZE;
            const x_tile = LocalTensor(VECIN, x, TILE_SIZE, offset);
            const z_tile = LocalTensor(VECOUT, z, TILE_SIZE, offset);
            Relu(z_tile, x_tile, TILE_SIZE);
        }
    }
}
```

### 单个元素输出
```air
// 错误：对单个元素使用LocalTensor(VECOUT)和Duplicate

// 正确：直接写GlobalTensor
z[0] = value;  // 简单高效
```

## ⚠️ 不支持的语法

- **匿名块**：不支持独立的 `{ }` 代码块
- **三元表达式**：C风格 `a ? b : c` 和 Python风格 `b if a else c`
- **切片操作**：仅支持 `[index]`，不支持 `[start:end]`
- **for循环step**：只支持步长为1，不支持自定义步长
- **else if**：用嵌套if-else代替
- **位运算**：`<<`, `>>`, `&`, `|`, `^`
- **switch/case、while、do-while**
- **break/continue**
- **指针和引用**

## ⚠️ 关键约束

### VECIN/VECOUT限制
```air
// 错误：VECIN不支持元素访问
const x = LocalTensor(VECIN, data, 128, 0);
const val = x[0];  // 错误！

// 正确：先搬到VECCALC
const x = LocalTensor(VECIN, data, 128, 0);
const calc = LocalTensor(VECCALC, f32, 128);
Add(calc, x, 0.0, 128);
const val = calc[0];  // 现在可以访问
```

### 类型匹配要求
```air
// 错误：不同类型不能运算
const a: f16 = 1.0;
const b: f32 = 2.0;
const c = a + b;  // 错误！

// 正确：先转换为相同类型
const a_f32: f32 = (f32)a;
const c = a_f32 + b;
```

### 字面量类型陷阱
```air
// 常见错误：字面量类型不匹配
mut loss: f32 = 0.0;
if loss < 0.0 {  // 错误！0.0是f64，loss是f32
    loss = 0.0;
}

// 正确做法：显式转换
if loss < (f32)0.0 {
    loss = (f32)0.0;
}

// 或定义常量
const ZERO: f32 = 0.0;
if loss < ZERO {
    loss = ZERO;
}
```

## 核心原则
- **类型必须匹配**：所有运算要求操作数类型相同
- **VECIN/VECOUT限制**：只能用于向量操作，不能访问元素
- **单核编程模型**：避免核间同步需求

## ⚠️ 重要提醒
**Air不是Python或C的子集！** Air有自己独特的语法规则：
- for循环语法是 `for i in count` 或 `for i in start..end`，不是Python的range
- 类型转换使用C风格 `(type)value` 或声明时转换，不是Python风格
- 不支持任何形式的三元表达式
- 不支持切片、不支持step、不支持else if

**编译器会严格检查**：未定义变量、重名变量、类型不匹配都会报错。