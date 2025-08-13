# Air语言基础文档

## 概述
Air是华为昇腾NPU的张量计算DSL。

## 核心限制
- **仅支持16个AI Core**：`GetBlockIdx()`返回[0,15]，无核心间通信
- **LocalTensor size必须是常量**：在kernel顶层定义
- **运算要求类型相同**：不支持混合类型运算
- **无标量函数**：Add/Sub/Exp等都是向量操作

## 基础语法

### 数据类型
- 标量：`i16`, `i32`, `f16`, `f32`
- 张量：`GlobalTensor<T>`, `LocalTensor`

### 变量声明
```air
const TILE_SIZE: i32 = 128;    // 不可变
mut sum: f32 = 0.0;            // 可变(仅f32)
```

### 循环与条件
```air
for i in count { }             // 0到count-1
for i in 1..10 { }            // 1到9
if cond { } else { }          // 不支持else if
```

### 类型转换（仅通过声明）
```air
const a: f16 = 1.0;
const b: f32 = a;  // 隐式转换
```

### 标量运算
```air
const c = a + b;   // 要求a和b类型相同
const d = a > b;   // 比较运算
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

## ⚠️ 不支持的语法

### Air不是C/Python子集，以下都不支持：
- 位运算：`<<`, `>>`, `&`, `|`, `^`
- 三元运算符：`a ? b : c`
- 复合赋值：`+=`, `-=`, `++`, `--`
- else if语法（用嵌套if-else）
- switch/case、while、do-while
- break/continue
- 函数式转换：`f32(val)`
- C风格转换：`(f32)val`
- 指针和引用

## ⚠️ 关键约束

### VECIN/VECOUT限制
```air
// 错误：VECIN不支持元素访问
const x = LocalTensor(VECIN, data, 128, 0);
const val = x[0];  // 错误！

// 正确：先搬到VECCALC
const x = LocalTensor(VECIN, data, 128, 0);
const calc = LocalTensor(VECCALC, f32, 128);
Adds(calc, x, 0.0, 128);
const val = calc[0];  // 现在可以访问
```

### 混合类型运算限制
```air
// 错误：不同类型不能运算
const a: f16 = 1.0;
const b: f32 = 2.0;``
const c = a + b;  // 错误！

// 正确：先转换为相同类型
const a_f32: f32 = a;
const c = a_f32 + b;
```

## 黄金法则
> **文档未明确说明的语法，Air都不支持！**
> **VECIN/VECOUT只能用于向量操作，不能访问元素！**
> **所有运算要求操作数类型相同！**