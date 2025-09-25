# PyAir API Documentation
## Table of Contents
- [Abs](#abs)
- [Add](#add)
- [Cast](#cast)
- [Compare](#compare)
- [CumSum](#cumsum)
- [Div](#div)
- [Duplicate](#duplicate)
- [Exp](#exp)
- [GetBlockIdx](#getblockidx)
- [LeakyRelu](#leakyrelu)
- [Ln](#ln)
- [LocalTensor](#localtensor)
- [Max](#max)
- [Min](#min)
- [Mul](#mul)
- [Reciprocal](#reciprocal)
- [ReduceMax](#reducemax)
- [ReduceMin](#reducemin)
- [ReduceSum](#reducesum)
- [Relu](#relu)
- [Select](#select)
- [Sqrt](#sqrt)
- [Sub](#sub)
- [Tanh](#tanh)
- [sqrt](#sqrt)

---

## Abs

```
Abs(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Add

```
Add(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Cast

```
Cast(dst: 'LocalTensor[T]', src: 'LocalTensor[S]', round_mode: 'std::string', size: <function i32 at 0x7c260ea7dd80>)
    round_mode must be "Enum::RoundMode::CAST_NONE"
```

## Compare

```
Compare(dst_mask: 'LocalTensor[u8]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', cmp_mode: 'std::string', size: <function i32 at 0x7c260ea7dd80>)
    cmp_mode 只能为 "Enum::GT", "Enum::GE", "Enum::LT", "Enum::LE", "Enum::EQ", "Enum::NE" 之一
```

## CumSum

```
CumSum(dst: 'LocalTensor[T]', lastRow: 'LocalTensor[T]', src: 'LocalTensor[T]', cumsum_info: Tuple[i32, i32])
    cumsum_info = (1, len)
```

## Div

```
Div(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Duplicate

```
Duplicate(dst: 'LocalTensor[T]', value: 'T', size: <function i32 at 0x7c260ea7dd80>)
```

## Exp

```
Exp(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## GetBlockIdx

```
GetBlockIdx() -> <function i32 at 0x7c260ea7dd80>
    Get the current block
    以用只有16个核，blockIdx范围是0-15
```

## LeakyRelu

```
LeakyRelu(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', scalar: 'T', size: <function i32 at 0x7c260ea7dd80>)
```

## Ln

```
Ln(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## LocalTensor

```
LocalTensor(position: pyair.impl.vector_impl.Postion, *args) -> Any
    两种规格
    1. LocalTensor(VECCALC, dtype, buffer_len)
        用于计算的临时buffer，buffer_len 需要是编译期常量
        一般在最开始定义，后续的计算都可以使用
    2. LocalTensor(VECIN/VECOUT, global_tensor, copy_lens, offset, buffer_len, buffer_num)
        用于和GlobalTensor交互的API，buffer_len 需要是编译期常量，copy_lens是实际copy的长度，offset是GlobalTensor的偏移位置，buffer_num是buffer数量（目前只能是1）
        VECIN 会自动把GlobalTensor的数据copy到LocalTensor
        VECOUT 可以作为中间计算步骤的dst，可以多次写入，声明周期内最后一次写入后，会自动把LocalTensor的数据copy到GlobalTensor
        一般在循环体内定义，生命周期和内存自动申请，释放，数据自动copy有关
    buffer_size = buffer_len * element_size 必须是32字节的整数倍
    buffer_len 为1 就不能使用本api，直接使用src_global[src_idx] 读取单个数据，使用dst_global[dst_idx] = value 写入单个数据
```

## Max

```
Max(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Min

```
Min(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Mul

```
Mul(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Reciprocal

```
Reciprocal(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## ReduceMax

```
ReduceMax(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', work_tensor: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
    work_tensor 大小是 32bytes
```

## ReduceMin

```
ReduceMin(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', work_tensor: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
    work_tensor 大小是 32bytes
```

## ReduceSum

```
ReduceSum(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', work_tensor: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
    work_tensor 大小是 32bytes
```

## Relu

```
Relu(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Select

```
Select(dst: 'LocalTensor[T]', mask: 'LocalTensor[u8]', src_true: 'LocalTensor[T]', src_false: 'LocalTensor[T]', sel_mode: 'std::string', size: <function i32 at 0x7c260ea7dd80>)
    sel_mode 只能为 "Enum::SEL_MODE_0"
```

## Sqrt

```
Sqrt(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Sub

```
Sub(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## Tanh

```
Tanh(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x7c260ea7dd80>)
```

## sqrt

```
sqrt(x: <function f32 at 0x7c260ea7e170>) -> <function f32 at 0x7c260ea7e170>
    仅支持f32类型
```

