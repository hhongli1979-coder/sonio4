# PyAir API Documentation
## Table of Contents
- [Abs](#abs)
- [Add](#add)
- [AllocTensor](#alloctensor)
- [Cast](#cast)
- [Compare](#compare)
- [CumSum](#cumsum)
- [DataCopy](#datacopy)
- [DeQue](#deque)
- [Div](#div)
- [Duplicate](#duplicate)
- [EnQue](#enque)
- [Exp](#exp)
- [FreeTensor](#freetensor)
- [Get](#get)
- [GetBlockIdx](#getblockidx)
- [LeakyRelu](#leakyrelu)
- [Ln](#ln)
- [Max](#max)
- [Min](#min)
- [Mul](#mul)
- [Pipe](#pipe)
- [Queue](#queue)
- [Reciprocal](#reciprocal)
- [ReduceMax](#reducemax)
- [ReduceMin](#reducemin)
- [ReduceSum](#reducesum)
- [Relu](#relu)
- [Select](#select)
- [Sqrt](#sqrt)
- [Sub](#sub)
- [TBuf](#tbuf)
- [Tanh](#tanh)
- [load_input](#load_input)
- [range](#range)
- [sqrt](#sqrt)
- [store_output](#store_output)

---

## Abs

```
Abs(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Add

```
Add(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## AllocTensor

```
AllocTensor(queue)
```

## Cast

```
Cast(dst: 'LocalTensor[T]', src: 'LocalTensor[S]', round_mode: 'std::string', size: <function i32 at 0x785b43485d80>)
    round_mode must be "Enum::RoundMode::CAST_NONE"
```

## Compare

```
Compare(dst_mask: 'LocalTensor[u8]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', cmp_mode: 'std::string', size: <function i32 at 0x785b43485d80>)
    cmp_mode 只能为 "Enum::GT", "Enum::GE", "Enum::LT", "Enum::LE", "Enum::EQ", "Enum::NE" 之一
```

## CumSum

```
CumSum(dst: 'LocalTensor[T]', lastRow: 'LocalTensor[T]', src: 'LocalTensor[T]', workspace: 'LocalTensor[T]')
    # New reduction operation
```

## DataCopy

```
DataCopy(dst, src, params)
    ND->NZ 16x16 打包；整数参数时为线性拷贝；仅写入有效元素并标记写掩码
```

## DeQue

```
DeQue(queue)
```

## Div

```
Div(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Duplicate

```
Duplicate(dst: 'LocalTensor[T]', value: 'T', size: <function i32 at 0x785b43485d80>)
```

## EnQue

```
EnQue(queue, tensor)
```

## Exp

```
Exp(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## FreeTensor

```
FreeTensor(queue, tensor)
```

## Get

```
Get(tbuf)
```

## GetBlockIdx

```
GetBlockIdx() -> int
    Get the current block index 0-15
```

## LeakyRelu

```
LeakyRelu(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', scalar: 'T', size: <function i32 at 0x785b43485d80>)
```

## Ln

```
Ln(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Max

```
Max(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Min

```
Min(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Mul

```
Mul(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Pipe

```
Pipe()
```

## Queue

```
Queue(queue_id, dtype, buffer_num, size)
    queue_id must be one of [VECIN, VECOUT]
    size must be 16 倍数
```

## Reciprocal

```
Reciprocal(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## ReduceMax

```
ReduceMax(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', work_tensor: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## ReduceMin

```
ReduceMin(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', work_tensor: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## ReduceSum

```
ReduceSum(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', work_tensor: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Relu

```
Relu(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Select

```
Select(dst: 'LocalTensor[T]', mask: 'LocalTensor[u8]', src_true: 'LocalTensor[T]', src_false: 'LocalTensor[T]', sel_mode: 'std::string', size: <function i32 at 0x785b43485d80>)
    sel_mode 只能为 "Enum::SEL_MODE_0"
```

## Sqrt

```
Sqrt(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## Sub

```
Sub(dst: 'LocalTensor[T]', src0: 'LocalTensor[T]', src1: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## TBuf

```
TBuf(dtype, size)
```

## Tanh

```
Tanh(dst: 'LocalTensor[T]', src: 'LocalTensor[T]', size: <function i32 at 0x785b43485d80>)
```

## load_input

```
load_input(queue: "Queue[('VECIN', 'dtype', 1)]", global_tensor: 'GlobalTensor[dtype]', offset: <function i32 at 0x785b43485d80>, tile_size: <function i32 at 0x785b43485d80>, dtype: <function i32 at 0x785b43485d80>) -> 'LocalTensor[dtype] | dtype'
    将 AllocTensor -> DataCopy -> EnQue -> DeQue 合并为单个函数调用
    dtype 为类型模板参数，需要queue，global_tensor的dtype一致
```

## range

```
range(end: <function i32 at 0x785b43485d80>)
    不支持2参数和3参数版本
```

## sqrt

```
sqrt(x: <function f32 at 0x785b43486170>) -> <function f32 at 0x785b43486170>
```

## store_output

```
store_output(queue: "Queue[('VECOUT', 'dtype', 1)]", global_tensor: 'GlobalTensor[dtype]', offset: <function i32 at 0x785b43485d80>, vecout_tensor: 'LocalTensor[dtype] | dtype', tile_size: <function i32 at 0x785b43485d80>, dtype: <function i32 at 0x785b43485d80>)
    vecout_tensor必须是通过AllocTensor(VECTOUT_queue)的VECOUT tensor
    组合api：EnQue -> DeQue -> DataCopy -> FreeTensor
    单个元素写入GlobalTensor don't use this api，please directly z[[0]] = val
```

