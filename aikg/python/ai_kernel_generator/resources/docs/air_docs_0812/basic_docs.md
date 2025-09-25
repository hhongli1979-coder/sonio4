### 约束：

- 顶层kernel要求
    1. 命名以 _custom 后缀结尾
    2. kernel只需要支持需求的输入规格，无需泛化，kernel不支持scalar入参，所有输入输出均为GlobalTensor，scalar参数作为常量定义在kernel里
    3. 输出GlobalTensor dtype 和 输入GlobalTensor dtype 保持一致
- 字面量
    1. VECIN VECOUT VECCALC
    2. f16, f32, i32, u8, u32, i16, bool
- air语法是自定义dsl，极度受限，需要注意以下易错点
    0. 仅需提供单个kernel，无需任何import语句
    1. 不支持while 循环， 不支持break, 不支持continue，不支持三元表达式
    2. for idx in start..end by step。 从start到end，步长step，不含end，step必须为正数
    3. 不支持负号，需要使用0.0 - val
    4. scalar变量声明时必须指定类型，比如 `const scalar_var: f32 = expr`
    5. 强类型，不支持scalar类型的隐式转换，比如 f32 / i32 会报错， 需要 先用 (f32)(i32_var) 转成f32再做除法 (c风格的强制类型转换)
    6. 默认为不可变类型，需要使用 `mut` 关键字声明可变变量，比如 `mut sum : f32 = 0.0`
- 硬件约束
    1. 受UB空间限制，TILE_LENGTH = 128, 需要分块处理
- 特殊kernel易错点
    1. mean pooling 算子 zero padding，需要注意分母不是有效值个数而是窗口大小
    2. pooling类kernel由于需要跳跃读，跳跃写，无法向量化，需要直接使用x[src_idx] 获取单个元素输入，再z[dst_idx] = val 对单个元素赋值
    3. loss类kernel由于只需要写一个元素回global tensor，需要使用z[0] = val 方式赋值
    4. loss类和pooling类以及reduce轴在dim0的kernel 只能使用单核处理（USED_BLOCKS = 1），不能使用多核并行
- 高频易错点
    1. 在考虑尾块时，tile_len 存在多次赋值，却并没有声明为 mut 类型
    2. scalar和tensor不能混用，Duplicate 可以把将scalar值广播到tensor里，tensor[idx] 可以读取tensor单个元素 为scalar
    3. 不支持显示的内存管理，请使用LocalTensor这个API 
    4. 只有16个核心，需要先分核，核内再分块
    5. air语法是自定义dsl，极度受限，不支持while 循环， 不支持break, 不支持continue，不支持三元表达式
- 性能优化
    1. 尽量使用向量化api，输入输出优先使用LocalTensor(VECIN/VECOUT) API，而不是逐元素读写
    2. 优先使用直接的api，而不是组合实现
- 精度提示
    1. 需要考虑数值稳定性，比如sigmod