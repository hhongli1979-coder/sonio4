"""配置管理模块"""
import os

# 框架配置
FRAMEWORK = "numpy"  # 可选: "mindspore", "torch", "numpy"
DSL = "air"
BACKEND = "cpu"
ARCH = "ascend910b4"

os.environ['AIKG_USE_MOCK'] = '0'
# Mock模式配置
USE_MOCK = os.environ['AIKG_USE_MOCK'] == '1'
# DEEPSEEK_API_KEY = os.environ.get('AIKG_DEEPSEEK_API_KEY', 'sk-924faed8ca804f2aa5443d2ac1a7f8f3')
DEEPSEEK_API_KEY = os.environ.get('AIKG_DEEPSEEK_API_KEY', 'sk-d230f4d223bf42259f08eef561dab972')  # 99块钱
# DEEPSEEK_API_KEY = os.environ.get('AIKG_DEEPSEEK_API_KEY', 'sk-f9dfec7507d1482d9dae261d24886789')

# 环境变量配置
AIKG_STREAM_OUTPUT = 'on'

# 并发配置
MAX_CONCURRENT_TASKS = 20 if os.environ.get('AIKG_VLLM_API_BASE', '') == '' else 4

# Benchmark索引配置
BENCHMARK_INDICES_MAP = {
    'activation': [
        19,  # 'relu' # block <= 8
        20,  # 'leakyrelu' # 使用已有的api
        30,  # softsign # const 必须 带类型。
        28,  # hardsigmoid # const 不允许字面量计算。
        21,  # 'sigmoid'
        25,  # swish
        27,  # selu
        22,  # tanh
        29,  # softplus
        26,  # gelu # power 接口重载
        31,  # elu
        32,  # hardtanh
        88,  # mingptnewgelu
    ],  # 13
    'reduce': [
        23,  # softmax
        24,  # logsoftmax
        47,  # sum_reduction_over_a_dimension
        48,  # mean_reduction_over_a_dimension
        49,  # max_reduction_over_a_dimension
        50,  # product_reduction_over_a_dimension
        53,  # min_reduction

    ],  # 6
    'norm': [
        38,  # l1norm_
        39,  # l2norm_
        40,  # layernorm
        37,  # frobeniusnorm_
        36,  # rmsnorm_
        35,  # groupnorm_
        34,  # instancenorm
        33,  # batchnorm
    ],  # 8
    'loss': [
        94,  # mseloss
        95,  # crossentropyloss
        96,  # huberloss
        97,  # cosinesimilarityloss
        98,  # kldivloss
        99,  # tripletmarginloss_numpy.py
        100,  # hingeloss
    ],  # 7
    'pooling': [
        41,  # max_pooling_1d
        42,  # max_pooling_2d
        43,  # Max_Pooling_3D
        44,  # average_pooling_1d
        45,  # average_pooling_2d
        46,  # average_pooling_3d
    ],  # 6
    'cumsum': [
        89,  # cumsum
        90,  # cumprod
        91,  # cumsum_reverse
        92,  # cumsum_exclusive
        93,  # masked_cumsum
        51,  # argmax_over_a_dimension
        52,  # argmin_over_a_dimension
    ],  # 7
    'examples': [
        19,  # relu
        23,  # softmax
        27,  # selu
        47,  # sum_reduction
        96,  # huberloss
        52,  # argmin_over_a_dimension
        33,  # batchnorm
        46,  # average_pooling_3d
        93,  # masked_cumsum
    ]
}

# 13 + 6 + 8 + 8 + 6 + 7 = 48

# 默认测试索引
DEFAULT_BENCHMARK_INDICES = [
    19,  # relu
]


def get_benchmark_indices(test_types=None):
    """获取测试索引
    
    Args:
        test_types: 测试类型列表或单个测试类型字符串，可选值：'activation', 'reduce', 'norm', 'loss', 'pooling', 'cumsum'
                   如果为None，返回默认测试索引
    
    Returns:
        list: 测试索引列表
    """
    if test_types is None:
        return DEFAULT_BENCHMARK_INDICES

    # 如果是字符串，转换为列表
    if isinstance(test_types, str):
        test_types = [test_types]

    all_indices = []
    for test_type in test_types:
        if test_type == 'all':
            # 返回所有支持的测试（排除not_support）
            for key, indices in BENCHMARK_INDICES_MAP.items():
                if key != 'not_support':
                    all_indices.extend(indices)
        else:
            # 获取特定测试类型的索引
            indices = BENCHMARK_INDICES_MAP.get(test_type, DEFAULT_BENCHMARK_INDICES)
            all_indices.extend(indices)
    
    return list(set(all_indices))  # 去重


def setup_environment():
    """设置环境变量"""
    os.environ['AIKG_STREAM_OUTPUT'] = AIKG_STREAM_OUTPUT
    if USE_MOCK:
        os.environ['AIKG_DEEPSEEK_API_KEY'] = 'mock-key'
    else:
        os.environ['AIKG_DEEPSEEK_API_KEY'] = DEEPSEEK_API_KEY
        os.environ['AIKG_MOONSHOT_API_KEY'] = 'sk-thj6ovIMxhPqRqcv9zd0LpukVEovD3FRUtnciG2NwwxoMW9E'

    # 启用验证调试模式
    os.environ['AIKG_DEBUG_VERIFY'] = '0'

    # 设置日志级别为DEBUG，以显示agent_base.py中的调试信息
    os.environ['AIKG_LOG_LEVEL'] = '0'  # 0表示DEBUG级别
