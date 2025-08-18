import numpy as np

class Model:
    """
    NumPy实现的模型类
    """

    def __init__(self):
        pass

    def __call__(self, x) -> np.ndarray:
        return np.cumprod(x, axis=1)


batch_size = 128
input_shape = (4096,)


def get_inputs():
    return [np.random.randn(batch_size, *input_shape).astype(np.float32)]


def get_init_inputs():
    return []

