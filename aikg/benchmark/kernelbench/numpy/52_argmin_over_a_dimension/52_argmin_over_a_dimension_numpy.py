import numpy as np

class Model:
    """
    NumPy实现的模型类
    """

    def __init__(self):
        pass

    def __call__(self, x: np.ndarray, idx) -> np.ndarray:
        return np.argmin(x, axis=2)


batch_size = 16
dim1 = 256
dim2 = 256


def get_inputs():
    x = np.random.randn(batch_size, dim1, dim2).astype(np.float32)
    idx = np.broadcast_to(np.arange(dim2).astype(np.uint32), (batch_size, dim1, dim2))
    return [x, idx]


def get_init_inputs():
    return []

