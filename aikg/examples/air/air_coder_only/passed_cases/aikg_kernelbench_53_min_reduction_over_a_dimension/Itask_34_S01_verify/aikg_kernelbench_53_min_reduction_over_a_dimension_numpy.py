import numpy as np

class Model:
    """
    NumPy实现的模型类
    """

    def __init__(self):
        self.dim = 1

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.min(x, axis=1, keepdims=False)


batch_size = 16
dim1 = 128
dim2 = 128


def get_inputs():
    x = np.random.randn(batch_size, dim1, dim2).astype(np.float32)
    return [x]


def get_init_inputs():
    return []  # Example, change to desired dimension

