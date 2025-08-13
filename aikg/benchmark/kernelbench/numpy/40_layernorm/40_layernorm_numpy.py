import numpy as np

class Model:
    """
    NumPy实现的模型类
    """

    def __init__(self):
        self.normalized_shape = (features, dim1, dim2)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        eps = 1e-5
        mean = np.mean(x, axis=(1, 2, 3), keepdims=True)
        var = np.var(x, axis=(1, 2, 3), keepdims=True)
        normalized = (x - mean) / np.sqrt(var + eps)
        return normalized


batch_size = 16
features = 4
dim1 = 8
dim2 = 256


def get_inputs():
    x = np.random.randn(batch_size, features, dim1, dim2).astype(np.float32)
    return [x]


def get_init_inputs():
    return []

