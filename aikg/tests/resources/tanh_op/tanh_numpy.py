import numpy as np
class Model:
    def __init__(self):
        super(Model, self).__init__()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

batch_size = 16
dim = 16384

def get_inputs():
    return [np.random.randn(batch_size, dim).astype(np.float16)]

def get_init_inputs():
    return []