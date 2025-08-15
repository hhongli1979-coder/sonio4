import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dtype=torch.float32):
        super(Model, self).__init__()
        self.dtype = dtype

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.tensor.to(dtype, non_blocking=False, copy=False, memory_format=torch.preserve_format)
        # Casts the tensor to the specified dtype.
        # This operation is commonly used in neural networks for:
        # - Converting between data types for compatibility
        # - Reducing memory usage (e.g., float32 to float16)
        # - Meeting the requirements of specific operations
        return var.to(self.dtype)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inputs = torch.randn(1024, 4096, dtype=torch.float64)  # Starting with float64 to cast to float32
    return [inputs]


def get_init_inputs():
    # Parameters for cast
    params = {
        'dtype': torch.float32  # Target dtype
    }
    return []