import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dtype=torch.float32):
        super(Model, self).__init__()
        self.dtype = dtype

    def forward(self, input_tensor):
        # torch.tensor.to(dtype, non_blocking=False, copy=False, memory_format=torch.preserve_format)
        # Casts the tensor to the specified dtype.
        # This operation is commonly used in neural networks for:
        # - Converting between data types for compatibility
        # - Reducing memory usage (e.g., float32 to float16)
        # - Meeting the requirements of specific operations
        return input_tensor.to(self.dtype)


def get_inputs_dyn_list():
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    inputs1 = torch.randn(256, 4096, dtype=torch.float64)  # Starting with float64 to cast to float32
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    inputs2 = torch.randn(125, 5120, dtype=torch.float64)  # Starting with float64 to cast to float32
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    inputs3 = torch.randn(512, 6144, dtype=torch.float64)  # Starting with float64 to cast to float32
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    inputs4 = torch.randn(1024, 8192, dtype=torch.float64)  # Starting with float64 to cast to float32
    
    return [
        [inputs1],  # Case 1 inputs
        [inputs2],  # Case 2 inputs
        [inputs3],  # Case 3 inputs
        [inputs4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for cast
    params = {
        'dtype': torch.float32  # Target dtype
    }
    return []