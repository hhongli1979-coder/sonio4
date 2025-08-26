import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor):
        # torch.log2(input, *, out=None)
        # Returns a new tensor with the logarithm to the base 2 of the elements of input.
        # This operation is commonly used in neural networks for:
        # - Implementing certain loss functions
        # - Mathematical transformations in specialized layers
        # - Computing information-theoretic quantities (bits)
        return torch.log2(input_tensor)


def get_inputs_dyn_list():
    # Element-wise base-2 logarithm variation cases with both aligned and non-aligned shapes
    
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    inputs1 = torch.rand(256, 4096, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    inputs2 = torch.rand(125, 5120, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    inputs3 = torch.rand(512, 6144, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    inputs4 = torch.rand(1024, 8192, dtype=torch.float32) + 1e-6  # Adding small value to ensure positive values
    
    return [
        [inputs1],
        [inputs2],
        [inputs3],
        [inputs4]
    ]


def get_init_inputs():
    # No parameters needed for log2
    return []