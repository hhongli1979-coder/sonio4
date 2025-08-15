import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, from_val=0.0, to_val=1.0):
        super(Model, self).__init__()
        self.from_val = from_val
        self.to_val = to_val

    def forward(self, tensor, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as from_val and indices as to_val
        from_val = var_scale if var_scale is not None else self.from_val
        to_val = indices if indices is not None else self.to_val
        
        # torch.Tensor.uniform_(from=0.0, to=1.0, *, generator=None)
        # Fills the tensor with values drawn from the uniform distribution.
        # Uniform distribution sampling is commonly used in neural networks for:
        # - Weight initialization
        # - Random masking in dropout
        # - Data augmentation
        # - Generative models
        return tensor.uniform_(from_val, to_val)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    shape1 = (256, 1024)
    tensor1 = torch.empty(shape1, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape2 = (1024, 4096)
    tensor2 = torch.empty(shape2, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    shape3 = (2048, 8192)
    tensor3 = torch.empty(shape3, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    shape4 = (125, 3072)
    tensor4 = torch.empty(shape4, dtype=torch.float32)
    
    return [
        [tensor1],  # Case 1 inputs
        [tensor2],  # Case 2 inputs
        [tensor3],  # Case 3 inputs
        [tensor4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for uniform distribution
    params = {
        'from_val': 0.0,  # Lower bound of the uniform distribution
        'to_val': 1.0     # Upper bound of the uniform distribution
    }
    return []