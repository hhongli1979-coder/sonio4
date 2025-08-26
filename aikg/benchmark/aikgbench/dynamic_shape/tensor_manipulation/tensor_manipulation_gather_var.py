import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim=None):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as index tensor
        index = var_scale
        # torch.gather(input, dim, index, *, sparse_grad=False, out=None)
        # Gathers values along an axis specified by dim.
        # For each element in the output tensor, it takes the value from the input tensor at the position
        # specified by the corresponding element in the index tensor.
        # This operation is commonly used in neural networks for:
        # - Implementing attention mechanisms
        # - Performing embedding lookups
        # - Selecting specific elements based on indices
        return torch.gather(var, dim=self.dim, index=index)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    # Index shape (256, 50) represents selecting 50 elements from each sample
    inp1 = torch.randn(256, 1024, dtype=torch.float32)
    index1 = torch.randint(0, 1024, (256, 50), dtype=torch.long)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    # Index shape (1024, 100) represents selecting 100 elements from each sample
    inp2 = torch.randn(1024, 4096, dtype=torch.float32)
    index2 = torch.randint(0, 4096, (1024, 100), dtype=torch.long)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    # Index shape (2048, 200) represents selecting 200 elements from each sample
    inp3 = torch.randn(2048, 8192, dtype=torch.float32)
    index3 = torch.randint(0, 8192, (2048, 200), dtype=torch.long)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    # Index shape (125, 75) represents selecting 75 elements from each sample
    inp4 = torch.randn(125, 3072, dtype=torch.float32)
    index4 = torch.randint(0, 3072, (125, 75), dtype=torch.long)
    
    return [
        [inp1, index1],  # Case 1 inputs
        [inp2, index2],  # Case 2 inputs
        [inp3, index3],  # Case 3 inputs
        [inp4, index4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Specific dim value for gathering
    # Gather along second dimension (features dimension)
    dim = 1
    return [dim]