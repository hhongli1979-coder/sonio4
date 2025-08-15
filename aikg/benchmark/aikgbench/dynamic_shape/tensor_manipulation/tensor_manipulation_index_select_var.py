import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, dim):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, inp, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as index
        index = var_scale
        
        # torch.index_select(input, dim, index, *, out=None)
        # Returns a new tensor which indexes the input tensor along dimension dim using the entries in index.
        # Index selection is commonly used in neural networks for:
        # - Gathering specific elements from tensors
        # - Implementing embedding lookups
        # - Selecting specific features or samples
        return torch.index_select(inp, self.dim, index)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    shape1 = (256, 1024)
    inp1 = torch.randn(shape1, dtype=torch.float32)
    # Create index tensor selecting about 10% of the elements along dimension 0
    index_size1 = inp1.size(0)
    index1 = torch.randint(0, index_size1, [index_size1 // 10], dtype=torch.long)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape2 = (1024, 4096)
    inp2 = torch.randn(shape2, dtype=torch.float32)
    # Create index tensor selecting about 10% of the elements along dimension 0
    index_size2 = inp2.size(0)
    index2 = torch.randint(0, index_size2, [index_size2 // 10], dtype=torch.long)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    shape3 = (2048, 8192)
    inp3 = torch.randn(shape3, dtype=torch.float32)
    # Create index tensor selecting about 10% of the elements along dimension 0
    index_size3 = inp3.size(0)
    index3 = torch.randint(0, index_size3, [index_size3 // 10], dtype=torch.long)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    shape4 = (125, 3072)
    inp4 = torch.randn(shape4, dtype=torch.float32)
    # Create index tensor selecting about 10% of the elements along dimension 0
    index_size4 = inp4.size(0)
    index4 = torch.randint(0, index_size4, [index_size4 // 10], dtype=torch.long)
    
    return [
        [inp1, index1],  # Case 1 inputs
        [inp2, index2],  # Case 2 inputs
        [inp3, index3],  # Case 3 inputs
        [inp4, index4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Dimension along which to index
    # Extract params  # Index along the first dimension
    return [1]