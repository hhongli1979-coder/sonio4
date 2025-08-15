import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, reduction="sum"):
        super(Model, self).__init__()
        self.reduction = reduction

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # ScatterAddWithSorted operation
        # This operation is commonly used in neural networks for:
        # - Accumulating values at specific indices
        # - Used in sparse operations and graph neural networks
        # - Implementing message passing in graphs
        
        # Using var_scale as the index tensor and indices as the source tensor
        input_tensor = var
        index_tensor = var_scale if var_scale is not None else torch.tensor([[0, 1, 2], [2, 0, 1]], dtype=torch.int64)
        src_tensor = indices if indices is not None else torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        
        # Perform scatter add operation
        result = torch.scatter_add(input_tensor, 0, index_tensor, src_tensor)
        
        return result


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    var1 = torch.randn(4, 4, dtype=torch.float32)
    var_scale1 = torch.tensor([[0, 1, 2], [2, 0, 1]], dtype=torch.int64)
    indices1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    var2 = torch.randn(32, 1024, dtype=torch.float32)
    var_scale2 = torch.randint(0, 32, (32, 512), dtype=torch.int64)
    indices2 = torch.randn(32, 512, dtype=torch.float32)
    
    # Case 3: Large shapes
    var3 = torch.randn(64, 2048, dtype=torch.float32)
    var_scale3 = torch.randint(0, 64, (64, 1024), dtype=torch.int64)
    indices3 = torch.randn(64, 1024, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    var4 = torch.randn(25, 768, dtype=torch.float32)
    var_scale4 = torch.randint(0, 25, (25, 384), dtype=torch.int64)
    indices4 = torch.randn(25, 384, dtype=torch.float32)
    
    return [
        [var1, var_scale1, indices1],  # Case 1 inputs
        [var2, var_scale2, indices2],  # Case 2 inputs
        [var3, var_scale3, indices3],  # Case 3 inputs
        [var4, var_scale4, indices4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for ScatterAddWithSorted operation
    params = {
        'reduction': "sum"  # Reduction method
    }
    return []