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

def get_inputs():
    # Using shapes that are representative of large model computations
    var = torch.randn(3, 3, dtype=torch.float32)
    var_scale = torch.tensor([[0, 1, 2], [2, 0, 1]], dtype=torch.int64)
    indices = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    return [var, var_scale, indices]

def get_init_inputs():
    # Parameters for ScatterAddWithSorted operation
    params = {
        'reduction': "sum"  # Reduction method
    }
    return []