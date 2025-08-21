import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, reduction="sum"):
        super(Model, self).__init__()
        self.reduction = reduction

    def forward(self, input_tensor, index_tensor, src_tensor):
        # ScatterAddWithSorted operation
        # This operation is commonly used in neural networks for:
        # - Accumulating values at specific indices
        # - Used in sparse operations and graph neural networks
        # - Implementing message passing in graphs
        
        # Perform scatter add operation
        result = torch.scatter_add(input_tensor, 0, index_tensor, src_tensor)
        
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    input_tensor = torch.randn(3, 3, dtype=torch.float32)
    index_tensor = torch.tensor([[0, 1, 2], [2, 0, 1]], dtype=torch.int64)
    src_tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    return [input_tensor, index_tensor, src_tensor]

def get_init_inputs():
    # Parameters for ScatterAddWithSorted operation
    reduction = "sum"  # Reduction method
    return [reduction]