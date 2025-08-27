import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input, weight):
        # torch.dot(input, weight)
        # Computes the dot product of two 1D tensors.
        # The dot product is calculated as the sum of the element-wise products.
        # This operation is commonly used in neural networks for:
        # - Computing similarity between vectors
        # - Implementing attention mechanisms
        # - Calculating projections in certain layers
        return torch.dot(input, weight)


def get_inputs_dyn_list():
    # Dot product with realistic shapes for large models
    
    # Case 1: Small vector size
    input1 = torch.randn(256, dtype=torch.float16)
    weight1 = torch.randn(256, dtype=torch.float16)
    
    # Case 2: Medium vector size
    input2 = torch.randn(512, dtype=torch.float16)
    weight2 = torch.randn(512, dtype=torch.float16)
    
    # Case 3: Medium vector size
    input3 = torch.randn(1024, dtype=torch.float16)
    weight3 = torch.randn(1024, dtype=torch.float16)
    
    # Case 4: Large vector size
    input4 = torch.randn(2048, dtype=torch.float16)
    weight4 = torch.randn(2048, dtype=torch.float16)
    
    # Case 5: Large vector size
    input5 = torch.randn(4096, dtype=torch.float16)
    weight5 = torch.randn(4096, dtype=torch.float16)
    
    # Case 6: Large vector size
    input6 = torch.randn(8192, dtype=torch.float16)
    weight6 = torch.randn(8192, dtype=torch.float16)
    
    # Case 7: Very large vector size
    input7 = torch.randn(16384, dtype=torch.float16)
    weight7 = torch.randn(16384, dtype=torch.float16)
    
    # Case 8: Special case: small vector size
    input8 = torch.randn(128, dtype=torch.float16)
    weight8 = torch.randn(128, dtype=torch.float16)
    
    # Case 9: Special case: medium vector size
    input9 = torch.randn(3072, dtype=torch.float16)
    weight9 = torch.randn(3072, dtype=torch.float16)
    
    # Case 10: Balanced case
    input10 = torch.randn(6144, dtype=torch.float16)
    weight10 = torch.randn(6144, dtype=torch.float16)
    
    return [
        [input1, weight1],
        [input2, weight2],
        [input3, weight3],
        [input4, weight4],
        [input5, weight5],
        [input6, weight6],
        [input7, weight7],
        [input8, weight8],
        [input9, weight9],
        [input10, weight10]
    ]


def get_init_inputs():
    # No parameters needed for dot product
    return []