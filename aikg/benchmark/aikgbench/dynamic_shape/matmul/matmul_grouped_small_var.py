import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Grouped Matrix Multiplication operation that performs grouped matrix multiplication with routing.
    This operation is commonly used in neural networks for:
    - Mixture of Experts (MoE) models
    - Efficiently computing multiple matrix multiplications with different weights
    - Used in models like Mixtral and other sparse architectures
    
    Formula: For each group, compute input @ weight[group] + bias[group]
    """
    def __init__(self, num_groups=4, out_features=128):
        super(Model, self).__init__()
        self.num_groups = num_groups
        self.out_features = out_features

    def forward(self, input, weight, indices):
        # Grouped matrix multiplication using input and weight
        # indices represent routing information
        
        batch_size = input.shape[0]
        in_features = input.shape[-1]
        
        # Reshape input for grouped matmul
        # Assuming weight contains all group weights concatenated
        weights_per_group = weight.shape[-1] // self.num_groups
        
        # For simplification, we'll compute a basic grouped matmul
        # In a real implementation, this would involve routing tokens to experts
        results = []
        for i in range(self.num_groups):
            # Extract weights for this group
            group_weights = weight[:, i*weights_per_group:(i+1)*weights_per_group]
            
            # Compute matmul for this group
            group_result = torch.matmul(input, group_weights)
            results.append(group_result)
        
        # Stack results
        result = torch.stack(results, dim=1)
        return result

def get_inputs_dyn_list():
    # Grouped matrix multiplication with realistic shapes for large models
    
    # Case 1: Small batch, small dimensions
    input1 = torch.randn(8, 256, 512, dtype=torch.float16)
    weight1 = torch.randn(8, 512, 1024, dtype=torch.float16)
    indices1 = torch.randint(0, 4, (8, 256), dtype=torch.int64)
    
    # Case 2: Small batch, medium dimensions
    input2 = torch.randn(16, 512, 1024, dtype=torch.float16)
    weight2 = torch.randn(16, 1024, 2048, dtype=torch.float16)
    indices2 = torch.randint(0, 4, (16, 512), dtype=torch.int64)
    
    # Case 3: Medium batch, medium dimensions
    input3 = torch.randn(32, 1024, 2048, dtype=torch.float16)
    weight3 = torch.randn(32, 2048, 4096, dtype=torch.float16)
    indices3 = torch.randint(0, 4, (32, 1024), dtype=torch.int64)
    
    # Case 4: Medium batch, large dimensions
    input4 = torch.randn(64, 2048, 4096, dtype=torch.float16)
    weight4 = torch.randn(64, 4096, 8192, dtype=torch.float16)
    indices4 = torch.randint(0, 4, (64, 2048), dtype=torch.int64)
    
    # Case 5: Large batch, small dimensions
    input5 = torch.randn(128, 256, 512, dtype=torch.float16)
    weight5 = torch.randn(128, 512, 1024, dtype=torch.float16)
    indices5 = torch.randint(0, 4, (128, 256), dtype=torch.int64)
    
    # Case 6: Large batch, medium dimensions
    input6 = torch.randn(192, 1024, 2048, dtype=torch.float16)
    weight6 = torch.randn(192, 2048, 4096, dtype=torch.float16)
    indices6 = torch.randint(0, 4, (192, 1024), dtype=torch.int64)
    
    # Case 7: Large batch, large dimensions
    input7 = torch.randn(256, 2048, 4096, dtype=torch.float16)
    weight7 = torch.randn(256, 4096, 8192, dtype=torch.float16)
    indices7 = torch.randint(0, 4, (256, 2048), dtype=torch.int64)
    
    # Case 8: Special case: small batch, very large dimensions
    input8 = torch.randn(4, 4096, 8192, dtype=torch.float16)
    weight8 = torch.randn(4, 8192, 16384, dtype=torch.float16)
    indices8 = torch.randint(0, 4, (4, 4096), dtype=torch.int64)
    
    # Case 9: Special case: large batch, small dimensions
    input9 = torch.randn(256, 128, 256, dtype=torch.float16)
    weight9 = torch.randn(256, 256, 512, dtype=torch.float16)
    indices9 = torch.randint(0, 4, (256, 128), dtype=torch.int64)
    
    # Case 10: Balanced case
    input10 = torch.randn(128, 1024, 2048, dtype=torch.float16)
    weight10 = torch.randn(128, 2048, 4096, dtype=torch.float16)
    indices10 = torch.randint(0, 4, (128, 1024), dtype=torch.int64)
    
    return [
        [input1, weight1, indices1],
        [input2, weight2, indices2],
        [input3, weight3, indices3],
        [input4, weight4, indices4],
        [input5, weight5, indices5],
        [input6, weight6, indices6],
        [input7, weight7, indices7],
        [input8, weight8, indices8],
        [input9, weight9, indices9],
        [input10, weight10, indices10]
    ]

def get_init_inputs():
    # Fixed parameters for Grouped Matrix Multiplication operation
    num_groups = 4       # Number of expert groups
    out_features = 128   # Total output features
    return [num_groups, out_features]