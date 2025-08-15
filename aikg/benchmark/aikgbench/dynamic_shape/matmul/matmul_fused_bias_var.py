import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, has_bias=True):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.has_bias = has_bias

    def forward(self, input, weight1, weight2, bias=None):
        # Fused matrix multiplication with bias
        # Performs: result = beta * input + alpha * (weight1 @ weight2) + bias
        
        # torch.addmm(input, weight1, weight2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices weight1 and weight2,
        # then adds the result to input multiplied by beta.
        result = torch.addmm(input, weight1, weight2, beta=self.beta, alpha=self.alpha)
        
        # Add bias if needed
        if self.has_bias and bias is not None:
            result = result + bias
            
        return result


def get_inputs_dyn_list():
    # Fused matrix multiplication with realistic shapes for large models
    
    # Case 1: Small batch, small dimensions
    input1 = torch.randn(8, 256, dtype=torch.float16)
    weight1_1 = torch.randn(8, 128, dtype=torch.float16)
    weight1_2 = torch.randn(128, 256, dtype=torch.float16)
    bias1 = torch.randn(256, dtype=torch.float16)
    
    # Case 2: Small batch, medium dimensions
    input2 = torch.randn(16, 512, dtype=torch.float16)
    weight2_1 = torch.randn(16, 256, dtype=torch.float16)
    weight2_2 = torch.randn(256, 512, dtype=torch.float16)
    bias2 = torch.randn(512, dtype=torch.float16)
    
    # Case 3: Medium batch, medium dimensions
    input3 = torch.randn(32, 1024, dtype=torch.float16)
    weight3_1 = torch.randn(32, 512, dtype=torch.float16)
    weight3_2 = torch.randn(512, 1024, dtype=torch.float16)
    bias3 = torch.randn(1024, dtype=torch.float16)
    
    # Case 4: Medium batch, large dimensions
    input4 = torch.randn(64, 2048, dtype=torch.float16)
    weight4_1 = torch.randn(64, 1024, dtype=torch.float16)
    weight4_2 = torch.randn(1024, 2048, dtype=torch.float16)
    bias4 = torch.randn(2048, dtype=torch.float16)
    
    # Case 5: Large batch, small dimensions
    input5 = torch.randn(128, 256, dtype=torch.float16)
    weight5_1 = torch.randn(128, 128, dtype=torch.float16)
    weight5_2 = torch.randn(128, 256, dtype=torch.float16)
    bias5 = torch.randn(256, dtype=torch.float16)
    
    # Case 6: Large batch, medium dimensions
    input6 = torch.randn(192, 1024, dtype=torch.float16)
    weight6_1 = torch.randn(192, 512, dtype=torch.float16)
    weight6_2 = torch.randn(512, 1024, dtype=torch.float16)
    bias6 = torch.randn(1024, dtype=torch.float16)
    
    # Case 7: Large batch, large dimensions
    input7 = torch.randn(256, 2048, dtype=torch.float16)
    weight7_1 = torch.randn(256, 1024, dtype=torch.float16)
    weight7_2 = torch.randn(1024, 2048, dtype=torch.float16)
    bias7 = torch.randn(2048, dtype=torch.float16)
    
    # Case 8: Special case: small batch, very large dimensions
    input8 = torch.randn(4, 4096, dtype=torch.float16)
    weight8_1 = torch.randn(4, 2048, dtype=torch.float16)
    weight8_2 = torch.randn(2048, 4096, dtype=torch.float16)
    bias8 = torch.randn(4096, dtype=torch.float16)
    
    # Case 9: Special case: large batch, small dimensions
    input9 = torch.randn(256, 128, dtype=torch.float16)
    weight9_1 = torch.randn(256, 64, dtype=torch.float16)
    weight9_2 = torch.randn(64, 128, dtype=torch.float16)
    bias9 = torch.randn(128, dtype=torch.float16)
    
    # Case 10: Balanced case
    input10 = torch.randn(96, 1024, dtype=torch.float16)
    weight10_1 = torch.randn(96, 512, dtype=torch.float16)
    weight10_2 = torch.randn(512, 1024, dtype=torch.float16)
    bias10 = torch.randn(1024, dtype=torch.float16)
    
    return [
        [input1, weight1_1, weight1_2, bias1],
        [input2, weight2_1, weight2_2, bias2],
        [input3, weight3_1, weight3_2, bias3],
        [input4, weight4_1, weight4_2, bias4],
        [input5, weight5_1, weight5_2, bias5],
        [input6, weight6_1, weight6_2, bias6],
        [input7, weight7_1, weight7_2, bias7],
        [input8, weight8_1, weight8_2, bias8],
        [input9, weight9_1, weight9_2, bias9],
        [input10, weight10_1, weight10_2, bias10]
    ]


def get_init_inputs():
    # Fixed parameters for fused GEMM with bias
    alpha = 1.0      # Multiplier for the matrix multiplication
    beta = 1.0       # Multiplier for the input tensor
    has_bias = True  # Whether to include bias
    return [alpha, beta, has_bias]