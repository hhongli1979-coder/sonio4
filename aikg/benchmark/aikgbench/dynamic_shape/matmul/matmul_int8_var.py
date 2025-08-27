import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, input, weight1, weight2):
        # INT8 quantized matrix multiplication
        # Convert int8 tensors to float32 for computation
        weight1_float = weight1.to(torch.float32)
        weight2_float = weight2.to(torch.float32)
        
        # torch.addmm(input, weight1, weight2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices weight1 and weight2,
        # then adds the result to input multiplied by beta.
        return torch.addmm(input, weight1_float, weight2_float, beta=self.beta, alpha=self.alpha)


def get_inputs_dyn_list():
    # INT8 quantized matrix multiplication with realistic shapes for large models
    
    # Case 1: Small batch, small dimensions
    input1 = torch.randn(4, 256, dtype=torch.float16)
    weight1_1 = torch.randint(-128, 127, (4, 128), dtype=torch.int8)
    weight1_2 = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
    
    # Case 2: Small batch, medium dimensions
    input2 = torch.randn(8, 512, dtype=torch.float16)
    weight2_1 = torch.randint(-128, 127, (8, 256), dtype=torch.int8)
    weight2_2 = torch.randint(-128, 127, (256, 512), dtype=torch.int8)
    
    # Case 3: Medium batch, medium dimensions
    input3 = torch.randn(16, 1024, dtype=torch.float16)
    weight3_1 = torch.randint(-128, 127, (16, 512), dtype=torch.int8)
    weight3_2 = torch.randint(-128, 127, (512, 1024), dtype=torch.int8)
    
    # Case 4: Medium batch, large dimensions
    input4 = torch.randn(32, 2048, dtype=torch.float16)
    weight4_1 = torch.randint(-128, 127, (32, 1024), dtype=torch.int8)
    weight4_2 = torch.randint(-128, 127, (1024, 2048), dtype=torch.int8)
    
    # Case 5: Large batch, small dimensions
    input5 = torch.randn(64, 256, dtype=torch.float16)
    weight5_1 = torch.randint(-128, 127, (64, 128), dtype=torch.int8)
    weight5_2 = torch.randint(-128, 127, (128, 256), dtype=torch.int8)
    
    # Case 6: Large batch, medium dimensions
    input6 = torch.randn(128, 1024, dtype=torch.float16)
    weight6_1 = torch.randint(-128, 127, (128, 512), dtype=torch.int8)
    weight6_2 = torch.randint(-128, 127, (512, 1024), dtype=torch.int8)
    
    # Case 7: Large batch, large dimensions
    input7 = torch.randn(192, 2048, dtype=torch.float16)
    weight7_1 = torch.randint(-128, 127, (192, 1024), dtype=torch.int8)
    weight7_2 = torch.randint(-128, 127, (1024, 2048), dtype=torch.int8)
    
    # Case 8: Special case: small batch, very large dimensions
    input8 = torch.randn(2, 4096, dtype=torch.float16)
    weight8_1 = torch.randint(-128, 127, (2, 2048), dtype=torch.int8)
    weight8_2 = torch.randint(-128, 127, (2048, 4096), dtype=torch.int8)
    
    # Case 9: Special case: large batch, small dimensions
    input9 = torch.randn(256, 128, dtype=torch.float16)
    weight9_1 = torch.randint(-128, 127, (256, 64), dtype=torch.int8)
    weight9_2 = torch.randint(-128, 127, (64, 128), dtype=torch.int8)
    
    # Case 10: Balanced case
    input10 = torch.randn(96, 1024, dtype=torch.float16)
    weight10_1 = torch.randint(-128, 127, (96, 512), dtype=torch.int8)
    weight10_2 = torch.randint(-128, 127, (512, 1024), dtype=torch.int8)
    
    return [
        [input1, weight1_1, weight1_2],
        [input2, weight2_1, weight2_2],
        [input3, weight3_1, weight3_2],
        [input4, weight4_1, weight4_2],
        [input5, weight5_1, weight5_2],
        [input6, weight6_1, weight6_2],
        [input7, weight7_1, weight7_2],
        [input8, weight8_1, weight8_2],
        [input9, weight9_1, weight9_2],
        [input10, weight10_1, weight10_2]
    ]


def get_init_inputs():
    # Fixed parameters for quantized addmm
    alpha = 1.0  # Multiplier for the matrix multiplication
    beta = 1.0   # Multiplier for the input tensor
    return [alpha, beta]