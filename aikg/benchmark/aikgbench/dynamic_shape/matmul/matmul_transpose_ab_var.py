import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, trans_a=True, trans_b=True):
        super(Model, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.trans_a = trans_a
        self.trans_b = trans_b

    def forward(self, input, weight1, weight2):
        # Transpose matrices if needed
        if self.trans_a:
            weight1 = weight1.t()
        if self.trans_b:
            weight2 = weight2.t()
        
        # torch.addmm(input, weight1, weight2, *, beta=1, alpha=1, out=None)
        # Performs the matrix multiplication of the matrices weight1 and weight2,
        # then adds the result to input multiplied by beta.
        return torch.addmm(input, weight1, weight2, beta=self.beta, alpha=self.alpha)

def get_inputs_dyn_list():
    # Matrix multiplication with transpose using realistic shapes for large models
    
    # Case 1: Small batch, small dimensions
    input1 = torch.randn(8, 256, dtype=torch.float16)
    weight1_1 = torch.randn(128, 8, dtype=torch.float16)   # Will be transposed
    weight1_2 = torch.randn(256, 128, dtype=torch.float16)  # Will be transposed
    
    # Case 2: Small batch, medium dimensions
    input2 = torch.randn(16, 512, dtype=torch.float16)
    weight2_1 = torch.randn(256, 16, dtype=torch.float16)  # Will be transposed
    weight2_2 = torch.randn(512, 256, dtype=torch.float16) # Will be transposed
    
    # Case 3: Medium batch, medium dimensions
    input3 = torch.randn(32, 1024, dtype=torch.float16)
    weight3_1 = torch.randn(512, 32, dtype=torch.float16)  # Will be transposed
    weight3_2 = torch.randn(1024, 512, dtype=torch.float16) # Will be transposed
    
    # Case 4: Medium batch, large dimensions
    input4 = torch.randn(64, 2048, dtype=torch.float16)
    weight4_1 = torch.randn(1024, 64, dtype=torch.float16) # Will be transposed
    weight4_2 = torch.randn(2048, 1024, dtype=torch.float16) # Will be transposed
    
    # Case 5: Large batch, small dimensions
    input5 = torch.randn(128, 256, dtype=torch.float16)
    weight5_1 = torch.randn(128, 128, dtype=torch.float16) # Will be transposed
    weight5_2 = torch.randn(256, 128, dtype=torch.float16) # Will be transposed
    
    # Case 6: Large batch, medium dimensions
    input6 = torch.randn(192, 1024, dtype=torch.float16)
    weight6_1 = torch.randn(512, 192, dtype=torch.float16) # Will be transposed
    weight6_2 = torch.randn(1024, 512, dtype=torch.float16) # Will be transposed
    
    # Case 7: Large batch, large dimensions
    input7 = torch.randn(256, 2048, dtype=torch.float16)
    weight7_1 = torch.randn(1024, 256, dtype=torch.float16) # Will be transposed
    weight7_2 = torch.randn(2048, 1024, dtype=torch.float16) # Will be transposed
    
    # Case 8: Special case: small batch, very large dimensions
    input8 = torch.randn(4, 4096, dtype=torch.float16)
    weight8_1 = torch.randn(2048, 4, dtype=torch.float16)  # Will be transposed
    weight8_2 = torch.randn(4096, 2048, dtype=torch.float16) # Will be transposed
    
    # Case 9: Special case: large batch, small dimensions
    input9 = torch.randn(256, 128, dtype=torch.float16)
    weight9_1 = torch.randn(64, 256, dtype=torch.float16)  # Will be transposed
    weight9_2 = torch.randn(128, 64, dtype=torch.float16)  # Will be transposed
    
    # Case 10: Balanced case
    input10 = torch.randn(96, 1024, dtype=torch.float16)
    weight10_1 = torch.randn(512, 96, dtype=torch.float16) # Will be transposed
    weight10_2 = torch.randn(1024, 512, dtype=torch.float16) # Will be transposed
    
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
    # Parameters for addmm with transpose
    alpha = 1.0     # Multiplier for the matrix multiplication
    beta = 1.0      # Multiplier for the input tensor
    trans_a = True  # Transpose first matrix
    trans_b = True  # Transpose second matrix
    return [alpha, beta, trans_a, trans_b]