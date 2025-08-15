import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim=-1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var, var_scale, indices):
        # torch.scatter(input, dim, index, src, *, reduce=None, out=None)
        # Writes all values from the tensor src into input at the indices specified in the index tensor.
        # This operation is commonly used in neural networks for:
        # - Updating specific positions in tensors
        # - Implementing sparse operations
        # - Applying positional encodings
        return torch.scatter(var, self.dim, var_scale, indices)

def get_inputs_dyn_list():
    # Scatter variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (64, 512) (non-aligned)
    inp1 = torch.randn(64, 512, dtype=torch.float32)
    index1 = torch.randint(0, 512, (64, 50), dtype=torch.long)
    src1 = torch.randn(64, 50, dtype=torch.float32)
    
    # Case 2: Small tensor size (64, 512) (aligned)
    inp2 = torch.randn(64, 512, dtype=torch.float32)
    index2 = torch.randint(0, 512, (64, 50), dtype=torch.long)
    src2 = torch.randn(64, 50, dtype=torch.float32)
    
    # Case 3: Medium tensor size (128, 1024) (non-aligned)
    inp3 = torch.randn(128, 1024, dtype=torch.float32)
    index3 = torch.randint(0, 1024, (128, 100), dtype=torch.long)
    src3 = torch.randn(128, 100, dtype=torch.float32)
    
    # Case 4: Medium tensor size (128, 1024) (aligned)
    inp4 = torch.randn(128, 1024, dtype=torch.float32)
    index4 = torch.randint(0, 1024, (128, 100), dtype=torch.long)
    src4 = torch.randn(128, 100, dtype=torch.float32)
    
    # Case 5: Large tensor size (256, 2048) (non-aligned)
    inp5 = torch.randn(256, 2048, dtype=torch.float32)
    index5 = torch.randint(0, 2048, (256, 200), dtype=torch.long)
    src5 = torch.randn(256, 200, dtype=torch.float32)
    
    # Case 6: Large tensor size (256, 2048) (aligned)
    inp6 = torch.randn(256, 2048, dtype=torch.float32)
    index6 = torch.randint(0, 2048, (256, 200), dtype=torch.long)
    src6 = torch.randn(256, 200, dtype=torch.float32)
    
    # Case 7: Very large tensor size (512, 4096) (non-aligned)
    inp7 = torch.randn(512, 4096, dtype=torch.float32)
    index7 = torch.randint(0, 4096, (512, 400), dtype=torch.long)
    src7 = torch.randn(512, 400, dtype=torch.float32)
    
    # Case 8: Very large tensor size (512, 4096) (aligned)
    inp8 = torch.randn(512, 4096, dtype=torch.float32)
    index8 = torch.randint(0, 4096, (512, 400), dtype=torch.long)
    src8 = torch.randn(512, 400, dtype=torch.float32)
    
    return [
        [inp1, index1, src1],
        [inp2, index2, src2],
        [inp3, index3, src3],
        [inp4, index4, src4],
        [inp5, index5, src5],
        [inp6, index6, src6],
        [inp7, index7, src7],
        [inp8, index8, src8]
    ]

def get_init_inputs():
    # Parameters needed for scatter
    dim = -1  # Scatter dimension
    return [dim]