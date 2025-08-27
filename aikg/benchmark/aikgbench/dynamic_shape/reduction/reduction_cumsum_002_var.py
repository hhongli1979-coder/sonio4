import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Cumulative Sum operation that computes the cumulative sum of elements along a dimension.
    This operation is commonly used in neural networks for:
    - Computing cumulative distributions
    - Used in some attention mechanisms and sequence processing
    - Computing prefix sums in algorithms
    
    Formula: output[i] = sum(input[0:i+1])
    """
    def __init__(self, dim=-1):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, var):
        # Cumulative sum operation using var as input
        # var_scale, indices, updates, and smooth_scales are not used in this operation

        result = torch.cumsum(var, dim=self.dim)
        return result


def get_inputs_dyn_list():
    # Cumulative sum along dimension 1 variation cases with both aligned and non-aligned shapes

    # Case 1: Small tensor size 15x15x15 (non-aligned)
    var1 = torch.randn(15, 15, 15, dtype=torch.float16)

    # Case 2: Small tensor size 31x31x31 (non-aligned)
    var2 = torch.randn(31, 31, 31, dtype=torch.float16)

    # Case 3: Small tensor size 32x32x32 (aligned)
    var3 = torch.randn(32, 32, 32, dtype=torch.float16)

    # Case 4: Medium tensor size 63x63x63 (non-aligned)
    var4 = torch.randn(63, 63, 63, dtype=torch.float16)

    # Case 5: Medium tensor size 64x64x64 (aligned)
    var5 = torch.randn(64, 64, 64, dtype=torch.float16)

    # Case 6: Large tensor size 127x127x127 (non-aligned)
    var6 = torch.randn(127, 127, 127, dtype=torch.float16)

    # Case 7: Large tensor size 128x128x128 (aligned)
    var7 = torch.randn(128, 128, 128, dtype=torch.float16)

    # Case 8: Very large tensor size 255x255x255 (non-aligned)
    var8 = torch.randn(255, 255, 255, dtype=torch.float16)

    # Case 9: Very large tensor size 256x256x256 (aligned)
    var9 = torch.randn(256, 256, 256, dtype=torch.float16)

    # Case 10: Extreme tensor size 511x511x511 (non-aligned)
    var10 = torch.randn(511, 511, 511, dtype=torch.float16)

    return [
        [var1],
        [var2],
        [var3],
        [var4],
        [var5],
        [var6],
        [var7],
        [var8],
        [var9],
        [var10],
    ]

def get_init_inputs():
    # Fixed parameters for cumulative sum along dimension 1
    dim = 1  # Dimension along which to compute cumulative sum
    return [dim]
