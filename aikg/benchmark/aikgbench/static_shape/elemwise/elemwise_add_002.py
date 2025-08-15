import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, alpha=0.5):
        super(Model, self).__init__()
        self.alpha = alpha

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # torch.add(input, other, *, alpha=1, out=None)
        # Adds other to input tensor element-wise.
        # If alpha is specified, other is multiplied by alpha before addition.
        # This is an element-wise addition with alpha=0.5.
        # Element-wise addition is commonly used in neural networks for:
        # - Implementing residual connections
        # - Adding bias terms
        # - Combining feature maps
        return torch.add(var, var_scale, alpha=self.alpha)


def get_inputs():
    # Using a shape that is representative of large model computations
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    inp1 = torch.randn(1024, 4096, dtype=torch.float32)
    inp2 = torch.randn(1024, 4096, dtype=torch.float32)
    return [inp1, inp2]


def get_init_inputs():
    # Parameters for add
    params = {
        'alpha': 0.5  # Multiplier for the second operand
    }
    return []