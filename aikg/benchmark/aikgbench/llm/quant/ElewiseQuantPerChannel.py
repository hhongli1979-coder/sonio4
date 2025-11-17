import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs per-channel quantization on input tensor.
    """

    def __init__(self, min_neg_127=False):
        super(Model, self).__init__()
        self.min_neg_127 = min_neg_127

    def forward(self, x, scale, offset=None):
        """
        Perform per-channel quantization on input tensor.

        Args:
            x: Input tensor (float16/float32/bfloat16)
            scale: Scale tensor for quantization
            offset: Offset tensor for quantization (optional)

        Returns:
            Quantized int8 tensor
        """
        # Convert to float32 for processing
        x_float = x.to(torch.float32)
        scale_float = scale.to(torch.float32)

        # Set lower bound based on configuration
        int8_lower_bound = -127 if self.min_neg_127 else -128

        # Avoid division by zero
        scale_safe = torch.where(scale_float == 0, torch.tensor(
            1e-6, device=scale_float.device), scale_float)

        # Quantize
        x_scaled = x_float / scale_safe
        x_rounded = torch.round(x_scaled)

        if offset is not None:
            offset_float = offset.to(torch.float32)
            x_rounded = x_rounded + offset_float

        # Clip to int8 range
        out = torch.clamp(x_rounded, int8_lower_bound, 127)

        return out.to(torch.int8)


# Model parameters - using the same shape as in test_quant_per_channel.py
shape = (10, 8192)  # Default shape from test case
scale_shape = (8192,)  # Scale shape
batch_size = 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_quant_per_channel.py
    """
    # Generate random tensors similar to test_quant_per_channel.py (range [-5, 5])
    input0 = torch.rand(shape) * 10 - 5
    input1 = torch.rand(scale_shape) * 10 - 5
    input2 = torch.randint(-5, 5, scale_shape, dtype=torch.int8)
    return [input0, input1, input2]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For per-channel quantization, we need the min_neg_127 flag.
    """
    return [False]  # Default to -128 as lower bound
