import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs per-channel dequantization on input tensor.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, scale, offset=None):
        """
        Perform per-channel dequantization on input tensor.

        Args:
            x: Input int8 tensor
            scale: Scale tensor for dequantization
            offset: Offset tensor for dequantization (optional)

        Returns:
            Dequantized float16 tensor
        """
        # Convert to float32 for processing
        x_float = x.to(torch.float32)
        scale_float = scale.to(torch.float32)

        if offset is not None:
            offset_float = offset.to(torch.float32)
            # Dequantize with offset
            x_dequant = (x_float - offset_float) * scale_float
        else:
            # Dequantize without offset
            x_dequant = x_float * scale_float

        # Clip to float16 range and convert to float16
        out = torch.clamp(x_dequant, -65504, 65504)
        out = out.to(torch.float16)

        return out


# Model parameters - using the same shape as in test_dequant_per_channel.py
shape = (10, 8192)  # Default shape from test case
scale_shape = (8192,)  # Scale shape
batch_size = 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_dequant_per_channel.py
    """
    # Generate random tensors similar to test_dequant_per_channel.py (range [-5, 5])
    input0 = torch.randint(-5, 5, shape, dtype=torch.int8)
    input1 = torch.rand(scale_shape) * 10 - 5
    input2 = torch.randint(-5, 5, scale_shape, dtype=torch.int8)
    return [input0, input1, input2]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For per-channel dequantization, no specific initialization parameters are needed.
    """
    return []
