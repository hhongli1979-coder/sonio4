import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs dynamic quantization on input tensor.
    """

    def __init__(self, asymmetric=False):
        super(Model, self).__init__()
        self.asymmetric = asymmetric

    def forward(self, x):
        """
        Perform dynamic quantization on input tensor.

        Args:
            x: Input tensor (float16/float32/bfloat16)

        Returns:
            Tuple of (quantized_tensor, scale, offset)
            - quantized_tensor: int8 tensor
            - scale: float32 tensor for scaling
            - offset: float32 tensor for offset (only for asymmetric)
        """
        # Convert to float32 for processing
        x_float = x.to(torch.float32)

        if self.asymmetric:
            # Asymmetric quantization
            row_max = torch.max(x_float, dim=-1, keepdim=True)[0]
            row_min = torch.min(x_float, dim=-1, keepdim=True)[0]
            out_scale = (row_max - row_min) / 255.0
            out_offset = -(row_max + row_min) / (2.0 * out_scale)

            # Avoid division by zero
            out_scale = torch.where(out_scale == 0, torch.tensor(
                1e-6, device=out_scale.device), out_scale)

            x_scaled = x_float / out_scale
            x_offset = x_scaled + out_offset
            x_clipped = torch.clamp(x_offset, -128, 127)
            out_x = torch.round(x_clipped)

            return (out_x.to(torch.int8),
                    out_scale.squeeze(-1).to(torch.float32),
                    out_offset.squeeze(-1).to(torch.float32))
        else:
            # Symmetric quantization
            input_abs = torch.abs(x_float)
            scale = torch.max(input_abs, dim=-1, keepdim=True)[0]
            out_scale = scale / 127.0

            # Avoid division by zero
            out_scale = torch.where(out_scale == 0, torch.tensor(
                1e-6, device=out_scale.device), out_scale)

            x_scaled = x_float * 127.0 / scale
            out_x = torch.round(x_scaled)

            return (out_x.to(torch.int8),
                    out_scale.squeeze(-1).to(torch.float32))


# Model parameters - using the same shape as in test_dynamic_quant.py
shape = (2, 32, 32)  # Default shape from test case
batch_size = 1


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_dynamic_quant.py
    """
    # Generate random tensors similar to test_dynamic_quant.py (range [-5, 10])
    input0 = torch.rand(shape) * 15 - 5
    return [input0]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For dynamic quantization, we need the asymmetric flag.
    """
    return [False]  # Default to symmetric quantization
