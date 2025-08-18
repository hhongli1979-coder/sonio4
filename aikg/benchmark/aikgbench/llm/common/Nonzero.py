import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs nonzero operation with padding.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        """
        Find nonzero indices and pad the result to match the input size.

        Args:
            x: Input tensor

        Returns:
            result: Padded nonzero indices tensor
            num_non_negative: Number of nonzero elements
        """
        num_non_negative = torch.count_nonzero(x)
        padding_num = x.numel() - num_non_negative
        # nonzero as tuple of indices, stack to shape [ndim, num_non_negative]
        result = torch.stack(list(torch.nonzero(x, as_tuple=True)))
        # pad with zeros to shape [ndim, numel]
        if padding_num > 0:
            padding = torch.zeros(
                (x.shape[0], padding_num), dtype=result.dtype, device=result.device)
            result = torch.cat((result, padding), dim=-1).long()
        else:
            result = result.long()
        return result, torch.tensor(num_non_negative).long()


def get_inputs():
    """
    Generate random input tensor for testing.
    """
    input0 = torch.randint(0, 2, (2, 490), dtype=torch.int64)
    return [input0]


def get_init_inputs():
    return []
