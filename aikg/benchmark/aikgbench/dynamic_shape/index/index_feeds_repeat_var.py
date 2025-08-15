import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Model that performs Feeds Repeat operation.
    This operation repeats input tensors along specified dimensions, which is commonly used
    in attention mechanisms, data augmentation, and other scenarios where tensor expansion is needed.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x, repeats):
        """
        Perform Feeds Repeat operation.

        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            repeats: Repeat counts for each dimension of shape (3,) with int64 dtype

        Returns:
            Repeated tensor with expanded dimensions
        """
        # Use torch.repeat to repeat the tensor along specified dimensions
        output = x.repeat(*repeats)

        return output


def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small/Medium shapes
    batch_size1, seq_len1, hidden_size1 = 16, 512, 512
    
    x1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    repeats1 = torch.tensor([1, 2, 1], dtype=torch.int64)  # Repeat sequence length by 2
    
    # Case 2: Standard large model shapes
    batch_size2, seq_len2, hidden_size2 = 32, 1024, 1024
    
    x2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    repeats2 = torch.tensor([1, 2, 1], dtype=torch.int64)  # Repeat sequence length by 2
    
    # Case 3: Large shapes
    batch_size3, seq_len3, hidden_size3 = 64, 2048, 2048
    
    x3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    repeats3 = torch.tensor([1, 2, 1], dtype=torch.int64)  # Repeat sequence length by 2
    
    # Case 4: Non-16-aligned shapes
    batch_size4, seq_len4, hidden_size4 = 25, 768, 768
    
    x4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    repeats4 = torch.tensor([1, 2, 1], dtype=torch.int64)  # Repeat sequence length by 2
    
    return [
        [x1, repeats1],  # Case 1 inputs
        [x2, repeats2],  # Case 2 inputs
        [x3, repeats3],  # Case 3 inputs
        [x4, repeats4]   # Case 4 inputs
    ]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return []