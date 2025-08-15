import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Model that performs Masked Select V3 operation.
    Masked Select operation selects elements from a tensor based on a boolean mask.
    This operation is commonly used in attention mechanisms, sparse operations, and
    other scenarios where conditional element selection is needed.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor, mask):
        """
        Perform Masked Select operation.

        Args:
            input_tensor: Input tensor of shape (batch_size, seq_len, hidden_size) with float32 dtype
            mask: Boolean mask tensor of shape (batch_size, seq_len, hidden_size) with bool dtype

        Returns:
            Selected elements as a 1D tensor
        """
        # Use torch.masked_select to select elements based on the mask
        output = torch.masked_select(input_tensor, mask)

        return output


def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small/Medium shapes
    batch_size1, seq_len1, hidden_size1 = 16, 512, 512
    
    input_tensor1 = torch.randn(batch_size1, seq_len1, hidden_size1, dtype=torch.float32)
    mask1 = torch.rand(batch_size1, seq_len1, hidden_size1) > 0.5
    
    # Case 2: Standard large model shapes
    batch_size2, seq_len2, hidden_size2 = 32, 1024, 1024
    
    input_tensor2 = torch.randn(batch_size2, seq_len2, hidden_size2, dtype=torch.float32)
    mask2 = torch.rand(batch_size2, seq_len2, hidden_size2) > 0.5
    
    # Case 3: Large shapes
    batch_size3, seq_len3, hidden_size3 = 64, 2048, 2048
    
    input_tensor3 = torch.randn(batch_size3, seq_len3, hidden_size3, dtype=torch.float32)
    mask3 = torch.rand(batch_size3, seq_len3, hidden_size3) > 0.5
    
    # Case 4: Non-16-aligned shapes
    batch_size4, seq_len4, hidden_size4 = 25, 768, 768
    
    input_tensor4 = torch.randn(batch_size4, seq_len4, hidden_size4, dtype=torch.float32)
    mask4 = torch.rand(batch_size4, seq_len4, hidden_size4) > 0.5
    
    return [
        [input_tensor1, mask1],  # Case 1 inputs
        [input_tensor2, mask2],  # Case 2 inputs
        [input_tensor3, mask3],  # Case 3 inputs
        [input_tensor4, mask4]   # Case 4 inputs
    ]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return []