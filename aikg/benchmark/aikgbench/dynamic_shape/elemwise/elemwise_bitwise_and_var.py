import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_tensor, other):
        # torch.bitwise_and(input, other, *, out=None)
        # Computes the element-wise bitwise AND of the given input tensors.
        # Zeros are treated as False and nonzeros are treated as True.
        # This operation is commonly used in neural networks for:
        # - Implementing bit manipulation operations
        # - Creating bit masks
        # - Low-level data processing
        return torch.bitwise_and(input_tensor, other)


def get_inputs_dyn_list():
    # Element-wise bitwise AND variation cases with both aligned and non-aligned shapes
    
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 4096) represents a batch of 256 samples with 4096 features each
    inp1_1 = torch.randint(0, 256, (256, 4096), dtype=torch.int32)
    inp2_1 = torch.randint(0, 256, (256, 4096), dtype=torch.int32)
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 5120) represents a batch of 125 samples with 5120 features each
    inp1_2 = torch.randint(0, 256, (125, 5120), dtype=torch.int32)
    inp2_2 = torch.randint(0, 256, (125, 5120), dtype=torch.int32)
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 6144) represents a batch of 512 samples with 6144 features each
    inp1_3 = torch.randint(0, 256, (512, 6144), dtype=torch.int32)
    inp2_3 = torch.randint(0, 256, (512, 6144), dtype=torch.int32)
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    inp1_4 = torch.randint(0, 256, (1024, 8192), dtype=torch.int32)
    inp2_4 = torch.randint(0, 256, (1024, 8192), dtype=torch.int32)
    
    return [
        [inp1_1, inp2_1],
        [inp1_2, inp2_2],
        [inp1_3, inp2_3],
        [inp1_4, inp2_4]
    ]


def get_init_inputs():
    # No parameters needed for bitwise_and
    return []