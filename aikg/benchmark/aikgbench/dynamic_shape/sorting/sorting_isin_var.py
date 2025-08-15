import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, elements, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # Using var_scale as test_elements
        test_elements = var_scale
        
        # torch.isin(elements, test_elements, *, assume_unique=False, invert=False)
        # Tests if each element of elements is in test_elements.
        # Returns a boolean tensor of the same shape as elements that is True for elements
        # in test_elements and False otherwise.
        # Isin operations are commonly used in neural networks for:
        # - Implementing masking operations
        # - Filtering elements based on a set of values
        # - Validating tensor contents
        return torch.isin(elements, test_elements)


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (256, 1024) represents a batch of 256 samples with 1024 features each
    shape1 = (256, 1024)
    elements1 = torch.randint(0, 1000, shape1, dtype=torch.int32)
    test_elements1 = torch.randint(0, 1000, shape1, dtype=torch.int32)
    
    # Case 2: Standard large model shapes
    # Shape (1024, 4096) represents a batch of 1024 samples with 4096 features each
    shape2 = (1024, 4096)
    elements2 = torch.randint(0, 1000, shape2, dtype=torch.int32)
    test_elements2 = torch.randint(0, 1000, shape2, dtype=torch.int32)
    
    # Case 3: Large shapes
    # Shape (2048, 8192) represents a batch of 2048 samples with 8192 features each
    shape3 = (2048, 8192)
    elements3 = torch.randint(0, 1000, shape3, dtype=torch.int32)
    test_elements3 = torch.randint(0, 1000, shape3, dtype=torch.int32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (125, 3072) represents a batch of 125 samples with 3072 features each
    shape4 = (125, 3072)
    elements4 = torch.randint(0, 1000, shape4, dtype=torch.int32)
    test_elements4 = torch.randint(0, 1000, shape4, dtype=torch.int32)
    
    return [
        [elements1, test_elements1],  # Case 1 inputs
        [elements2, test_elements2],  # Case 2 inputs
        [elements3, test_elements3],  # Case 3 inputs
        [elements4, test_elements4]   # Case 4 inputs
    ]


def get_init_inputs():
    # No parameters needed for isin
    # Extract params
    return []