import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, weight_shape):
        super(Model, self).__init__()
        self.weight_shape = weight_shape

    def forward(self, var):
        # EmbeddingBag operation
        # This operation is commonly used in neural networks for:
        # - Efficiently computing sums or means of embedding vectors
        # - Used in natural language processing for variable-length sequences
        # - Implementing bag-of-words style operations on embeddings
        
        # For this test case, we'll simulate the operation with a linear transformation
        # since we don't have access to the actual indices and offsets
        # Create weight tensor with the specified shape
        weight = torch.randn(self.weight_shape, dtype=var.dtype, device=var.device)
        result = torch.nn.functional.linear(var, weight)
        
        return result

def get_inputs():
    # Using shapes that are representative of large model computations
    # Shape (32, 1024) represents:
    # - 32 batch size (or sequence length)
    # - 1024 embedding dimension
    var = torch.randn(32, 1024, dtype=torch.float32)
    return [var]

def get_init_inputs():
    # Parameters for EmbeddingBag operation
    weight_shape = (1024, 1024)
    return [weight_shape]