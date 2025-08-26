import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Model that performs Embedding Dense Gradient V2 operation.
    This operation computes gradients for embedding layers in a dense format, which is
    commonly used in training neural networks with embedding layers. The dense gradient
    format is more memory-efficient than sparse gradients for certain optimization algorithms.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, grad_output, indices, num_embeddings, padding_idx=-1):
        """
        Perform Embedding Dense Gradient operation.

        Args:
            grad_output: Gradient output tensor of shape (batch_size, seq_len, embedding_dim) with float32 dtype
            indices: Indices tensor of shape (batch_size, seq_len) with int64 dtype
            num_embeddings: Number of embeddings (int)
            padding_idx: Padding index (int, default -1)

        Returns:
            Dense gradient tensor of shape (num_embeddings, embedding_dim)
        """
        # Initialize dense gradient tensor
        embedding_dim = grad_output.shape[-1]
        dense_grad = torch.zeros(num_embeddings, embedding_dim, dtype=torch.float32, device=grad_output.device)
        
        # Flatten indices and grad_output for easier processing
        flat_indices = indices.view(-1)
        flat_grad = grad_output.view(-1, embedding_dim)
        
        # Accumulate gradients for each unique index
        for i in range(len(flat_indices)):
            idx = flat_indices[i].item()
            if idx != padding_idx:
                dense_grad[idx] += flat_grad[i]
        
        return dense_grad


def get_inputs_dyn_list():
    """
    Generate multiple sets of random input tensors for testing with different shapes.
    """
    # Case 1: Small/Medium shapes
    batch_size1, seq_len1, embedding_dim1 = 16, 512, 512
    num_embeddings1 = 20000
    
    grad_output1 = torch.randn(batch_size1, seq_len1, embedding_dim1, dtype=torch.float32)
    indices1 = torch.randint(0, num_embeddings1, (batch_size1, seq_len1), dtype=torch.int64)
    
    # Case 2: Standard large model shapes
    batch_size2, seq_len2, embedding_dim2 = 32, 1024, 1024
    num_embeddings2 = 50000
    
    grad_output2 = torch.randn(batch_size2, seq_len2, embedding_dim2, dtype=torch.float32)
    indices2 = torch.randint(0, num_embeddings2, (batch_size2, seq_len2), dtype=torch.int64)
    
    # Case 3: Large shapes
    batch_size3, seq_len3, embedding_dim3 = 64, 2048, 2048
    num_embeddings3 = 100000
    
    grad_output3 = torch.randn(batch_size3, seq_len3, embedding_dim3, dtype=torch.float32)
    indices3 = torch.randint(0, num_embeddings3, (batch_size3, seq_len3), dtype=torch.int64)
    
    # Case 4: Non-16-aligned shapes
    batch_size4, seq_len4, embedding_dim4 = 25, 768, 768
    num_embeddings4 = 30000
    
    grad_output4 = torch.randn(batch_size4, seq_len4, embedding_dim4, dtype=torch.float32)
    indices4 = torch.randint(0, num_embeddings4, (batch_size4, seq_len4), dtype=torch.int64)
    
    return [
        [grad_output1, indices1, num_embeddings1, -1],  # Case 1 inputs
        [grad_output2, indices2, num_embeddings2, -1],  # Case 2 inputs
        [grad_output3, indices3, num_embeddings3, -1],  # Case 3 inputs
        [grad_output4, indices4, num_embeddings4, -1]   # Case 4 inputs
    ]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return []