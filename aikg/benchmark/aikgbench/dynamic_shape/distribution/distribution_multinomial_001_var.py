import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Multinomial sampling operation that samples from a multinomial distribution.
    This operation is commonly used in neural networks for:
    - Sampling from probability distributions in generative models
    - Used in language model inference for next-token prediction
    - Core component in reinforcement learning algorithms
    
    Formula: Samples indices according to the probability distribution in the input tensor
    """
    def __init__(self, num_samples=1):
        super(Model, self).__init__()
        self.num_samples = num_samples

    def forward(self, var, var_scale, indices, updates, smooth_scales):
        # Multinomial sampling operation using var as the probability distribution
        # var_scale, indices, updates, and smooth_scales are not used in this operation
        
        # Normalize input to create a probability distribution
        probabilities = torch.softmax(var, dim=-1)
        
        # Sample from the multinomial distribution
        result = torch.multinomial(probabilities, self.num_samples, replacement=True)
        return result


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # var (logits) shape: [batch_size, vocab_size] = [16, 10000]
    var1 = torch.randn(16, 10000, dtype=torch.float32)
    var_scale1 = torch.randn(16, 10000, dtype=torch.float32)
    indices1 = torch.randint(0, 10, (16, 10), dtype=torch.int64)
    updates1 = torch.randn(16, 10, dtype=torch.float32)
    smooth_scales1 = torch.randn(16, 10, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # var (logits) shape: [batch_size, vocab_size] = [32, 32000]
    var2 = torch.randn(32, 32000, dtype=torch.float32)
    var_scale2 = torch.randn(32, 32000, dtype=torch.float32)
    indices2 = torch.randint(0, 10, (32, 10), dtype=torch.int64)
    updates2 = torch.randn(32, 10, dtype=torch.float32)
    smooth_scales2 = torch.randn(32, 10, dtype=torch.float32)
    
    # Case 3: Large shapes
    # var (logits) shape: [batch_size, vocab_size] = [64, 64000]
    var3 = torch.randn(64, 64000, dtype=torch.float32)
    var_scale3 = torch.randn(64, 64000, dtype=torch.float32)
    indices3 = torch.randint(0, 10, (64, 10), dtype=torch.int64)
    updates3 = torch.randn(64, 10, dtype=torch.float32)
    smooth_scales3 = torch.randn(64, 10, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # var (logits) shape: [batch_size, vocab_size] = [25, 25000]
    var4 = torch.randn(25, 25000, dtype=torch.float32)
    var_scale4 = torch.randn(25, 25000, dtype=torch.float32)
    indices4 = torch.randint(0, 10, (25, 10), dtype=torch.int64)
    updates4 = torch.randn(25, 10, dtype=torch.float32)
    smooth_scales4 = torch.randn(25, 10, dtype=torch.float32)
    
    return [
        [var1, var_scale1, indices1, updates1, smooth_scales1],  # Case 1 inputs
        [var2, var_scale2, indices2, updates2, smooth_scales2],  # Case 2 inputs
        [var3, var_scale3, indices3, updates3, smooth_scales3],  # Case 3 inputs
        [var4, var_scale4, indices4, updates4, smooth_scales4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for Multinomial sampling operation
    params = {
        'num_samples': 1  # Number of samples to draw
    }
    return []