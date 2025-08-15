import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, top_k=2):
        super(Model, self).__init__()
        self.top_k = top_k
        # Expert weights for routing
        self.expert_weights = nn.Parameter(torch.randn(4, 1024, dtype=torch.float32))

    def forward(self, var, var_scale=None, indices=None, updates=None, smooth_scales=None):
        # MoE Gating Top-K Softmax
        # This operation is commonly used in neural networks for:
        # - Implementing Mixture of Experts (MoE) routing in large models
        # - Selecting top-K experts for each token based on learned gates
        # - Enabling model scaling with conditional computation
        
        gating_output = var  # Gating logits with shape (batch_size, num_experts)
        
        # Apply softmax to get gating probabilities
        gating_probs = torch.nn.functional.softmax(gating_output, dim=-1)
        
        # Select top-K experts for each token
        top_k_probs, top_k_indices = torch.topk(gating_probs, self.top_k, dim=-1)
        
        # Normalize the top-K probabilities
        top_k_probs = top_k_probs / torch.sum(top_k_probs, dim=-1, keepdim=True)
        
        return top_k_probs, top_k_indices


def get_inputs_dyn_list():
    # Case 1: Small/Medium shapes
    # Shape (32, 8) represents:
    # - 32 batch size (number of tokens)
    # - 8 number of experts
    gating_logits1 = torch.randn(32, 8, dtype=torch.float32)
    
    # Case 2: Standard large model shapes
    # Shape (64, 4) represents:
    # - 64 batch size (number of tokens)
    # - 4 number of experts
    gating_logits2 = torch.randn(64, 4, dtype=torch.float32)
    
    # Case 3: Large shapes
    # Shape (128, 16) represents:
    # - 128 batch size (number of tokens)
    # - 16 number of experts
    gating_logits3 = torch.randn(128, 16, dtype=torch.float32)
    
    # Case 4: Non-16-aligned shapes
    # Shape (25, 6) represents:
    # - 25 batch size (number of tokens)
    # - 6 number of experts
    gating_logits4 = torch.randn(25, 6, dtype=torch.float32)
    
    return [
        [gating_logits1],  # Case 1 inputs
        [gating_logits2],  # Case 2 inputs
        [gating_logits3],  # Case 3 inputs
        [gating_logits4]   # Case 4 inputs
    ]


def get_init_inputs():
    # Parameters for MoE Gating Top-K Softmax
    params = {
        'top_k': 2  # Number of top experts to select
    }
    return []