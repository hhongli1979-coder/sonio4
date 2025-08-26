import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, top_k=2):
        super(Model, self).__init__()
        self.top_k = top_k
        # Expert weights for routing
        self.expert_weights = nn.Parameter(torch.randn(4, 1024, dtype=torch.float32))

    def forward(self, gating_logits):
        # MoE Gating Top-K Softmax
        # This operation is commonly used in neural networks for:
        # - Implementing Mixture of Experts (MoE) routing in large models
        # - Selecting top-K experts for each token based on learned gates
        # - Enabling model scaling with conditional computation
        
        # Apply softmax to get gating probabilities
        gating_probs = torch.nn.functional.softmax(gating_logits, dim=-1)
        
        # Select top-K experts for each token
        top_k_probs, top_k_indices = torch.topk(gating_probs, self.top_k, dim=-1)
        
        # Normalize the top-K probabilities
        top_k_probs = top_k_probs / torch.sum(top_k_probs, dim=-1, keepdim=True)
        
        return top_k_probs, top_k_indices


def get_inputs_dyn_list():
    # Case 1: 16-aligned batch, small number of experts
    # Shape (256, 8) represents:
    # - 256 batch size (number of tokens)
    # - 8 number of experts
    gating_logits1 = torch.randn(256, 8, dtype=torch.float32)
    
    # Case 2: Non-16-aligned batch, small number of experts
    # Shape (125, 8) represents:
    # - 125 batch size (number of tokens)
    # - 8 number of experts
    gating_logits2 = torch.randn(125, 8, dtype=torch.float32)
    
    # Case 3: 16-aligned batch, larger number of experts
    # Shape (512, 16) represents:
    # - 512 batch size (number of tokens)
    # - 16 number of experts
    gating_logits3 = torch.randn(512, 16, dtype=torch.float32)
    
    # Case 4: Large batch size
    # Shape (1024, 32) represents:
    # - 1024 batch size (number of tokens)
    # - 32 number of experts
    gating_logits4 = torch.randn(1024, 32, dtype=torch.float32)
    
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