import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, activation="relu", inner_precise=1, tokens_index_flag=True):
        super(Model, self).__init__()
        self.activation = activation
        self.inner_precise = inner_precise
        self.tokens_index_flag = tokens_index_flag
        
        # FFN layers with expert-specific weights
        # For simplicity, we're using a single expert here
        self.weight1 = nn.Parameter(torch.randn(4096, 8192, dtype=torch.float16))
        self.weight2 = nn.Parameter(torch.randn(8192, 4096, dtype=torch.float16))
        self.bias1 = nn.Parameter(torch.randn(8192, dtype=torch.float16))
        self.bias2 = nn.Parameter(torch.randn(4096, dtype=torch.float16))

    def forward(self, x):
        # Feed-Forward Network (FFN) with expert routing
        # This operation is commonly used in neural networks for:
        # - Implementing position-wise feed-forward networks in transformer models
        # - Adding non-linearity and capacity to transformer blocks
        # - Processing tokens independently with learned transformations
        
        # First linear transformation with bias
        hidden = torch.matmul(x, self.weight1) + self.bias1
        
        # Apply activation function
        if self.activation == "relu":
            hidden = torch.relu(hidden)
        elif self.activation == "gelu":
            hidden = torch.nn.functional.gelu(hidden)
        
        # Second linear transformation with bias
        output = torch.matmul(hidden, self.weight2) + self.bias2
        
        return output

def get_inputs():
    # Batch size: 64 (divisible by 16)
    # Hidden dimension: 4096
    x = torch.randn(64, 4096, dtype=torch.float16)
    return [x]

def get_init_inputs():
    # Parameters for FFN
    activation = "relu"     # Activation function
    inner_precise = 1       # Precision flag
    tokens_index_flag = True # Token indexing flag
    return [activation, inner_precise, tokens_index_flag]