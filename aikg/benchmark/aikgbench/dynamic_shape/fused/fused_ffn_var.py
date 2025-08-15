import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, activation="relu"):
        super(Model, self).__init__()
        self.activation = activation
        
        # For dynamic shape cases, we'll create weights and biases in the forward method
        # based on the input tensor shape

    def forward(self, var):
        # Feed-Forward Network (FFN) with expert routing
        # This operation is commonly used in neural networks for:
        # - Implementing position-wise feed-forward networks in transformer models
        # - Adding non-linearity and capacity to transformer blocks
        # - Processing tokens independently with learned transformations
        
        batch_size, hidden_dim = var.shape
        
        # Create weights and biases dynamically based on input shape
        # Hidden dimension is typically 4x the input dimension in transformers
        hidden_dim_expanded = hidden_dim * 4
        
        weight1 = torch.randn(hidden_dim, hidden_dim_expanded, dtype=var.dtype, device=var.device)
        weight2 = torch.randn(hidden_dim_expanded, hidden_dim, dtype=var.dtype, device=var.device)
        bias1 = torch.randn(hidden_dim_expanded, dtype=var.dtype, device=var.device)
        bias2 = torch.randn(hidden_dim, dtype=var.dtype, device=var.device)
        
        # First linear transformation with bias
        hidden = torch.matmul(var, weight1) + bias1
        
        # Apply activation function
        if self.activation == "relu":
            hidden = torch.relu(hidden)
        elif self.activation == "gelu":
            hidden = torch.nn.functional.gelu(hidden)
        
        # Second linear transformation with bias
        output = torch.matmul(hidden, weight2) + bias2
        
        return output

def get_inputs_dyn_list():
    # FFN variation cases with both aligned and non-aligned shapes
    
    # Case 1: Small tensor size (8, 128) (non-aligned)
    var1 = torch.randn(8, 128, dtype=torch.float16)
    
    # Case 2: Small tensor size (8, 128) (aligned)
    var2 = torch.randn(8, 128, dtype=torch.float16)
    
    # Case 3: Medium tensor size (16, 256) (non-aligned)
    var3 = torch.randn(16, 256, dtype=torch.float16)
    
    # Case 4: Medium tensor size (16, 256) (aligned)
    var4 = torch.randn(16, 256, dtype=torch.float16)
    
    # Case 5: Large tensor size (32, 512) (non-aligned)
    var5 = torch.randn(32, 512, dtype=torch.float16)
    
    return [
        [var1],
        [var2],
        [var3],
        [var4],
        [var5]
    ]

def get_init_inputs():
    # Parameters for FFN
    activation = "relu"  # Activation function
    return [activation]