import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, activation="relu"):
        super(Model, self).__init__()
        self.activation = activation
        
        # For dynamic shape cases, we'll create weights and biases in the forward method
        # based on the input tensor shape

    def forward(self, input_tensor):
        # Feed-Forward Network (FFN) with expert routing
        # This operation is commonly used in neural networks for:
        # - Implementing position-wise feed-forward networks in transformer models
        # - Adding non-linearity and capacity to transformer blocks
        # - Processing tokens independently with learned transformations
        
        batch_size, hidden_dim = input_tensor.shape
        
        # Create weights and biases dynamically based on input shape
        # Hidden dimension is typically 4x the input dimension in transformers
        hidden_dim_expanded = hidden_dim * 4
        
        weight1 = torch.randn(hidden_dim, hidden_dim_expanded, dtype=input_tensor.dtype, device=input_tensor.device)
        weight2 = torch.randn(hidden_dim_expanded, hidden_dim, dtype=input_tensor.dtype, device=input_tensor.device)
        bias1 = torch.randn(hidden_dim_expanded, dtype=input_tensor.dtype, device=input_tensor.device)
        bias2 = torch.randn(hidden_dim, dtype=input_tensor.dtype, device=input_tensor.device)
        
        # First linear transformation with bias
        hidden = torch.matmul(input_tensor, weight1) + bias1
        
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
    
    # Case 1: 16-aligned batch, 16-aligned hidden
    # Shape (256, 1344) represents a batch of 256 samples with 1344 features each
    var1 = torch.randn(256, 1344, dtype=torch.float16)
    
    # Case 2: Non-16-aligned batch, 16-aligned hidden
    # Shape (125, 2688) represents a batch of 125 samples with 2688 features each
    var2 = torch.randn(125, 2688, dtype=torch.float16)
    
    # Case 3: 16-aligned batch, non-16-aligned hidden
    # Shape (512, 4096) represents a batch of 512 samples with 4096 features each
    var3 = torch.randn(512, 4096, dtype=torch.float16)
    
    # Case 4: Large batch size
    # Shape (1024, 8192) represents a batch of 1024 samples with 8192 features each
    var4 = torch.randn(1024, 8192, dtype=torch.float16)
    
    return [
        [var1],
        [var2],
        [var3],
        [var4]
    ]

def get_init_inputs():
    # Parameters for FFN
    activation = "relu"  # Activation function
    return [activation]