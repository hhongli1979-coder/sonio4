import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs fast softmax operation.
    Based on test_fastsoftmax_operation.py from opstest/python/operations/fast_soft_max/
    """

    def __init__(self, head_num=8, q_seq_len=None):
        super(Model, self).__init__()
        self.head_num = head_num
        self.q_seq_len = q_seq_len if q_seq_len is not None else [
            200]  # Default sequence length

    def forward(self, x):
        """
        Perform fast softmax operation on input tensor.

        Args:
            x: Input tensor to be processed

        Returns:
            Softmax output tensor
        """
        golden = torch.empty_like(x)
        start = 0

        for i in range(len(self.q_seq_len)):
            end = start + self.head_num * self.q_seq_len[i] * self.q_seq_len[i]
            cur_data_input = x[start:end].reshape(-1, self.q_seq_len[i])
            cur_golden = torch.softmax(cur_data_input.to(
                torch.float32), dim=-1).to(torch.float16)
            golden[start:end] = cur_golden.reshape(-1)
            start = end

        return golden


# Model parameters - using the same parameters as in test_fastsoftmax_operation.py
# Default parameters for fast softmax operation
default_params = {
    'head_num': 8,      # Default number of heads
    'batch_size': 4,    # Default batch size
    'seq_len_range': (100, 300)  # Default sequence length range
}

# Default sequence lengths for testing
default_seq_lens = [200, 150, 250, 180]  # Example sequence lengths


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_fastsoftmax_operation.py
    """
    # Use default parameters from test_fastsoftmax_operation.py
    batch_size = default_params['batch_size']
    head_num = default_params['head_num']
    q_seq_len = default_seq_lens

    # Generate data_input_list based on q_seq_len
    data_input_list = []
    for i in range(batch_size):
        data_input = torch.randn(
            head_num * q_seq_len[i] * q_seq_len[i]).to(torch.float16)
        data_input_list.append(data_input)

    # Concatenate all inputs
    data_input = torch.cat(data_input_list)

    return [data_input]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For fast softmax operation, we need head_num and q_seq_len.
    """
    # Use default sequence lengths for initialization
    return [default_params['head_num'], default_seq_lens]
