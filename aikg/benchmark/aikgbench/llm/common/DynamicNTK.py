import torch
import torch.nn as nn
import math


class Model(nn.Module):
    """
    Simple model that performs dynamic NTK (Neural Tangent Kernel) operation.
    """

    def __init__(self, output_type=1):
        super(Model, self).__init__()
        self.output_type = output_type

    def forward(self, position_ids, inv_freqs, seq_lens):
        """
        Perform dynamic NTK operation to generate sinusoidal position embeddings.

        Args:
            position_ids: Position IDs tensor [num_tokens]
            inv_freqs: Inverse frequencies tensor [batch, dim/2]
            seq_lens: Sequence lengths tensor [batch]

        Returns:
            Tuple of (sin_output, cos_output) tensors
        """
        off = 0
        num_tokens = position_ids.shape[0]
        dim = inv_freqs.shape[1] * 2
        batch_num = seq_lens.shape[0]

        # Determine output type
        otype = torch.float16 if self.output_type == 0 else torch.bfloat16

        sin_out = torch.zeros([num_tokens, dim], dtype=torch.float32)
        cos_out = torch.zeros([num_tokens, dim], dtype=torch.float32)

        for batch_id in range(batch_num):
            pos_len = seq_lens[batch_id]
            freqs = torch.einsum('i,j->ij',
                                 position_ids[off:off +
                                              pos_len].to(torch.float32),
                                 inv_freqs[batch_id])
            emb = torch.cat((freqs, freqs), dim=-1)
            cos_out[off:off + pos_len, :] = emb.cos()
            sin_out[off:off + pos_len, :] = emb.sin()
            off += pos_len

        return sin_out.to(otype), cos_out.to(otype)


# Model parameters - using the same parameters as in test_dynamic_ntk.py
# Default parameters for dynamic NTK operation
default_params = {
    'output_type': 1,  # Default output type (1 for bfloat16, 0 for float16)
    'batch': 16,       # Default batch size
    'num_tokens': 256,  # Default number of tokens
    'dim': 128,        # Default dimension
    'max_seq_len': 256000  # Default maximum sequence length
}


def get_inputs():
    """
    Generate random input tensors for testing.
    Returns tensors with different data types as tested in test_dynamic_ntk.py
    """
    # Use default parameters from test_dynamic_ntk.py
    batch = default_params['batch']
    num_tokens = default_params['num_tokens']
    dim = default_params['dim']
    max_seq_len = default_params['max_seq_len']

    # Generate test data similar to test_dynamic_ntk.py
    aux_array = torch.arange(0, dim, 2, dtype=torch.float32) / dim
    batch_base = torch.randint(10000, 50000, [batch], dtype=torch.float32)
    position_ids = torch.randint(
        0, max_seq_len, [num_tokens], dtype=torch.int32)
    inv_freqs = torch.zeros([batch, int(dim / 2)], dtype=torch.float32)

    for i in range(batch):
        inv_freqs[i, :] = 1.0 / batch_base[i] ** aux_array

    avg_seq_len = int(num_tokens / batch)
    seq_lens = torch.ones([batch], dtype=torch.int32) * avg_seq_len
    seq_lens[0] += num_tokens - avg_seq_len * batch

    return [position_ids, inv_freqs, seq_lens]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    For dynamic NTK operation, we need the output type.
    """
    return [default_params['output_type']]  # Default output type (1 for bfloat16)
