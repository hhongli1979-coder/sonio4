import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs pad operation (sequence gather from padded output).
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, tmp_out, padding_offset, seq_len, input_ids):
        """
        Gather the last valid output for each sequence in the batch.

        Args:
            tmp_out: [token_num, hidden_dim] tensor
            padding_offset: [1, token_num] tensor
            seq_len: [batch, 1] tensor
            input_ids: [batch, total_length] tensor

        Returns:
            out: [batch, hidden_dim] tensor
        """
        batch = input_ids.shape[0]
        hidden_dim = tmp_out.shape[1]
        out = torch.zeros((batch, hidden_dim),
                          dtype=tmp_out.dtype, device=tmp_out.device)
        temp_val = 0
        for i in range(batch):
            temp_val = temp_val + seq_len[i][0].item()
            out[i] = tmp_out[temp_val - 1].cpu()
        return out


def get_inputs():
    """
    Generate random input tensors for testing (pure PyTorch version).
    """
    batch = 32
    total_length = 64
    hidden_dim = 4096
    seq_len = torch.randint(1, total_length, (batch,), dtype=torch.int32)
    input_ids = torch.zeros((batch, total_length), dtype=torch.long)
    token_num = seq_len.sum().item()
    tmp_out = (torch.rand(token_num, hidden_dim) *
               2 - 1).to(torch.float16)  # [-1, 1]
    # 构造 input_ids
    for i in range(batch):
        input_ids[i, :seq_len[i]] = torch.randint(
            1, 50, (seq_len[i],), dtype=torch.long)
    # 构造 padding_offset
    zeros_num = total_length - seq_len
    cum_offsets_now = torch.cumsum(zeros_num, dim=0)
    padding_offset = []
    for i in range(batch):
        if i == 0:
            padding_offset += [0] * seq_len[0].item()
        else:
            padding_offset += [cum_offsets_now[i - 1].item()] * \
                seq_len[i].item()
    padding_offset = torch.tensor(
        padding_offset, dtype=torch.int32).reshape(1, token_num)
    seq_len = seq_len.reshape(batch, 1)
    return [tmp_out, padding_offset, seq_len, input_ids]


def get_init_inputs():
    return []
