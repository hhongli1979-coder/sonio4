import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Simple model that performs unpad operation.
    """

    def __init__(self):
        super(Model, self).__init__()

    def forward(self, input_ids, cum_offsets_now, token_num, seq_len):
        """
        Remove padding from input_ids and generate corresponding offsets.

        Args:
            input_ids: [batch, total_length] tensor
            cum_offsets_now: [batch, 1] tensor
            token_num: [1, 1] tensor
            seq_len: [batch, 1] tensor

        Returns:
            x_remove_padding: [1, batch * total_length] tensor
            cum_offsets_out: [batch, 1] tensor
            padding_offset: [1, batch * total_length] tensor
        """
        batch = input_ids.shape[0]
        total_length_imm = input_ids.shape[1]

        # Remove padding from input_ids
        x_remove_padding = input_ids[0, :seq_len[0]]
        for i in range(1, batch):
            x_remove_padding = torch.cat(
                [x_remove_padding, input_ids[i, :seq_len[i]]])

        # Pad to full length
        target_length = batch * total_length_imm
        current_length = x_remove_padding.shape[0]
        if current_length < target_length:
            padding_size = target_length - current_length
            padding = torch.zeros(
                padding_size, dtype=x_remove_padding.dtype, device=x_remove_padding.device)
            x_remove_padding = torch.cat([x_remove_padding, padding])

        x_remove_padding = x_remove_padding.reshape(
            1, batch * total_length_imm)

        # Generate cum_offsets_out
        cum_offsets_out = torch.zeros(
            batch, 1, dtype=torch.int32, device=input_ids.device)
        for i in range(1, batch):
            cum_offsets_out[i] = cum_offsets_now[i - 1]

        # Generate padding_offset
        padding_offset = []
        for i in range(batch):
            if i == 0:
                padding_offset += [0] * seq_len[0].item()
            else:
                padding_offset += [cum_offsets_now[i - 1]
                                   [0].item()] * seq_len[i].item()

        # Add zeros for padding
        zero_offset = torch.zeros(1, batch * total_length_imm - token_num[0][0].item(),
                                  dtype=torch.int32, device=input_ids.device)
        padding_offset = torch.tensor(
            padding_offset, dtype=torch.int32, device=input_ids.device)
        padding_offset = torch.cat([padding_offset, zero_offset.flatten()])
        padding_offset = padding_offset.reshape(1, batch * total_length_imm)

        return x_remove_padding.long(), cum_offsets_out, padding_offset


def get_inputs():
    """
    Generate random input tensors for testing (pure PyTorch version).
    """
    batch = 32
    total_length_imm = 64

    # Generate seq_len
    seq_len = torch.randint(1, total_length_imm + 1,
                            (batch,), dtype=torch.int32)

    # Generate input_ids
    input_ids = torch.zeros((batch, total_length_imm), dtype=torch.int32)
    for i in range(batch):
        input_ids[i, :seq_len[i]] = torch.randint(
            1, 50, (seq_len[i],), dtype=torch.int32)

    # Generate cum_offsets_now
    zeros_num = total_length_imm - seq_len
    cum_offsets_now = torch.cumsum(zeros_num, dim=0)

    # Generate token_num
    token_num = seq_len.sum()

    # Reshape tensors
    cum_offsets_now = cum_offsets_now.reshape(batch, 1)
    token_num = token_num.reshape(1, 1)
    seq_len = seq_len.reshape(batch, 1)

    return [input_ids.long(), cum_offsets_now, token_num, seq_len]


def get_init_inputs():
    """
    Return initialization parameters for the model.
    """
    return []
