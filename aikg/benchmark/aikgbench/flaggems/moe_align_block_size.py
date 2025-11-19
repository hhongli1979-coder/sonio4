import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, block_size):
        super(Model, self).__init__()
        self.block_size = block_size

    def forward(self, topk_ids, num_experts):
        device = topk_ids.device
        block_size = self.block_size
        flat_ids = topk_ids.flatten()
        num_tokens = flat_ids.numel()

        counts = torch.bincount(flat_ids, minlength=num_experts).to(torch.int32)
        padded_counts = ((counts + block_size - 1) // block_size) * block_size

        max_tokens_padded = num_tokens + num_experts * (block_size - 1)
        sorted_token_ids = torch.full(
            (max_tokens_padded,), num_tokens, dtype=torch.int32, device=device
        )
        expert_ids = torch.zeros(
            ((max_tokens_padded + block_size - 1) // block_size,),
            dtype=torch.int32,
            device=device,
        )

        starts = torch.zeros(num_experts, dtype=torch.int32, device=device)
        offset = torch.tensor(0, dtype=torch.int32, device=device)
        for i in range(num_experts):
            starts[i] = offset
            offset = offset + padded_counts[i]

        total_tokens_post_pad = offset.unsqueeze(0)

        cursor = torch.zeros(num_experts, dtype=torch.int32, device=device)
        for idx in range(num_tokens):
            expert = int(flat_ids[idx].item())
            pos = (starts[expert] + cursor[expert]).item()
            sorted_token_ids[pos] = idx
            cursor[expert] += 1

        block_ptr = 0
        for expert in range(num_experts):
            tokens = padded_counts[expert].item()
            n_blocks = tokens // block_size
            for _ in range(n_blocks):
                if block_ptr < expert_ids.size(0):
                    expert_ids[block_ptr] = expert
                    block_ptr += 1

        return sorted_token_ids, expert_ids, total_tokens_post_pad


class ModelFlaggems(nn.Module):
    def __init__(self, block_size):
        super(ModelFlaggems, self).__init__()
        self.block_size = block_size

    def forward(self, topk_ids, num_experts):
        import flag_gems

        with flag_gems.use_gems():
            return flag_gems.moe_align_block_size(topk_ids, num_experts, self.block_size)


def get_inputs():
    num_tokens = 64
    topk = 2
    num_experts = 8
    topk_ids = torch.randint(0, num_experts, (num_tokens, topk), dtype=torch.int32)
    return [topk_ids, num_experts]


def get_init_inputs():
    return [16]
