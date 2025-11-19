import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, k, v_matrix):
        return k @ v_matrix


class ModelFlaggems(nn.Module):
    def __init__(self):
        super(ModelFlaggems, self).__init__()

    def forward(self, k, v_matrix):
        import flag_gems

        with flag_gems.use_gems():
            return flag_gems.rwkv_mm_sparsity(k, v_matrix)


def get_inputs():
    n = 512
    embedding_dim = 256
    dtype = torch.float32
    k = torch.rand(n, dtype=dtype)
    V_ = torch.rand(n, embedding_dim, dtype=dtype)
    return [k, V_]


def get_init_inputs():
    return []
