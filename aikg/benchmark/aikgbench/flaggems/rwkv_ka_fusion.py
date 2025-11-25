import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, H, N):
        super(Model, self).__init__()
        self.H = H
        self.N = N

    def forward(self, k, kk, a, ka):
        T = k.size(0)
        C = k.size(1)
        ref_o_kk = torch.nn.functional.normalize((k * kk).view(T, self.H, self.N), dim=-1).view(
            T, C
        )
        ref_o_k = k * (1 + (a - 1) * ka)
        ref_o_kka = ref_o_kk * a
        return ref_o_k, ref_o_kk, ref_o_kka


class ModelFlaggems(nn.Module):
    def __init__(self, H, N):
        super(ModelFlaggems, self).__init__()
        self.H = H
        self.N = N

    def forward(self, k, kk, a, ka):
        import flag_gems

        with flag_gems.use_gems():
            return flag_gems.rwkv_ka_fusion(k, kk, a, ka, self.H, self.N)


def get_inputs():
    T = 16
    H = 4
    N = 8
    C = H * N
    dtype = torch.float32

    k = torch.rand(T, C, dtype=dtype)
    kk = torch.rand(C, dtype=dtype)
    a = torch.rand(T, C, dtype=dtype)
    ka = torch.rand(C, dtype=dtype)
    return [k, kk, a, ka]


def get_init_inputs():
    return [4, 8]
