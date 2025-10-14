import numpy as np
from swft.core import *
from swft.api import *
from swft.runtime import *

@native_jit(core_num=8)
def tanh_kernel(x, out):
    x_ub = move_to_ub(x)
    tanh_ub = tanh(x_ub)
    out.load(tanh_ub)

def tanh_swft_numpy(x_np):
    out = Tensor("GM", "FP16", x_np.shape, "ND", False)
    x_np.sync_host_to_device()
    tanh_kernel(x_np, out)
    return out

