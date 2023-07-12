import sys
import ctypes
import os
import time, json
import numpy as np
from akg.utils.composite_op_helper import gen_json_data

import torch
cuda = ctypes.CDLL("libcudart.so")

def get_max_diff(tensor_list_a, tensor_list_b):
    assert len(tensor_list_a) > 0
    total_diff = [0]
    for a, b in zip(tensor_list_a, tensor_list_b):
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        if np.any(np.logical_and(np.isnan(a), np.logical_not(np.isnan(b)))):
            return 1e7
        assert a.shape == b.shape
        diff = np.abs(a-b)
        diff /= np.abs(b).clip(1) # handle large floating numbers
        diff = np.max(diff)
        total_diff.append(diff)
    total_diff = max(total_diff)
    return total_diff

def profile_welder(json_path, device_id):
    lib_path = "build/libakg_naive_rt.so"
    if not os.path.exists(lib_path):
        return None
    lib = ctypes.CDLL(lib_path)
    lib.cuda_init()
    
    with open(json_path) as json_file:
        json_obj = json.load(json_file)
    
    input_for_mod, expect, output_indexes = gen_json_data(json.dumps(json_obj), with_compute=True)
    
    inputs, outputs = [], []
    for tensor in input_for_mod[:-len(output_indexes)]:
        inputs.append(torch.from_numpy(tensor).cuda())
    
    for tensor in json_obj["output_desc"]:
        if tensor["data_type"] == "float16":
            outputs.append(torch.empty(tensor["shape"], dtype=torch.float16).cuda())
        elif tensor["data_type"] == "float32":
            outputs.append(torch.empty(tensor["shape"], dtype=torch.float32).cuda())
        
    args = [ctypes.c_void_p(tensor.data_ptr()) for tensor in inputs + outputs]
    def get_runtime():
        tic = time.monotonic_ns()
        lib.kernel_entry(*args)
        cuda.cudaDeviceSynchronize()
        return (time.monotonic_ns() - tic) / 1e6

    print("Warming up ...")
    for i in range(1000):
        get_runtime() # warmup
    max_diff = get_max_diff([tensor.cpu().numpy() for tensor in outputs], expect)
    print("Output diff : ", max_diff)


if __name__ == "__main__":
    path = sys.argv[1]
    device_id = int(sys.argv[2])
    profile_welder(path, device_id)
