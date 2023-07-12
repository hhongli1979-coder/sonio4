import sys
import ctypes
import os
import time, json

import torch
cuda = ctypes.CDLL("libcudart.so")

def profile_welder(json_path, device_id):
    lib_path = "build/libakg_naive_rt.so"
    if not os.path.exists(lib_path):
        return None
    lib = ctypes.CDLL(lib_path)
    lib.cuda_init()
    
    with open(json_path) as json_file:
        json_obj = json.load(json_file)
    
    inputs, outputs = [], []
    for tensor in json_obj["input_desc"]:
        if tensor[0]["data_type"] == "int8":
            inputs.append(torch.rand(tensor[0]["shape"], device=device_id) < 0.8)
        elif tensor[0]["data_type"] == "int32":
            inputs.append(torch.randint(10000, tensor[0]["shape"], dtype=torch.int32, device=device_id))
        elif tensor[0]["data_type"] == "float16":
            inputs.append(torch.normal(1, 0.1, tensor[0]["shape"], dtype=torch.float16, device=device_id))
        elif tensor[0]["data_type"] == "float32":
            inputs.append(torch.normal(1, 0.1, tensor[0]["shape"], dtype=torch.float32, device=device_id))
    
    for tensor in json_obj["output_desc"]:
        if tensor["data_type"] == "float16":
            outputs.append(torch.empty(tensor["shape"], dtype=torch.float16, device=device_id))
        elif tensor["data_type"] == "float32":
            outputs.append(torch.empty(tensor["shape"], dtype=torch.float32, device=device_id))
        
    args = [ctypes.c_void_p(tensor.data_ptr()) for tensor in inputs + outputs]
    def get_runtime():
        tic = time.monotonic_ns()
        lib.kernel_entry(*args)
        cuda.cudaDeviceSynchronize()
        return (time.monotonic_ns() - tic) / 1e6

    print("Warming up ...")
    for i in range(1000):
        get_runtime() # warmup


if __name__ == "__main__":
    path = sys.argv[1]
    device_id = int(sys.argv[2])
    profile_welder(path, device_id)
