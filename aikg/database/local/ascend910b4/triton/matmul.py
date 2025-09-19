import torch
import triton
import triton.language as tl
import triton.runtime.driver as driver


# get device properties of npu
def get_npu_properties():
    device = torch.npu.current_device()
    return driver.active.utils.get_device_properties(device)

@triton.jit
def matmul_kernel(
        mat_a, mat_b, mat_c,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        num_cores: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SWIZZLE_COUNT: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    task_m_idx = 0
    task_n_idx = 0

    NUM_BLOCKS_M = triton.cdiv(M, BLOCK_M)
    NUM_BLOCKS_N = triton.cdiv(N, BLOCK_N)
    NUM_BLOCKS = NUM_BLOCKS_M * NUM_BLOCKS_N
    for block_idx in range (
            pid, NUM_BLOCKS, num_cores
        ):
        # 以nZ方向为例
        in_batch_idx = block_idx % (NUM_BLOCKS_M * NUM_BLOCKS_N)
        in_batch_idx = block_idx % NUM_BLOCKS
        tile_block_loop = (NUM_BLOCKS_M + SWIZZLE_COUNT - 1) // SWIZZLE_COUNT
        tile_block_idx = in_batch_idx // (SWIZZLE_COUNT * NUM_BLOCKS_N)
        in_tile_block_idx = in_batch_idx % (SWIZZLE_COUNT * NUM_BLOCKS_N)

        n_row = SWIZZLE_COUNT
        if tile_block_idx == tile_block_loop - 1:
            n_row = NUM_BLOCKS_M - SWIZZLE_COUNT * tile_block_idx
        task_m_idx = tile_block_idx * SWIZZLE_COUNT + in_tile_block_idx % n_row
        task_n_idx = in_tile_block_idx // n_row
        if tile_block_idx % 2 != 0:
            task_n_idx = NUM_BLOCKS_N - task_n_idx - 1
        
        m_start = task_m_idx * BLOCK_M
        n_start = task_n_idx * BLOCK_N
        
        mat_c_block = tl.zeros((BLOCK_M, BLOCK_N),dtype = tl.float32)
        for k_start in range(0, K, BLOCK_K):
            mat_a_offset = ((m_start + tl.arange(0, BLOCK_M)) * K)[:, None] + (
                k_start + tl.arange(0, BLOCK_K)
            )[None, :]
            mat_a_mask = ((m_start + tl.arange(0, BLOCK_M)) < M)[:, None] & (
                (k_start + tl.arange(0, BLOCK_K)) < K
            )[None, :]
            mat_a_block = tl.load(mat_a + mat_a_offset, mask = mat_a_mask, other = 0.0)
            tl.compile_hint(mat_a_block, "dot_pad_only_k")
            mat_b_offset = ((k_start + tl.arange(0, BLOCK_K)) * N)[:, None] + ( 
                n_start + tl.arange(0, BLOCK_N)
            )[None, :]
            mat_b_mask = ((k_start + tl.arange(0, BLOCK_K)) < K)[:, None] & (
                (n_start + tl.arange(0, BLOCK_N)) < N
            )[None, :]
            mat_b_block = tl.load(mat_b + mat_b_offset, mask = mat_b_mask, other = 0.0)
            tl.compile_hint(mat_b_block, "dot_pad_only_k")
            mat_c_block = tl.dot(mat_a_block, mat_b_block, mat_c_block)
        mat_c_offset = ((m_start + tl.arange(0, BLOCK_M)) * N)[:, None] + (
            n_start + tl.arange(0, BLOCK_N)
        )[None, :]
        mat_c_mask = ((m_start + tl.arange(0, BLOCK_M)) < M)[:, None] & (
            (n_start + tl.arange(0, BLOCK_N)) < N
        )[None, :]
        tl.store(mat_c + mat_c_offset, mat_c_block.to(tl.bfloat16), mask = mat_c_mask)

def triton_matmul(
    mat_a,
    mat_b,
):
    m = mat_a.shape[0]
    k = mat_a.shape[1]
    n = mat_b.shape[1]
    mat_c = torch.empty(m, n, dtype=mat_a.dtype, device=mat_a.device)
    
    BLOCK_M = 128
    BLOCK_N = 256
    BLOCK_K = 256
    SWIZZLE_COUNT = 4

    num_cores = get_npu_properties()["num_aicore"]
    matmul_kernel[(num_cores,)] (
        mat_a, mat_b, mat_c,
        m, n, k,
        num_cores,
        BLOCK_M, BLOCK_N, BLOCK_K,
        SWIZZLE_COUNT
    )
    return mat_c
