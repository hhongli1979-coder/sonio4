import numpy as np


air_code='''
def ceil_div(x : i32, y : i32) -> i32 {
    return (x + y - 1) / y;
}

def create_nd2nz_params(n_value : i32, d_value : i32, src_d_value : i32, cube_block : i32) -> Nd2NzParams {
    const params: Nd2NzParams;
    params.ndNum = 1;
    params.nValue = n_value;
    params.dValue = d_value;
    params.srcNdMatrixStride = 0;
    params.srcDValue = src_d_value;
    params.dstNzC0Stride = ceil_div(n_value, cube_block) * cube_block;
    params.dstNzNStride = 1;
    params.dstNzMatrixStride = 0;
    return params;
}

def create_loaddata2d_params(repeat_times : i32, src_stride : i32, if_transpose : bool) -> LoadData2DParams {
    const params: LoadData2DParams;
    params.repeatTimes = repeat_times;
    params.srcStride = src_stride;
    params.dstGap = 0;
    params.ifTranspose = if_transpose;
    return params;
}

def create_mmad_params(m : i32, n : i32, k : i32, is_bias : bool) -> MmadParams {
    const params: MmadParams;
    params.m = m;
    params.n = n;
    params.k = k;
    params.isBias = is_bias;
    return params;
}

def create_fixpipe_params(n_size : i32, m_size : i32, src_stride : i32, dst_stride : i32) -> FixpipeParamsV220 {
    const params: FixpipeParamsV220;
    params.nSize = n_size;
    params.mSize = m_size;
    params.srcStride = src_stride;
    params.dstStride = dst_stride;
    params.ndNum = 1;
    params.srcNdStride = 0;
    params.dstNdStride = 0;
    return params;
}

def gemm(a : GlobalTensor<f16>, b : GlobalTensor<f16>, c : GlobalTensor<f32>, matrix_m : i32, matrix_k : i32, matrix_n : i32) {
    const block_size : i32 = 32;
    const cube_block : i32 = 16;
    const cube_block_size : i32 = 256;
    const m : i32 = block_size;
    const k : i32 = block_size;
    const n : i32 = block_size;
    const num_blocks_i = matrix_m / block_size;
    const num_blocks_j = matrix_n / block_size;
    const num_blocks_k = matrix_k / block_size;
    for block_i in num_blocks_i {
        for block_j in num_blocks_j {
            const cLocal = LocalTensor(CO1, c, m * n, 0);
            for block_k in num_blocks_k {
                const a1Local = LocalTensor(A1, a, m * k, 0);
                const b1Local = LocalTensor(B1, b, m * k, 0);
                const a2Local = LocalTensor(A2, a, k * n, 0);
                const b2Local = LocalTensor(B2, b, k * n, 0);
                DataCopy(a1Local, a[block_i * block_size * matrix_k + block_k * block_size], create_nd2nz_params(m, k, matrix_k, cube_block));
                DataCopy(b1Local, b[block_k * block_size * matrix_n + block_j * block_size], create_nd2nz_params(k, n, matrix_n, cube_block));
                for i in ceil_div(m, cube_block) {
                    LoadData(a2Local[i * ceil_div(m, cube_block) * cube_block_size], a1Local[i * cube_block_size], create_loaddata2d_params(ceil_div(k, cube_block), ceil_div(m, cube_block), false));
                }
                for j in ceil_div(k, cube_block) {
                    LoadData(b2Local[j * ceil_div(n, cube_block) * cube_block_size], b1Local[j * cube_block_size], create_loaddata2d_params(ceil_div(n, cube_block), ceil_div(k, cube_block), true));
                }
                Mmad(cLocal, a2Local, b2Local, create_mmad_params(m, n, k, block_k > 0));
            }
            Fixpipe(c[block_i * block_size * matrix_n + block_j * block_size], cLocal, create_fixpipe_params(n, m, m, matrix_n));
        }
    }
}

def gemm_partial(a : GlobalTensor<f16>, b : GlobalTensor<f16>, c : GlobalTensor<f32>, matrix_m : i32, matrix_k : i32, matrix_n : i32, start_block_i : i32, end_block_i : i32, start_block_j : i32, end_block_j : i32) {
    const block_size : i32 = 32;
    const cube_block : i32 = 16;
    const cube_block_size : i32 = 256;
    const m : i32 = block_size;
    const k : i32 = block_size;
    const n : i32 = block_size;
    const num_blocks_k = matrix_k / block_size;
    for block_i in start_block_i..end_block_i {
        for block_j in start_block_j..end_block_j {
            const cLocal = LocalTensor(CO1, c, m * n, 0);
            for block_k in num_blocks_k {
                const a1Local = LocalTensor(A1, a, m * k, 0);
                const b1Local = LocalTensor(B1, b, m * k, 0);
                const a2Local = LocalTensor(A2, a, k * n, 0);
                const b2Local = LocalTensor(B2, b, k * n, 0);
                DataCopy(a1Local, a[block_i * block_size * matrix_k + block_k * block_size], create_nd2nz_params(m, k, matrix_k, cube_block));
                DataCopy(b1Local, b[block_k * block_size * matrix_n + block_j * block_size], create_nd2nz_params(k, n, matrix_n, cube_block));
                for i in ceil_div(m, cube_block) {
                    LoadData(a2Local[i * ceil_div(m, cube_block) * cube_block_size], a1Local[i * cube_block_size], create_loaddata2d_params(ceil_div(k, cube_block), ceil_div(m, cube_block), false));
                }
                for j in ceil_div(k, cube_block) {
                    LoadData(b2Local[j * ceil_div(n, cube_block) * cube_block_size], b1Local[j * cube_block_size], create_loaddata2d_params(ceil_div(n, cube_block), ceil_div(k, cube_block), true));
                }
                Mmad(cLocal, a2Local, b2Local, create_mmad_params(m, n, k, block_k > 0));
            }
            Fixpipe(c[block_i * block_size * matrix_n + block_j * block_size], cLocal, create_fixpipe_params(n, m, m, matrix_n));
        }
    }
}

def square_matrix_multiplication_custom(a : GlobalTensor<f16>, b : GlobalTensor<f16>, c : GlobalTensor<f32>) {
    KERNEL_TASK_TYPE_DEFAULT();
    const blockIdx : i32 = GetBlockIdx();
    const USED_CORES : i32 = 16;
    if blockIdx < USED_CORES {
        const block_size : i32 = 32;
        const cores_per_row : i32 = 4;
        const cores_per_col : i32 = 4;
        const core_row = blockIdx / cores_per_row;
        const core_col = blockIdx % cores_per_row;
        const blocks_per_core_row = 2048 / block_size / cores_per_row;
        const blocks_per_core_col = 2048 / block_size / cores_per_col;
        const start_block_i = core_row * blocks_per_core_row;
        const end_block_i = start_block_i + blocks_per_core_row;
        const start_block_j = core_col * blocks_per_core_col;
        const end_block_j = start_block_j + blocks_per_core_col;
        gemm_partial(a, b, c, 2048, 2048, 2048, start_block_i, end_block_i, start_block_j, end_block_j);
    }
}
'''
