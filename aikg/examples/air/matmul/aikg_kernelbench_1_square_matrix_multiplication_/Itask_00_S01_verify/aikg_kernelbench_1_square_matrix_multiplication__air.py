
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

def get_swizzled_m_idx(loop_idx : i32, m_loop : i32, n_loop : i32, swizzl_direction : i32, swizzl_count : i32) -> i32 {
    const in_batch_idx = loop_idx % (m_loop * n_loop);
    mut result : i32 = 0;
    mut tile_block_loop : i32 = 0;
    mut tile_block_idx : i32 = 0;
    mut in_tile_block_idx : i32 = 0;
    mut n_row : i32 = 0;
    mut n_col : i32 = 0;
    if swizzl_direction == 0 {
        tile_block_loop = (m_loop + swizzl_count - 1) / swizzl_count;
        tile_block_idx = in_batch_idx / (swizzl_count * n_loop);
        in_tile_block_idx = in_batch_idx % (swizzl_count * n_loop);
        n_row = swizzl_count;
        if tile_block_idx == tile_block_loop - 1 {
            n_row = m_loop - swizzl_count * tile_block_idx;
        }
        result = tile_block_idx * swizzl_count + in_tile_block_idx / n_loop;
    } else {
        tile_block_loop = (n_loop + swizzl_count - 1) / swizzl_count;
        tile_block_idx = in_batch_idx / (swizzl_count * m_loop);
        in_tile_block_idx = in_batch_idx % (swizzl_count * m_loop);
        n_col = swizzl_count;
        if tile_block_idx == tile_block_loop - 1 {
            n_col = n_loop - swizzl_count * tile_block_idx;
        }
        result = in_tile_block_idx % m_loop;
    }
    return result;
}

def get_swizzled_n_idx(loop_idx : i32, m_loop : i32, n_loop : i32, swizzl_direction : i32, swizzl_count : i32) -> i32 {
    const in_batch_idx = loop_idx % (m_loop * n_loop);
    mut result : i32 = 0;
    mut tile_block_loop : i32 = 0;
    mut tile_block_idx : i32 = 0;
    mut in_tile_block_idx : i32 = 0;
    mut n_row : i32 = 0;
    mut n_col : i32 = 0;
    if swizzl_direction == 0 {
        tile_block_loop = (m_loop + swizzl_count - 1) / swizzl_count;
        tile_block_idx = in_batch_idx / (swizzl_count * n_loop);
        in_tile_block_idx = in_batch_idx % (swizzl_count * n_loop);
        n_row = swizzl_count;
        if tile_block_idx == tile_block_loop - 1 {
            n_row = m_loop - swizzl_count * tile_block_idx;
        }
        result = in_tile_block_idx % n_loop;
    } else {
        tile_block_loop = (n_loop + swizzl_count - 1) / swizzl_count;
        tile_block_idx = in_batch_idx / (swizzl_count * m_loop);
        in_tile_block_idx = in_batch_idx % (swizzl_count * m_loop);
        n_col = swizzl_count;
        if tile_block_idx == tile_block_loop - 1 {
            n_col = n_loop - swizzl_count * tile_block_idx;
        }
        result = tile_block_idx * swizzl_count + in_tile_block_idx / m_loop;
    }
    return result;
}

def gemm_partial(a : GlobalTensor<f16>, b : GlobalTensor<f16>, c : GlobalTensor<f32>, matrix_m : i32, matrix_k : i32, matrix_n : i32, start_block_i : i32, end_block_i : i32, start_block_j : i32, end_block_j : i32) {
    const cube_block : i32 = 16;
    const cube_block_size : i32 = 256;
    const m : i32 = 128;
    const k : i32 = 256;
    const n : i32 = 256;
    const baseK : i32 = k / 4;
    const num_blocks_k = matrix_k / 256;
    // Hoisted invariants;
    const tiles_m = ceil_div(m, cube_block);
    const tiles_k0 = ceil_div(baseK, cube_block);
    const tiles_k = ceil_div(k, cube_block);
    const tiles_n = ceil_div(n, cube_block);
    const a_nd2nz = create_nd2nz_params(m, k, matrix_k, cube_block);
    const b_nd2nz = create_nd2nz_params(k, n, matrix_n, cube_block);
    const mmad_params_false = create_mmad_params(m, n, baseK, false);
    const mmad_params_true = create_mmad_params(m, n, baseK, true);
    const total_blocks_per_core = (end_block_i - start_block_i) * (end_block_j - start_block_j);
    const m_loop = end_block_i - start_block_i;
    const n_loop = end_block_j - start_block_j;
    const swizzl_direction : i32 = 0;
    const swizzl_count : i32 = 2;
    for loop_idx in total_blocks_per_core {
        const swizzl_m_idx = get_swizzled_m_idx(loop_idx, m_loop, n_loop, swizzl_direction, swizzl_count);
        const swizzl_n_idx = get_swizzled_n_idx(loop_idx, m_loop, n_loop, swizzl_direction, swizzl_count);
        const block_i = start_block_i + swizzl_m_idx;
        const block_j = start_block_j + swizzl_n_idx;
        for block_k in num_blocks_k {
            const cLocal = LocalTensor(CO1, c, m * n, 0);
            const a1Local = LocalTensor(A1, a, m * k, 0);
            const b1Local = LocalTensor(B1, b, k * n, 0);
            DataCopy(a1Local, a[block_i * 128 * matrix_k + block_k * 256], a_nd2nz);
            DataCopy(b1Local, b[block_k * 256 * matrix_n + block_j * 256], b_nd2nz);
            for k_batch in k / baseK {
                const a2Local = LocalTensor(A2, a, m * baseK, 0);
                for i in tiles_m {
                    LoadData(a2Local[i * tiles_k0 * cube_block_size], a1Local[i * cube_block_size + k_batch * baseK * tiles_m * cube_block], create_loaddata2d_params(tiles_k0, tiles_m, false));
                }
                const b2Local = LocalTensor(B2, b, baseK * n, 0);
                for j in tiles_k0 {
                    LoadData(b2Local[j * tiles_n * cube_block_size], b1Local[j * cube_block_size + k_batch * baseK * cube_block], create_loaddata2d_params(tiles_n, tiles_k, true));
                }
                if block_k == 0 && k_batch == 0 {
                    Mmad(cLocal, a2Local, b2Local, mmad_params_false);
                } else {
                    Mmad(cLocal, a2Local, b2Local, mmad_params_true);
                }
                if block_k == num_blocks_k - 1 && k_batch == 4 - 1 {
                    Fixpipe(c[block_i * 128 * matrix_n + block_j * 256], cLocal, create_fixpipe_params(n, m, m, matrix_n));
                }
            }
        }
    }
}

def square_matrix_multiplication_custom(a : GlobalTensor<f16>, b : GlobalTensor<f16>, c : GlobalTensor<f32>) {
    KERNEL_TASK_TYPE_DEFAULT();
    const blockIdx : i32 = GetBlockIdx();
    const USED_CORES : i32 = 4 * 5;
    if blockIdx < USED_CORES {
        const cores_per_row : i32 = 4;
        const cores_per_col : i32 = 5;
        const core_row = blockIdx / cores_per_col;
        const core_col = blockIdx % cores_per_col;
        const blocks_per_core_row = 2048 / 128 / cores_per_row;
        const blocks_per_core_col = 2560 / 256 / cores_per_col;
        const start_block_i = core_row * blocks_per_core_row;
        const end_block_i = start_block_i + blocks_per_core_row;
        const start_block_j = core_col * blocks_per_core_col;
        const end_block_j = start_block_j + blocks_per_core_col;
        gemm_partial(a, b, c, 2048, 2048, 2560, start_block_i, end_block_i, start_block_j, end_block_j);
    }
}
'''
