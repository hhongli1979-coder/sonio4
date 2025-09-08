
air_code='''
struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def ceil_div(x : i32, y : i32) -> i32 {
    return (x + y - 1) / y;
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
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

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def create_loaddata2d_params(repeat_times : i32, src_stride : i32, if_transpose : bool) -> LoadData2DParams {
    const params: LoadData2DParams;
    params.repeatTimes = repeat_times;
    params.srcStride = src_stride;
    params.dstGap = 0;
    params.ifTranspose = if_transpose;
    return params;
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def create_mmad_params(m : i32, n : i32, k : i32, is_bias : bool) -> MmadParams {
    const params: MmadParams;
    params.m = m;
    params.n = n;
    params.k = k;
    params.isBias = is_bias;
    return params;
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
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

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def get_swizzled_idx(linear_idx : i32, swizzl_count : i32, m_total : i32, n_total : i32) -> SwizzledIdx {
    mut remaining_idx : i32 = linear_idx;
    const num_col_groups = (n_total + swizzl_count - 1) / swizzl_count;
    mut result_row : i32 = 0;
    mut result_col : i32 = 0;
    mut found : i32 = 0;
    for col_group in num_col_groups {
        const start_col = col_group * swizzl_count;
        const end_col = min((col_group + 1) * swizzl_count, n_total);
        const cols_in_group = end_col - start_col;
        const elements_in_group = m_total * cols_in_group;
        const cond_i32 : i32 = remaining_idx < elements_in_group;
        const is_target_group = (1 - found) * cond_i32;
        const row_in_group = remaining_idx / cols_in_group;
        const up_to_down_row = row_in_group;
        const down_to_up_row = m_total - 1 - row_in_group;
        const even_group : i32 = col_group % 2 == 0;
        const group_result_row = even_group * up_to_down_row + (1 - even_group) * down_to_up_row;
        result_row = result_row + is_target_group * group_result_row;
        const col_offset = remaining_idx % cols_in_group;
        const group_result_col = start_col + col_offset;
        result_col = result_col + is_target_group * group_result_col;
        found = found + is_target_group;
        remaining_idx = remaining_idx - (1 - is_target_group) * elements_in_group;
    }
    const ret: SwizzledIdx;
    ret.m_idx = result_row;
    ret.n_idx = result_col;
    return ret;
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def gemm_partial(a : GlobalTensor<f16>, b : GlobalTensor<f16>, c : GlobalTensor<f32>, matrix_m : i32, matrix_k : i32, matrix_n : i32) {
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
    const tiles_n = ceil_div(n, cube_block);
    const a_nd2nz = create_nd2nz_params(m, k, matrix_k, cube_block);
    const mmad_params = create_mmad_params(m, n, baseK, false);
    const total_blocks_m = matrix_m / 128;
    const total_blocks_n = matrix_n / 256;
    const total_blocks_one_core = total_blocks_m * total_blocks_n / 20;
    const swizzl_count : i32 = 1;
    const current_core : i32 = GetBlockIdx();
    // A1队列预取第一个block的第一个数据块;
    if total_blocks_one_core > 0 && num_blocks_k > 0 {
        const first_global_block_idx = 0 * 20 + current_core;
        const first_swizzled = get_swizzled_idx(first_global_block_idx, swizzl_count, total_blocks_m, total_blocks_n);
        const first_block_i = first_swizzled.m_idx;
        const first_block_j = first_swizzled.n_idx;
        const a1LocalTensor_0 = AllocTensor(A1, m * k);
        DataCopy(a1LocalTensor_0, a[first_block_i * 128 * matrix_k + 0 * 256], a_nd2nz);
        EnQue(A1, a1LocalTensor_0);
        // B1队列预取第一个block的第一个数据块(k1=0);
        const k1b : i32 = k / 2;
        for k1 in 2 {
            const b1LocalTensor_0 = AllocTensor(B1, k1b * n);
            DataCopy(b1LocalTensor_0, b[0 * 256 * matrix_n + k1 * 256 / 2 * matrix_n + first_block_j * 256], create_nd2nz_params(k / 2, n, matrix_n, cube_block));
            EnQue(B1, b1LocalTensor_0);
        }
    }
    for local_block_idx in total_blocks_one_core {
        const global_block_idx = local_block_idx * 20 + current_core;
        const swizzled = get_swizzled_idx(global_block_idx, swizzl_count, total_blocks_m, total_blocks_n);
        const block_i = swizzled.m_idx;
        const block_j = swizzled.n_idx;
        const cLocalTensor = AllocTensor(CO1, m * n);
        EnQue(CO1, cLocalTensor);
        for block_k in num_blocks_k {
            // 如果当前是最后一个k且还有下一个block，预取下一个block的第一个k;
            const should_prefetch_next_k = block_k + 1 < num_blocks_k;
            const should_prefetch_next_block = block_k == num_blocks_k - 1 && local_block_idx + 1 < total_blocks_one_core;
            if should_prefetch_next_k {
                const a1LocalTensor_next1 = AllocTensor(A1, m * k);
                DataCopy(a1LocalTensor_next1, a[block_i * 128 * matrix_k + (block_k + 1) * 256], a_nd2nz);
                EnQue(A1, a1LocalTensor_next1);
            } else {
                if should_prefetch_next_block {
                    const next_global_block_idx = (local_block_idx + 1) * 20 + current_core;
                    const next_swizzled = get_swizzled_idx(next_global_block_idx, swizzl_count, total_blocks_m, total_blocks_n);
                    const next_block_i = next_swizzled.m_idx;
                    const next_block_j = next_swizzled.n_idx;
                    const a1LocalTensor_next2 = AllocTensor(A1, m * k);
                    DataCopy(a1LocalTensor_next2, a[next_block_i * 128 * matrix_k + 0 * 256], a_nd2nz);
                    EnQue(A1, a1LocalTensor_next2);
                }
            }
            // 获取当前迭代的A1数据;
            const a1LoadTensor = DeQue(A1);
            const k1b : i32 = k / 2;
            const k_batches = k / baseK;
            for k1 in 2 {
                if should_prefetch_next_k && k1 == 0 {
                    for k2 in 2 {
                        const b1LocalTensor_next1 = AllocTensor(B1, k1b * n);
                        DataCopy(b1LocalTensor_next1, b[(block_k + 1) * 256 * matrix_n + k2 * 256 / 2 * matrix_n + block_j * 256], create_nd2nz_params(k / 2, n, matrix_n, cube_block));
                        EnQue(B1, b1LocalTensor_next1);
                    }
                } else {
                    if should_prefetch_next_block && k1 == 0 {
                        const next_global_block_idx_b1 = (local_block_idx + 1) * 20 + current_core;
                        const next_swizzled_b1 = get_swizzled_idx(next_global_block_idx_b1, swizzl_count, total_blocks_m, total_blocks_n);
                        const next_block_j_b1 = next_swizzled_b1.n_idx;
                        for k2 in 2 {
                            const b1LocalTensor_next2 = AllocTensor(B1, k1b * n);
                            DataCopy(b1LocalTensor_next2, b[0 * 256 * matrix_n + k2 * 256 / 2 * matrix_n + next_block_j_b1 * 256], create_nd2nz_params(k / 2, n, matrix_n, cube_block));
                            EnQue(B1, b1LocalTensor_next2);
                        }
                    }
                }
                const b1LoadTensor = DeQue(B1);
                for k_batch in k1 * 2..k1 * 2 + 2 {
                    const a2LocalTensor = AllocTensor(A2, m * baseK);
                    for i in tiles_m {
                        LoadData(a2LocalTensor[i * tiles_k0 * cube_block_size], a1LoadTensor[i * cube_block_size + k_batch * baseK * tiles_m * cube_block], create_loaddata2d_params(tiles_k0, tiles_m, false));
                    }
                    EnQue(A2, a2LocalTensor);
                    // 在最后一次LoadData完成后，立即释放a1LoadTensor;
                    if k_batch == 3 {
                        FreeTensor(A1, a1LoadTensor);
                    }
                    const a2Tensor = DeQue(A2);
                    const b2LocalTensor = AllocTensor(B2, baseK * n);
                    for j in tiles_k0 {
                        LoadData(b2LocalTensor[j * tiles_n * cube_block_size], b1LoadTensor[j * cube_block_size + (k_batch - k1 * 2) * baseK * cube_block], create_loaddata2d_params(tiles_n, ceil_div(k, cube_block) / 2, true));
                    }
                    EnQue(B2, b2LocalTensor);
                    // 在最后一次LoadData(B2)完成后，立即释放b1LoadTensor;
                    if k_batch == k1 * 2 + 2 - 1 {
                        FreeTensor(B1, b1LoadTensor);
                    }
                    const b2Tensor = DeQue(B2);
                    mmad_params.isBias = block_k != 0 || k_batch != 0;
                    const cTensor = DeQue(CO1);
                    Mmad(cTensor, a2Tensor, b2Tensor, mmad_params);
                    EnQue(CO1, cTensor);
                    FreeTensor(A2, a2Tensor);
                    FreeTensor(B2, b2Tensor);
                }
            }
        }
        const cFinalTensor = DeQue(CO1);
        Fixpipe(c[block_i * 128 * matrix_n + block_j * 256], cFinalTensor, create_fixpipe_params(n, m, m, matrix_n));
        FreeTensor(CO1, cFinalTensor);
    }
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def square_matrix_multiplication_custom(a : GlobalTensor<f16>, b : GlobalTensor<f16>, c : GlobalTensor<f32>) {
    KERNEL_TASK_TYPE_DEFAULT();
    const blockIdx : i32 = GetBlockIdx();
    const USED_CORES : i32 = 4 * 5;
    if blockIdx < USED_CORES {
        gemm_partial(a, b, c, 2048, 2048, 2560);
    }
}
'''
