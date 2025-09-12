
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

def round_up_16(x : i32) -> i32 {
    const c16 : i32 = 16;
    return ceil_div(x, c16) * c16;
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def calc_actual_size(total_dim : i32, idx : i32, tile_size : i32) -> i32 {
    return min(total_dim - idx * tile_size, tile_size);
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def create_nd2nz_params(n_block : i32, n_value : i32, d_value : i32, src_d_value : i32, cube_block : i32) -> Nd2NzParams {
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

def CopyGM2A1(a : GlobalTensor<f16>, block_i : i32, block_j : i32, block_k : i32, matrix_k : i32, blockM : i32, blockK : i32, m_actual : i32, k_actual : i32) {
    const a1 = AllocTensor(A1, blockM * blockK);
    const a1_param : Nd2NzParams = create_nd2nz_params(blockM, m_actual, k_actual, matrix_k, 16);
    DataCopy(a1, a[block_i * blockM * matrix_k + block_k * blockK], a1_param);
    EnQue(A1, a1);
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def CopyGM2B1(b : GlobalTensor<f16>, block_i : i32, block_j : i32, block_k : i32, matrix_n : i32, blockK : i32, blockN : i32, k_actual : i32, n_actual : i32) {
    const b1 = AllocTensor(B1, blockK * blockN);
    DataCopy(b1, b[block_j * blockN + block_k * blockK * matrix_n], create_nd2nz_params(k_actual, k_actual, n_actual, matrix_n, 16));
    EnQue(B1, b1);
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def CopyA12A2(a1 : LocalTensor<f16>, block_i : i32, block_j : i32, block_k : i32, k_batch : i32, k_batches : i32, blockM : i32, baseK : i32, m_round : i32, k0_round : i32) {
    const a2 = AllocTensor(A2, blockM * baseK);
    for i in m_round / 16 {
        LoadData(a2[i * k0_round * 16], a1[i * 256 + k_batch * baseK * m_round], create_loaddata2d_params(k0_round / 16, m_round / 16, false));
    }
    EnQue(A2, a2);
    if k_batch == k_batches - 1 {
        FreeTensor(A1, a1);
    }
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def CopyB12B2(b1 : LocalTensor<f16>, block_i : i32, block_j : i32, block_k : i32, k_batch : i32, k_batches : i32, blockN : i32, baseK : i32, n_round : i32, k0_round : i32, k_round : i32) {
    const b2 = AllocTensor(B2, baseK * blockN);
    for j in k0_round / 16 {
        LoadData(b2[j * n_round * 16], b1[j * 256 + k_batch * baseK * 16], create_loaddata2d_params(n_round / 16, k_round / 16, true));
    }
    EnQue(B2, b2);
    if k_batch == k_batches - 1 {
        FreeTensor(B1, b1);
    }
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def ComputeMmad(co1 : LocalTensor<f32>, block_i : i32, block_j : i32, block_k : i32, num_blocks_k : i32, k_batch : i32, k_batches : i32, blockM : i32, blockK : i32, baseK : i32, m_actual : i32, n_actual : i32, k_actual : i32) {
    const a2 = DeQue(A2);
    const b2 = DeQue(B2);
    const k0_actual : i32 = calc_actual_size(k_actual, k_batch, baseK);
    const mmad_params = create_mmad_params(m_actual, n_actual, k0_actual, false);
    mmad_params.isBias = block_k != 0 || k_batch != 0;
    Mmad(co1, a2, b2, mmad_params);
    PipeBarrier(PIPE_M);
    if block_k == num_blocks_k - 1 && k_batch == k_batches - 1 {
        EnQue(CO1, co1);
    }
    FreeTensor(A2, a2);
    FreeTensor(B2, b2);
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def CopyCO12GM(c : GlobalTensor<f32>, block_i : i32, block_j : i32, blockM : i32, blockN : i32, matrix_n : i32, m_actual : i32, n_actual : i32) {
    const co1 = DeQue(CO1);
    Fixpipe(c[block_i * blockM * matrix_n + block_j * blockN], co1, create_fixpipe_params(n_actual, m_actual, round_up_16(m_actual), matrix_n));
    FreeTensor(CO1, co1);
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def get_swizzled_idx(linear_idx : i32, swizzl_count : i32, m_total : i32, n_total : i32) -> SwizzledIdx {
    mut remaining_idx : i32 = linear_idx;
    const num_col_groups = ceil_div(n_total, swizzl_count);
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
    const blockM : i32 = 128;
    const blockK : i32 = 256;
    const blockN : i32 = 256;
    const baseK : i32 = blockK / 4;
    const num_blocks_k = ceil_div(matrix_k, blockK);
    const total_blocks_m = ceil_div(matrix_m, blockM);
    const total_blocks_n = ceil_div(matrix_n, blockN);
    const total_blocks = total_blocks_m * total_blocks_n;
    // 每个核心处理的基础block数量;
    const blocks_per_core = total_blocks / 20;
    // 剩余的blocks数量（需要由前几个核心额外处理）;
    const remainder_blocks = total_blocks % 20;
    const current_core : i32 = GetBlockIdx();
    mut total_blocks_one_core : i32 = blocks_per_core;
    // 当前核心实际需要处理的block数量;
    if current_core < remainder_blocks {
        total_blocks_one_core = blocks_per_core + 1;
    }
    const swizzl_count : i32 = 1;
    // A1队列预取第一个block的第一个数据块;
    if total_blocks_one_core > 0 && num_blocks_k > 0 {
        const first_global_block_idx : i32 = 0 * 20 + current_core;
        const first_swizzled : SwizzledIdx = get_swizzled_idx(first_global_block_idx, swizzl_count, total_blocks_m, total_blocks_n);
        const first_block_i : i32 = first_swizzled.m_idx;
        const first_block_j : i32 = first_swizzled.n_idx;
        const first_m_actual : i32 = calc_actual_size(matrix_m, first_block_i, blockM);
        const first_k_actual : i32 = calc_actual_size(matrix_k, 0, blockK);
        const first_n_actual : i32 = calc_actual_size(matrix_n, first_block_j, blockN);
        CopyGM2A1(a, first_block_i, first_block_j, 0, matrix_k, blockM, blockK, first_m_actual, first_k_actual);
        CopyGM2B1(b, first_block_i, first_block_j, 0, matrix_n, blockK, blockN, first_k_actual, first_n_actual);
    }
    for local_block_idx in total_blocks_one_core {
        const global_block_idx = local_block_idx * 20 + current_core;
        // 边界检查：确保不会超出总的block范围;
        if global_block_idx >= total_blocks {

        }
        const swizzled = get_swizzled_idx(global_block_idx, swizzl_count, total_blocks_m, total_blocks_n);
        const block_i : i32 = swizzled.m_idx;
        const block_j : i32 = swizzled.n_idx;
        mut m_actual : i32 = calc_actual_size(matrix_m, block_i, blockM);
        mut n_actual : i32 = calc_actual_size(matrix_n, block_j, blockN);
        const cLocalTensor = AllocTensor(CO1, blockM * blockN);
        EnQue(CO1, cLocalTensor);
        const co1 = DeQue(CO1);
        for block_k in num_blocks_k {
            const k_actual : i32 = calc_actual_size(matrix_k, block_k, blockK);
            // 如果当前是最后一个k且还有下一个block，预取下一个block的第一个k;
            const should_prefetch_next_k = block_k + 1 < num_blocks_k;
            const should_prefetch_next_block = block_k == num_blocks_k - 1 && local_block_idx + 1 < total_blocks_one_core;
            if should_prefetch_next_k {
                const k_actual_next : i32 = calc_actual_size(matrix_k, block_k + 1, blockK);
                CopyGM2A1(a, block_i, block_j, block_k + 1, matrix_k, blockM, blockK, m_actual, k_actual_next);
                CopyGM2B1(b, block_i, block_j, block_k + 1, matrix_n, blockK, blockN, k_actual_next, n_actual);
            } else {
                if should_prefetch_next_block {
                    const next_global_block_idx : i32 = (local_block_idx + 1) * 20 + current_core;
                    const next_swizzled : SwizzledIdx = get_swizzled_idx(next_global_block_idx, swizzl_count, total_blocks_m, total_blocks_n);
                    const next_block_i : i32 = next_swizzled.m_idx;
                    const next_block_j : i32 = next_swizzled.n_idx;
                    const next_m_actual : i32 = calc_actual_size(matrix_m, next_block_i, blockM);
                    const next_k_actual : i32 = calc_actual_size(matrix_k, 0, blockK);
                    const next_n_actual : i32 = calc_actual_size(matrix_n, next_block_j, blockN);
                    CopyGM2A1(a, next_block_i, next_block_j, 0, matrix_k, blockM, blockK, next_m_actual, next_k_actual);
                    CopyGM2B1(b, next_block_i, next_block_j, 0, matrix_n, blockK, blockN, next_k_actual, next_n_actual);
                }
            }
            const a1 = DeQue(A1);
            const b1 = DeQue(B1);
            const k_batches = ceil_div(k_actual, baseK);
            for k_batch in k_batches {
                const m_round : i32 = round_up_16(m_actual);
                const n_round : i32 = round_up_16(n_actual);
                const k_round : i32 = round_up_16(k_actual);
                const k0_round : i32 = calc_actual_size(k_round, k_batch, baseK);
                CopyA12A2(a1, block_i, block_j, block_k, k_batch, k_batches, blockM, baseK, m_round, k0_round);
                CopyB12B2(b1, block_i, block_j, block_k, k_batch, k_batches, blockN, baseK, n_round, k0_round, k_round);
                ComputeMmad(co1, block_i, block_j, block_k, num_blocks_k, k_batch, k_batches, blockM, blockK, baseK, m_actual, n_actual, k_actual);
            }
        }
        CopyCO12GM(c, block_i, block_j, blockM, blockN, matrix_n, m_actual, n_actual);
    }
}

struct SwizzledIdx {
    m_idx: i32;
    n_idx: i32;
}

def square_matrix_multiplication_custom(a : GlobalTensor<f16>, b : GlobalTensor<f16>, c : GlobalTensor<f32>) {
    KERNEL_TASK_TYPE_DEFAULT();
    const blockIdx : i32 = GetBlockIdx();
    if blockIdx < 20 {
        gemm_partial(a, b, c, 2048, 2048, 2560);
    }
}
'''
