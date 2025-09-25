import numpy as np


KERNEL='''
def aikg_kernelbench_37_frobeniusnorm_custom(x: GlobalTensor<f32>, z: GlobalTensor<f32>) {
    const B: i32 = 16;
    const C: i32 = 64;
    const H: i32 = 16;
    const W: i32 = 16;
    const TOTAL_ELEMENTS: i32 = B * C * H * W;  // 262144
    const TILE_LEN: i32 = 128;
    const NUM_TILES: i32 = TOTAL_ELEMENTS / TILE_LEN;  // 2048
    
    const blockIdx: i32 = GetBlockIdx();
    const USED_CORES: i32 = 1;  // 单核处理全局reduce
    
    if blockIdx < USED_CORES {
        mut sum_sq: f32 = 0.0;  // 累加平方和
        
        // 定义ReduceSum所需的work tensor，大小32字节（8个f32）
        const work_tensor: LocalTensor(VECCALC, f32, 8) = LocalTensor(VECCALC, f32, 8);
        // 定义ReduceSum的输出，存储每个块的求和结果
        const reduce_dst: LocalTensor(VECCALC, f32, 1) = LocalTensor(VECCALC, f32, 1);
        
        // 第一遍循环：计算全局平方和
        for tile_idx in 0..NUM_TILES by 1 {
            const offset: i32 = tile_idx * TILE_LEN;
            const x_tile: LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1) = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
            const sq_tile: LocalTensor(VECCALC, f32, TILE_LEN) = LocalTensor(VECCALC, f32, TILE_LEN);
            
            Mul(sq_tile, x_tile, x_tile, TILE_LEN);  // 计算平方
            ReduceSum(reduce_dst, sq_tile, work_tensor, TILE_LEN);  // 对块内元素求和
            const tile_sum: f32 = reduce_dst[0];  // 获取标量结果
            sum_sq = sum_sq + tile_sum;  // 累加到全局和
        }
        
        const norm: f32 = sqrt(sum_sq);  // 计算范数
        
        // 第二遍循环：执行除法
        for tile_idx in 0..NUM_TILES by 1 {
            const offset: i32 = tile_idx * TILE_LEN;
            const x_tile: LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1) = LocalTensor(VECIN, x, TILE_LEN, offset, TILE_LEN, 1);
            const z_tile: LocalTensor(VECOUT, z, TILE_LEN, offset, TILE_LEN, 1) = LocalTensor(VECOUT, z, TILE_LEN, offset, TILE_LEN, 1);
            const norm_vec: LocalTensor(VECCALC, f32, TILE_LEN) = LocalTensor(VECCALC, f32, TILE_LEN);
            
            Duplicate(norm_vec, norm, TILE_LEN);  // 广播范数到向量
            Div(z_tile, x_tile, norm_vec, TILE_LEN);  // 逐元素除法
        }
    }
}
'''
