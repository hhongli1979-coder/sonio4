Conceptual_Framework_for_Tiling = """
您需要思考如何将数据合理地划分为块，并高效地在GPU的SRAM（共享内存）和HBM（全局内存）之间移动这些数据块。优化内存访问是性能优化的关键。
提升数据局部性 (Data Locality)：尽量让每个程序实例（一个内核的一次启动）处理的数据在内存中是连续的。这可以最大化内存访问的合并（Coalescing），减少内存访问延迟。
数据类型与对齐：确保数据指针是内存对齐的，这对于向量化加载至关重要。
"""

Operator_Fusion = "将多个连续的、逐元素（Element-wise）的操作（如乘法、加法、激活函数等）合并到同一个计算核心中。数据一旦被从全局内存加载到寄存器（Registers），就在寄存器上完成所有计算，最后才将最终结果写回全局内存。这可以极大地减少因读写中间结果而造成的带宽瓶颈和延迟。"

Controlling_Computational_Granularity = "将整个计算任务划分为若干独立的块（Block），每个块由一组线程协同完成。我们需要找到最优的块大小（Block Size），以在并行度（Parallelism）和资源利用率（Resource Utilization）之间取得平衡。太小的块可能导致GPU硬件资源利用不足，而太大的块可能因寄存器或共享内存溢出而无法启动。"

Implementing_Efficient_Fusion = "你应该将所有能合并的逐元素操作都放在load和store之间, 以减少全局内存的读写次数，提高性能。"

triton_meta_prompts: list[str] = [
    Conceptual_Framework_for_Tiling,
    Operator_Fusion,
    Controlling_Computational_Granularity,
    Implementing_Efficient_Fusion,
]
