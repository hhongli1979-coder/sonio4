"""
测试Algorithm Designer Agent的示例
"""

import asyncio
import logging
from ai_kernel_generator.core.agent.algorithm_designer import AlgorithmDesigner

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


async def test_histogram_design():
    """测试直方图算子的算法设计"""
    
    # 任务描述
    task_desc = """
实现一个直方图统计算子，功能如下：

输入：
- indices_1: [65528, 6] int64，稠密，随机索引(0-95)，大小约3MB
- num_experts_1: 标量整数96

输出：
- histogram: [96] int32，每个专家出现的次数

计算逻辑：
统计indices_1中每个值（0-95）出现的次数，返回长度为96的直方图。
等价于：torch.bincount(indices_1.flatten(), minlength=96)
"""
    
    from ai_kernel_generator.config.config_validator import load_config
    from ai_kernel_generator import get_project_root
    from pathlib import Path
    
    # 简单配置
    config = load_config(config_path = str(Path(get_project_root()) / "config" / "vllm_triton_evolve_config.yaml"))
    
    # 创建Algorithm Designer Agent
    designer = AlgorithmDesigner(
        op_name="histogram",
        task_desc=task_desc,
        hardware="Ascend910B4",
        dsl="triton",
        config=config
    )
    
    # 执行算法设计
    try:
        solutions = await designer.run()
        
        # 打印结果
        logger.info(f"\n{'='*80}")
        logger.info(f"Generated {len(solutions)} algorithm solutions:")
        logger.info(f"{'='*80}\n")
        
        for i, solution in enumerate(solutions, 1):
            logger.info(f"\n{'='*80}")
            logger.info(f"Solution {i}: {solution['name']}")
            logger.info(f"{'='*80}")
            logger.info(f"\nCore Idea: {solution['core_idea']}")
            logger.info(f"\nComplexity: {solution['complexity']}")
            
            logger.info(f"\nAlgorithm Description:")
            for step in solution['algorithm_description']:
                logger.info(f"  - {step}")
            
            logger.info(f"\nPseudocode:")
            logger.info(solution['pseudocode'])
            logger.info(f"\n{'='*80}\n")
        
        return solutions
        
    except Exception as e:
        logger.error(f"Failed to design algorithms: {e}")
        raise


async def test_scatter_reduction_design():
    """测试复杂scatter-reduction算子的算法设计"""
    
    task_desc = """
实现一个复杂的scatter-reduction算子，功能如下：

输入：
- logits_1: [65528, 96] float32，稠密，随机数据，大小约24MB
- indices_1: [65528, 6] int64，稠密，随机索引(0-95)，大小约3MB
- cal_weights_1: [96] float32，稠密，随机权重，大小0.4KB
- num_experts_1: 标量整数96
- expert_groups_num_1: 标量整数16

输出：
- sum_2: [16] float32，大小0.06KB

计算逻辑：
1. 统计indices_1中每个专家（0-95）出现的次数 → histogram[96]
2. 计算平均频率：mean_freq = histogram / 65528
3. 加权：weighted = mean_freq * cal_weights_1
4. 分组求和：将96个专家分成16组，每组6个专家，组内求和
"""
    
    from ai_kernel_generator.config.config_validator import load_config
    from ai_kernel_generator import get_project_root
    from pathlib import Path
    
    # 简单配置
    config = load_config(config_path = str(Path(get_project_root()) / "config" / "vllm_triton_evolve_config.yaml"))
    
    
    designer = AlgorithmDesigner(
        op_name="scatter_reduction",
        task_desc=task_desc,
        hardware="Ascend910B4",
        dsl="triton",
        config=config
    )
    
    try:
        solutions = await designer.run()
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Generated {len(solutions)} algorithm solutions for scatter-reduction:")
        logger.info(f"{'='*80}\n")
        
        for i, solution in enumerate(solutions, 1):
            logger.info(f"\nSolution {i}: {solution['name']} (Complexity: {solution['complexity']})")
            logger.info(f"Core Idea: {solution['core_idea']}")
        
        return solutions
        
    except Exception as e:
        logger.error(f"Failed to design algorithms: {e}")
        raise


async def main():
    """主函数"""
    logger.info("Testing Algorithm Designer Agent...")
    
    # 测试1：简单的直方图算子
    logger.info("\n" + "="*80)
    logger.info("Test 1: Histogram Operator")
    logger.info("="*80)
    histogram_solutions = await test_histogram_design()
    
    # # 测试2：复杂的scatter-reduction算子
    # logger.info("\n" + "="*80)
    # logger.info("Test 2: Scatter-Reduction Operator")
    # logger.info("="*80)
    # scatter_solutions = await test_scatter_reduction_design()
    
    # logger.info("\n" + "="*80)
    # logger.info("All tests completed!")
    # logger.info(f"Histogram: {len(histogram_solutions)} solutions")
    # logger.info(f"Scatter-Reduction: {len(scatter_solutions)} solutions")
    # logger.info("="*80)


if __name__ == "__main__":
    asyncio.run(main())

