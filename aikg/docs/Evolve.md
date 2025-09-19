# AI Kernel Generator 进化脚本使用说明

## 概述

AI Kernel Generator 提供了三个文件，用于自动生成和优化算子：

1. **`evolve.py`** - 核心进化算法实现
2. **`single_evolve_runner.py`** - 单任务进化执行器
3. **`run_batch_evolve.py`** - 批量任务进化执行器

相关配置见**`evolve_config.yaml`**配置文件

## 功能说明

### 1. evolve.py - 核心进化算法

evolve.py 文件实现了基于遗传算法的算子进化生成系统，通过分布式岛屿模型保持种群多样性，利用精英保留机制确保优秀个体不丢失，通过迁移机制实现岛屿间信息共享，结合分层采样机制确保进化过程的多样性和创新性，显著提升算子生成成功率和质量。

**主要流程**

1. **初始化**
   - 创建存储目录
   - 配置岛屿模型（可选）
   - 加载meta-prompts

2. **进化循环**
   每轮执行：
   - **迁移**: 岛屿间交换精英个体（如启用）
   - **灵感采样**: 选择父代，并在其所在岛屿采样历史实现
   - **任务执行**: 并行生成和测试多个实现
   - **结果处理**: 收集成功实现，生成sketch描述
   - **精英管理**: 更新精英库，保存最佳实现

3. **最终处理**
   - 排序所有最佳实现
   - 计算统计信息
   - 返回进化结果

**初始化参数**:
| 参数名称 | 类型/必选 | 参数说明 |
|---------|---------|---------|
| op_name | str (必选) | 算子名称 |
| task_desc | str (必选) | 任务描述 |
| dsl | str (必选) | DSL类型："triton"、"swft"等 |
| framework | str (必选) | 前端框架："mindspore"、"torch"、"numpy"等 |
| backend | str (必选) | 后端类型："ascend"、"cuda"等 |
| arch | str (必选) | 硬件架构："a100"、"ascend910b4"等 |
| max_rounds | int (必选) | 最大进化轮数 |
| parallel_num | int (必选) | 每轮并行任务数 |
| num_islands | int (必选) | 岛屿数量 |
| migration_interval | int (必选) | 迁移间隔 |
| elite_size | int (必选) | 精英保留数量 |
| parent_selection_prob | float (必选) | 父代选择概率 |
| device_list | List[int] (必选) | 设备列表 |

#### 岛屿模型

岛屿模型是一种分布式进化算法，将进化种群分成多个独立的"岛屿"，每个岛屿独立进化，同时通过迁移机制实现岛屿间的信息互通。通过保持种群多样性、探索不同解空间区域、提供系统鲁棒性，提升算子生成的成功率和质量。

**配置示例**
```yaml
# 在配置文件中启用岛屿模型
island:
  num_islands: 3              # 创建3个岛屿
  migration_interval: 2       # 每2轮进行一次迁移
```

#### 精英保留与父代选择机制

精英保留与父代选择机制为后续轮次提供高质量的父代选择。通过按性能排序维护固定大小的精英池，结合岛屿内选择和精英池选择的概率控制，避免过度依赖单一来源，增加实现的多样性，确保进化过程的稳定性和有效性。

**配置示例**
```yaml
island:
  elite_size: 5              # 设置精英池大小
  parent_selection_prob: 0.7  # 70%概率在当前岛屿选择，30%概率在精英池选择
```

#### 分层采样机制

分层采样机制从当前岛屿的历史实现中智能选择inspiration，为每轮进化提供多样化的参考样本。通过将实现按性能分为好、中、差三个层级，从不同层级采样避免只选择最优个体，结合重复避免机制排除当前轮次已生成的实现，确保进化过程的多样性和创新性。


### 2. single_evolve_runner.py - 单任务执行器

single_evolve_runner.py 是单任务进化执行器，用于执行单个算子的进化生成任务。支持配置文件和命令行参数两种配置方式，提供详细的执行日志和结果统计，是测试和调试单个算子的理想工具。

**使用方法**:
```bash
# 使用默认配置
python single_evolve_runner.py

# 使用指定配置文件
python single_evolve_runner.py evolve_config.yaml
```

### 3. run_batch_evolve.py - 批量执行器

run_batch_evolve.py 是批量任务进化执行器，用于批量执行多个算子的进化生成任务。支持并行执行和动态设备分配，提供详细的执行统计和报告生成，是生产环境中大规模算子生成的高效工具。

**使用方法**:
```bash
# 使用默认配置
python run_batch_evolve.py

# 使用指定配置文件
python run_batch_evolve.py evolve_config.yaml
```
