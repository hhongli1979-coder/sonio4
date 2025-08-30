# 错误分析报告

生成时间: 2025-08-27 09:33:45

## 图例
❌=Verifi | 🔧=Compil | 💥=Kernel | ⚠️=Assert | ❓=Unknow | ✅=成功

## 全部用例总览

按任务编号排序显示所有用例的执行结果。点击错误符号可跳转到对应的错误日志文件。

| 用例 | 0104 | 0122 | 0140 | 0158 | 错误数 | 成功率 | 类别 |
|------|------|------|------|------|--------|--------|------|
| 23_softmax | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Reduce |
| 24_logsoftmax | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Reduce |
| 33_batchnorm | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Norm |
| 34_instancenorm | ✅ | ✅ | [🔧](task_logs_20250827_014037/aikg_kernelbench_34_instancenorm/Itask_03_S02_aikg_kernelbench_34_instancenorm_verifier_error_log.txt) | ✅ | 1 | 75% | Norm |
| 35_groupnorm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Norm |
| 36_rmsnorm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Norm |
| 37_frobeniusnorm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Norm |
| 38_l1norm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Norm |
| 39_l2norm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Norm |
| 40_layernorm | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Norm |
| 41_max_pooling_1d | [🔧](task_logs_20250827_010433/aikg_kernelbench_41_max_pooling_1d/Itask_10_S02_aikg_kernelbench_41_max_pooling_1d_verifier_error_log.txt) | ✅ | ✅ | [⚠️](task_logs_20250827_015845/aikg_kernelbench_41_max_pooling_1d/Itask_10_S02_aikg_kernelbench_41_max_pooling_1d_verifier_error_log.txt) | 2 | 50% | Pooling |
| 42_max_pooling_2d | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Pooling |
| 43_Max_Pooling_3D | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Pooling |
| 44_average_pooling_1d | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Pooling |
| 45_average_pooling_2d | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Pooling |
| 46_average_pooling_3d | ✅ | ✅ | ✅ | [⚠️](task_logs_20250827_015845/aikg_kernelbench_46_average_pooling_3d/Itask_15_S02_aikg_kernelbench_46_average_pooling_3d_verifier_error_log.txt) | 1 | 75% | Pooling |
| 47_sum_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Reduce |
| 48_mean_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Reduce |
| 49_max_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Reduce |
| 50_product_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Reduce |
| 51_argmax_over_a_dimension | ✅ | [🔧](task_logs_20250827_012226/aikg_kernelbench_51_argmax_over_a_dimension/Itask_20_S02_aikg_kernelbench_51_argmax_over_a_dimension_verifier_error_log.txt) | ✅ | [🔧](task_logs_20250827_015845/aikg_kernelbench_51_argmax_over_a_dimension/Itask_20_S02_aikg_kernelbench_51_argmax_over_a_dimension_verifier_error_log.txt) | 2 | 50% | Cumsum |
| 52_argmin_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Cumsum |
| 53_min_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Reduce |
| 88_mingptnewgelu | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Activation |
| 89_cumsum | ✅ | ✅ | ✅ | [💥](task_logs_20250827_015845/aikg_kernelbench_89_cumsum/Itask_24_S02_aikg_kernelbench_89_cumsum_verifier_error_log.txt) | 1 | 75% | Cumsum |
| 90_cumprod | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Cumsum |
| 91_cumsum_reverse | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Cumsum |
| 92_cumsum_exclusive | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Cumsum |
| 93_masked_cumsum | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Cumsum |
| 94_mseloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Loss |
| 95_crossentropyloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Loss |
| 96_huberloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Loss |
| 97_cosinesimilarityloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Loss |
| 98_kldivloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Loss |
| 99_tripletmarginloss | ✅ | ✅ | [⚠️](task_logs_20250827_014037/aikg_kernelbench_99_tripletmarginloss/Itask_34_S02_aikg_kernelbench_99_tripletmarginloss_verifier_error_log.txt) | ✅ | 1 | 75% | Loss |
| 100_hingeloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% | Loss |

## 分类错误详情

点击错误符号可跳转到对应的错误日志文件。


### Activation
| 用例 | 0104 | 0122 | 0140 | 0158 | 错误数 | 成功率 |
|------|------|------|------|------|--------|--------|
| 88_mingptnewgelu | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| **小计** | **0** | **0** | **0** | **0** | - | - |
| **成功率** | **100%** | **100%** | **100%** | **100%** | - | - |

### Reduce
| 用例 | 0104 | 0122 | 0140 | 0158 | 错误数 | 成功率 |
|------|------|------|------|------|--------|--------|
| 23_softmax | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 24_logsoftmax | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 47_sum_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 48_mean_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 49_max_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 50_product_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 53_min_reduction_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| **小计** | **0** | **0** | **0** | **0** | - | - |
| **成功率** | **100%** | **100%** | **100%** | **100%** | - | - |

### Norm
| 用例 | 0104 | 0122 | 0140 | 0158 | 错误数 | 成功率 |
|------|------|------|------|------|--------|--------|
| 33_batchnorm | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 34_instancenorm | ✅ | ✅ | [🔧](task_logs_20250827_014037/aikg_kernelbench_34_instancenorm/Itask_03_S02_aikg_kernelbench_34_instancenorm_verifier_error_log.txt) | ✅ | 1 | 75% |
| 35_groupnorm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 36_rmsnorm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 37_frobeniusnorm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 38_l1norm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 39_l2norm_ | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 40_layernorm | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| **小计** | **0** | **0** | **1** | **0** | - | - |
| **成功率** | **100%** | **100%** | **88%** | **100%** | - | - |

### Loss
| 用例 | 0104 | 0122 | 0140 | 0158 | 错误数 | 成功率 |
|------|------|------|------|------|--------|--------|
| 100_hingeloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 94_mseloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 95_crossentropyloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 96_huberloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 97_cosinesimilarityloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 98_kldivloss | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 99_tripletmarginloss | ✅ | ✅ | [⚠️](task_logs_20250827_014037/aikg_kernelbench_99_tripletmarginloss/Itask_34_S02_aikg_kernelbench_99_tripletmarginloss_verifier_error_log.txt) | ✅ | 1 | 75% |
| **小计** | **0** | **0** | **1** | **0** | - | - |
| **成功率** | **100%** | **100%** | **86%** | **100%** | - | - |

### Pooling
| 用例 | 0104 | 0122 | 0140 | 0158 | 错误数 | 成功率 |
|------|------|------|------|------|--------|--------|
| 41_max_pooling_1d | [🔧](task_logs_20250827_010433/aikg_kernelbench_41_max_pooling_1d/Itask_10_S02_aikg_kernelbench_41_max_pooling_1d_verifier_error_log.txt) | ✅ | ✅ | [⚠️](task_logs_20250827_015845/aikg_kernelbench_41_max_pooling_1d/Itask_10_S02_aikg_kernelbench_41_max_pooling_1d_verifier_error_log.txt) | 2 | 50% |
| 42_max_pooling_2d | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 43_Max_Pooling_3D | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 44_average_pooling_1d | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 45_average_pooling_2d | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 46_average_pooling_3d | ✅ | ✅ | ✅ | [⚠️](task_logs_20250827_015845/aikg_kernelbench_46_average_pooling_3d/Itask_15_S02_aikg_kernelbench_46_average_pooling_3d_verifier_error_log.txt) | 1 | 75% |
| **小计** | **1** | **0** | **0** | **2** | - | - |
| **成功率** | **83%** | **100%** | **100%** | **67%** | - | - |

### Cumsum
| 用例 | 0104 | 0122 | 0140 | 0158 | 错误数 | 成功率 |
|------|------|------|------|------|--------|--------|
| 51_argmax_over_a_dimension | ✅ | [🔧](task_logs_20250827_012226/aikg_kernelbench_51_argmax_over_a_dimension/Itask_20_S02_aikg_kernelbench_51_argmax_over_a_dimension_verifier_error_log.txt) | ✅ | [🔧](task_logs_20250827_015845/aikg_kernelbench_51_argmax_over_a_dimension/Itask_20_S02_aikg_kernelbench_51_argmax_over_a_dimension_verifier_error_log.txt) | 2 | 50% |
| 52_argmin_over_a_dimension | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 89_cumsum | ✅ | ✅ | ✅ | [💥](task_logs_20250827_015845/aikg_kernelbench_89_cumsum/Itask_24_S02_aikg_kernelbench_89_cumsum_verifier_error_log.txt) | 1 | 75% |
| 90_cumprod | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 91_cumsum_reverse | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 92_cumsum_exclusive | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| 93_masked_cumsum | ✅ | ✅ | ✅ | ✅ | 0 | 100% |
| **小计** | **0** | **1** | **0** | **2** | - | - |
| **成功率** | **100%** | **86%** | **100%** | **71%** | - | - |

## 总体统计
| 执行批次 | 0104 | 0122 | 0140 | 0158 |
|----------|------|------|------|------|
| 总错误数 | 1 | 1 | 2 | 4 |
| 总成功率 | 97% | 97% | 94% | 89% |

## 修复优先级（按类别和失败率排序）

失败率最高的用例应该优先修复。点击错误链接可查看具体的错误日志。


### Activation
| 优先级 | 用例 | 失败次数 | 失败率 | 建议 | 错误链接 |
|--------|------|----------|--------|------|----------|
| 1 | 88_mingptnewgelu | 0/4 | 0% | ✅ 已通过 | - |

### Reduce
| 优先级 | 用例 | 失败次数 | 失败率 | 建议 | 错误链接 |
|--------|------|----------|--------|------|----------|
| 1 | 23_softmax | 0/4 | 0% | ✅ 已通过 | - |
| 2 | 24_logsoftmax | 0/4 | 0% | ✅ 已通过 | - |
| 3 | 47_sum_reduction_over_a_dimension | 0/4 | 0% | ✅ 已通过 | - |
| 4 | 48_mean_reduction_over_a_dimension | 0/4 | 0% | ✅ 已通过 | - |
| 5 | 49_max_reduction_over_a_dimension | 0/4 | 0% | ✅ 已通过 | - |
| 6 | 50_product_reduction_over_a_dimension | 0/4 | 0% | ✅ 已通过 | - |
| 7 | 53_min_reduction_over_a_dimension | 0/4 | 0% | ✅ 已通过 | - |

### Norm
| 优先级 | 用例 | 失败次数 | 失败率 | 建议 | 错误链接 |
|--------|------|----------|--------|------|----------|
| 1 | 34_instancenorm | 1/4 | 25% | 🟢 低 | [0140](task_logs_20250827_014037/aikg_kernelbench_34_instancenorm/Itask_03_S02_aikg_kernelbench_34_instancenorm_verifier_error_log.txt) |
| 2 | 33_batchnorm | 0/4 | 0% | ✅ 已通过 | - |
| 3 | 35_groupnorm_ | 0/4 | 0% | ✅ 已通过 | - |
| 4 | 36_rmsnorm_ | 0/4 | 0% | ✅ 已通过 | - |
| 5 | 37_frobeniusnorm_ | 0/4 | 0% | ✅ 已通过 | - |
| 6 | 38_l1norm_ | 0/4 | 0% | ✅ 已通过 | - |
| 7 | 39_l2norm_ | 0/4 | 0% | ✅ 已通过 | - |
| 8 | 40_layernorm | 0/4 | 0% | ✅ 已通过 | - |

### Loss
| 优先级 | 用例 | 失败次数 | 失败率 | 建议 | 错误链接 |
|--------|------|----------|--------|------|----------|
| 1 | 99_tripletmarginloss | 1/4 | 25% | 🟢 低 | [0140](task_logs_20250827_014037/aikg_kernelbench_99_tripletmarginloss/Itask_34_S02_aikg_kernelbench_99_tripletmarginloss_verifier_error_log.txt) |
| 2 | 100_hingeloss | 0/4 | 0% | ✅ 已通过 | - |
| 3 | 94_mseloss | 0/4 | 0% | ✅ 已通过 | - |
| 4 | 95_crossentropyloss | 0/4 | 0% | ✅ 已通过 | - |
| 5 | 96_huberloss | 0/4 | 0% | ✅ 已通过 | - |
| 6 | 97_cosinesimilarityloss | 0/4 | 0% | ✅ 已通过 | - |
| 7 | 98_kldivloss | 0/4 | 0% | ✅ 已通过 | - |

### Pooling
| 优先级 | 用例 | 失败次数 | 失败率 | 建议 | 错误链接 |
|--------|------|----------|--------|------|----------|
| 1 | 41_max_pooling_1d | 2/4 | 50% | 🟠 高 | [0104](task_logs_20250827_010433/aikg_kernelbench_41_max_pooling_1d/Itask_10_S02_aikg_kernelbench_41_max_pooling_1d_verifier_error_log.txt) [0158](task_logs_20250827_015845/aikg_kernelbench_41_max_pooling_1d/Itask_10_S02_aikg_kernelbench_41_max_pooling_1d_verifier_error_log.txt) |
| 2 | 46_average_pooling_3d | 1/4 | 25% | 🟢 低 | [0158](task_logs_20250827_015845/aikg_kernelbench_46_average_pooling_3d/Itask_15_S02_aikg_kernelbench_46_average_pooling_3d_verifier_error_log.txt) |
| 3 | 42_max_pooling_2d | 0/4 | 0% | ✅ 已通过 | - |
| 4 | 43_Max_Pooling_3D | 0/4 | 0% | ✅ 已通过 | - |
| 5 | 44_average_pooling_1d | 0/4 | 0% | ✅ 已通过 | - |
| 6 | 45_average_pooling_2d | 0/4 | 0% | ✅ 已通过 | - |

### Cumsum
| 优先级 | 用例 | 失败次数 | 失败率 | 建议 | 错误链接 |
|--------|------|----------|--------|------|----------|
| 1 | 51_argmax_over_a_dimension | 2/4 | 50% | 🟠 高 | [0122](task_logs_20250827_012226/aikg_kernelbench_51_argmax_over_a_dimension/Itask_20_S02_aikg_kernelbench_51_argmax_over_a_dimension_verifier_error_log.txt) [0158](task_logs_20250827_015845/aikg_kernelbench_51_argmax_over_a_dimension/Itask_20_S02_aikg_kernelbench_51_argmax_over_a_dimension_verifier_error_log.txt) |
| 2 | 89_cumsum | 1/4 | 25% | 🟢 低 | [0158](task_logs_20250827_015845/aikg_kernelbench_89_cumsum/Itask_24_S02_aikg_kernelbench_89_cumsum_verifier_error_log.txt) |
| 3 | 52_argmin_over_a_dimension | 0/4 | 0% | ✅ 已通过 | - |
| 4 | 90_cumprod | 0/4 | 0% | ✅ 已通过 | - |
| 5 | 91_cumsum_reverse | 0/4 | 0% | ✅ 已通过 | - |
| 6 | 92_cumsum_exclusive | 0/4 | 0% | ✅ 已通过 | - |
| 7 | 93_masked_cumsum | 0/4 | 0% | ✅ 已通过 | - |