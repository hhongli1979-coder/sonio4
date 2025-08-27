"""验证调试辅助模块

提供用于分析验证失败原因的工具函数
"""
import numpy as np
import os
import json
from typing import Union, Tuple, Dict, Any


def analyze_verification_failure(framework_out_flatten: np.ndarray, 
                               impl_out_flatten: np.ndarray, 
                               limit: float,
                               data_type: Any,
                               op_name: str = "unknown") -> Dict[str, Any]:
    """分析验证失败的详细原因
    
    Args:
        framework_out_flatten: 框架实现的输出（展平后）
        impl_out_flatten: 具体实现的输出（展平后）
        limit: 误差容忍度
        data_type: 数据类型
        op_name: 操作名称
        
    Returns:
        包含分析结果的字典
    """
    analysis = {
        "op_name": op_name,
        "data_type": str(data_type),
        "limit": limit,
        "total_elements": len(framework_out_flatten),
    }
    
    # 基本统计
    analysis["framework_stats"] = {
        "min": float(np.min(framework_out_flatten)),
        "max": float(np.max(framework_out_flatten)),
        "mean": float(np.mean(framework_out_flatten)),
        "std": float(np.std(framework_out_flatten)),
        "zeros": int(np.sum(framework_out_flatten == 0)),
        "nans": int(np.sum(np.isnan(framework_out_flatten))),
        "infs": int(np.sum(np.isinf(framework_out_flatten)))
    }
    
    analysis["impl_stats"] = {
        "min": float(np.min(impl_out_flatten)),
        "max": float(np.max(impl_out_flatten)),
        "mean": float(np.mean(impl_out_flatten)),
        "std": float(np.std(impl_out_flatten)),
        "zeros": int(np.sum(impl_out_flatten == 0)),
        "nans": int(np.sum(np.isnan(impl_out_flatten))),
        "infs": int(np.sum(np.isinf(impl_out_flatten)))
    }
    
    # 计算绝对误差和相对误差
    abs_diff = np.abs(framework_out_flatten - impl_out_flatten)
    
    # 安全的相对误差计算
    # 关键修复：确保数组类型为float以支持inf值
    rel_diff = np.zeros_like(abs_diff, dtype=np.float64)
    non_zero_mask = impl_out_flatten != 0
    if np.any(non_zero_mask):
        rel_diff[non_zero_mask] = abs_diff[non_zero_mask] / np.abs(impl_out_flatten[non_zero_mask])
    
    # 对于impl为0的情况，检查framework是否也接近0
    zero_mask = impl_out_flatten == 0
    if np.any(zero_mask):
        # 如果impl为0，framework应该也很小
        framework_at_zero = framework_out_flatten[zero_mask]
        # 使用绝对误差阈值
        abs_threshold = 1e-6 if data_type in ['float16', np.float16] else 1e-8
        rel_diff[zero_mask] = np.where(np.abs(framework_at_zero) > abs_threshold, 
                                       np.inf,  # 现在可以正确存储inf
                                       0)       # 认为是正确的
    
    # 错误统计
    err_mask = rel_diff > limit
    err_cnt = int(np.sum(err_mask))
    limit_cnt = int(len(framework_out_flatten) * limit)
    
    analysis["error_stats"] = {
        "err_cnt": err_cnt,
        "limit_cnt": limit_cnt,
        "error_rate": float(err_cnt / len(framework_out_flatten)),
        "passed": err_cnt <= limit_cnt
    }
    
    # 误差分布
    analysis["diff_stats"] = {
        "abs_diff_max": float(np.max(abs_diff)),
        "abs_diff_mean": float(np.mean(abs_diff)),
        "rel_diff_max": float(np.max(rel_diff[np.isfinite(rel_diff)])) if np.any(np.isfinite(rel_diff)) else float('inf'),
        "rel_diff_mean": float(np.mean(rel_diff[np.isfinite(rel_diff)])) if np.any(np.isfinite(rel_diff)) else float('inf'),
    }
    
    # 找出最大误差的位置
    if err_cnt > 0:
        worst_indices = np.argsort(rel_diff)[-min(10, err_cnt):][::-1]
        worst_errors = []
        for idx in worst_indices:
            if err_mask[idx]:
                worst_errors.append({
                    "index": int(idx),
                    "framework_value": float(framework_out_flatten[idx]),
                    "impl_value": float(impl_out_flatten[idx]),
                    "abs_diff": float(abs_diff[idx]),
                    "rel_diff": float(rel_diff[idx]) if np.isfinite(rel_diff[idx]) else "inf"
                })
        analysis["worst_errors"] = worst_errors
    
    # 特殊情况分析
    special_cases = []
    
    # 检查是否所有实现输出都是0
    if analysis["impl_stats"]["zeros"] == len(impl_out_flatten):
        special_cases.append("所有实现输出都是0，可能实现有问题")
    
    # 检查是否框架和实现的输出范围差异很大
    if (analysis["framework_stats"]["max"] > 0 and 
        analysis["impl_stats"]["max"] == 0):
        special_cases.append("框架有非零输出但实现输出全为0")
    
    # 检查NaN和Inf
    if analysis["impl_stats"]["nans"] > 0:
        special_cases.append(f"实现输出包含{analysis['impl_stats']['nans']}个NaN")
    if analysis["impl_stats"]["infs"] > 0:
        special_cases.append(f"实现输出包含{analysis['impl_stats']['infs']}个Inf")
    
    analysis["special_cases"] = special_cases
    
    # 添加头部和尾部元素的详细对比
    head_count = min(20, len(framework_out_flatten))
    tail_count = min(20, len(framework_out_flatten))
    
    element_comparison = {
        "head_count": head_count,
        "tail_count": tail_count,
        "head": [],
        "tail": []
    }
    
    # 头部对比
    for i in range(head_count):
        framework_val = float(framework_out_flatten[i])
        impl_val = float(impl_out_flatten[i])
        diff = abs(framework_val - impl_val)
        is_error = rel_diff[i] > limit if i < len(rel_diff) else False
        
        element_comparison["head"].append({
            "index": i,
            "framework": framework_val,
            "impl": impl_val,
            "diff": diff,
            "is_error": bool(is_error)  # 转换为Python标准bool类型
        })
    
    # 尾部对比
    start_idx = len(framework_out_flatten) - tail_count
    for i in range(tail_count):
        idx = start_idx + i
        framework_val = float(framework_out_flatten[idx])
        impl_val = float(impl_out_flatten[idx])
        diff = abs(framework_val - impl_val)
        is_error = rel_diff[idx] > limit if idx < len(rel_diff) else False
        
        element_comparison["tail"].append({
            "index": idx,
            "framework": framework_val,
            "impl": impl_val,
            "diff": diff,
            "is_error": bool(is_error)  # 转换为Python标准bool类型
        })
    
    analysis["element_comparison"] = element_comparison
    
    # 保存详细数据供进一步分析
    debug_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_data")
    os.makedirs(debug_dir, exist_ok=True)
    
    # 保存分析结果
    with open(os.path.join(debug_dir, f"{op_name}_analysis.json"), "w") as f:
        json.dump(analysis, f, indent=2)
    
    # 保存前100个元素用于详细检查
    np.save(os.path.join(debug_dir, f"{op_name}_framework_sample.npy"), 
            framework_out_flatten[:100])
    np.save(os.path.join(debug_dir, f"{op_name}_impl_sample.npy"), 
            impl_out_flatten[:100])
    
    return analysis


def print_analysis_report(analysis: Dict[str, Any]):
    """打印分析报告"""
    print("\n" + "="*60)
    print(f"验证失败分析报告 - {analysis['op_name']}")
    print("="*60)
    
    print(f"\n基本信息:")
    print(f"  数据类型: {analysis['data_type']}")
    print(f"  误差限制: {analysis['limit']}")
    print(f"  总元素数: {analysis['total_elements']}")
    
    print(f"\n框架输出统计:")
    stats = analysis['framework_stats']
    print(f"  范围: [{stats['min']:.6f}, {stats['max']:.6f}]")
    print(f"  均值: {stats['mean']:.6f}, 标准差: {stats['std']:.6f}")
    print(f"  零值个数: {stats['zeros']} ({stats['zeros']/analysis['total_elements']*100:.1f}%)")
    
    print(f"\n实现输出统计:")
    stats = analysis['impl_stats']
    print(f"  范围: [{stats['min']:.6f}, {stats['max']:.6f}]")
    print(f"  均值: {stats['mean']:.6f}, 标准差: {stats['std']:.6f}")
    print(f"  零值个数: {stats['zeros']} ({stats['zeros']/analysis['total_elements']*100:.1f}%)")
    
    print(f"\n误差统计:")
    err_stats = analysis['error_stats']
    print(f"  错误数: {err_stats['err_cnt']} / {err_stats['limit_cnt']} (允许)")
    print(f"  错误率: {err_stats['error_rate']*100:.2f}%")
    print(f"  验证结果: {'通过' if err_stats['passed'] else '失败'}")
    
    if analysis.get('special_cases'):
        print(f"\n特殊情况:")
        for case in analysis['special_cases']:
            print(f"  - {case}")
    
    if analysis.get('worst_errors'):
        print(f"\n最大误差样本:")
        for i, err in enumerate(analysis['worst_errors'][:5]):
            print(f"  {i+1}. 索引{err['index']}: "
                  f"框架={err['framework_value']:.6f}, "
                  f"实现={err['impl_value']:.6f}, "
                  f"相对误差={err['rel_diff']}")
    
    # 添加头部和尾部的详细对比
    if 'element_comparison' in analysis:
        comp = analysis['element_comparison']
        print(f"\n元素值对比:")
        print(f"头部 (前{comp['head_count']}个元素):")
        print("  索引  |   框架输出   |   实现输出   |     差值     | 状态")
        print("  " + "-" * 56)
        for item in comp['head']:
            status = "❌" if item['is_error'] else "✓"
            print(f"  {item['index']:5d} | {item['framework']:12.6f} | {item['impl']:12.6f} | {item['diff']:12.6e} | {status}")
        
        print(f"\n尾部 (后{comp['tail_count']}个元素):")
        print("  索引  |   框架输出   |   实现输出   |     差值     | 状态")
        print("  " + "-" * 56)
        for item in comp['tail']:
            status = "❌" if item['is_error'] else "✓"
            print(f"  {item['index']:5d} | {item['framework']:12.6f} | {item['impl']:12.6f} | {item['diff']:12.6e} | {status}")
    
    print("="*60)


def compare_with_debug(framework_out_flatten: np.ndarray, 
                      impl_out_flatten: np.ndarray, 
                      limit: float,
                      data_type: Any,
                      op_name: str = "unknown") -> None:
    """带调试信息的比较函数
    
    这个函数可以替代原始的compare函数，提供更详细的错误信息
    """
    # 执行分析
    analysis = analyze_verification_failure(
        framework_out_flatten, impl_out_flatten, limit, data_type, op_name
    )
    
    # 打印分析报告
    print_analysis_report(analysis)
    
    # 保存原始数据
    np.save('golden.npy', framework_out_flatten)
    np.save('output.npy', impl_out_flatten)
    
    # 如果验证失败，抛出带详细信息的异常
    if not analysis['error_stats']['passed']:
        err_cnt = analysis['error_stats']['err_cnt']
        limit_cnt = analysis['error_stats']['limit_cnt']
        
        # 构建详细错误消息
        error_msg = f"验证失败: err_cnt = {err_cnt} / {limit_cnt}，输出不一致（dtype={data_type}, limit={limit}）"
        
        if analysis['special_cases']:
            error_msg += f"\n特殊情况: {'; '.join(analysis['special_cases'])}"
        
        raise AssertionError(error_msg)