#!/usr/bin/env python3
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Set
from datetime import datetime
import sys
import argparse

sys.path.append("/home/zwx/air-dev/akg/aikg/examples/air")
from config import BENCHMARK_INDICES_MAP


def parse_error_analysis(task_dir: Path) -> Dict:
    """解析error_analysis.json文件"""
    error_file = task_dir / "error_analysis.json"
    if not error_file.exists():
        return {}

    with open(error_file, "r", encoding="utf-8") as f:
        return json.load(f)


def get_error_log_path(task_dir: Path, task_name: str) -> Path:
    """获取错误日志文件路径"""
    task_subdir = task_dir / task_name
    if task_subdir.exists():
        error_patterns = ["*_verifier_error_log.txt", "*_error_log.txt", "*_error.txt"]
        for pattern in error_patterns:
            files = list(task_subdir.glob(pattern))
            if files:
                return files[0]
    return None


def extract_error_type(error_info: Dict) -> str:
    """从错误信息中提取错误类型"""
    error_type = error_info.get("error_type", "")
    stage = error_info.get("stage", "")
    message = error_info.get("message", "")

    if error_type == "AssertionError":
        if "验证失败" in message or "verify_debug" in error_info.get("location", ""):
            return "VerificationError"
        return "AssertionError"
    elif error_type == "KernelExecutionError":
        return "KernelExecError"
    elif error_type == "AirToCppError":
        return "CompileError"
    elif stage == "UNKNOWN":
        return "UnknownError"
    else:
        return error_type or "UnknownError"


def get_all_task_names(task_dirs: List[Path]) -> Set[str]:
    """获取所有任务名称，包括成功和失败的"""
    all_tasks = set()

    # 从error_analysis.json获取失败的任务
    for task_dir in task_dirs:
        error_analysis = parse_error_analysis(task_dir)
        if error_analysis and "detailed_errors" in error_analysis:
            for error in error_analysis["detailed_errors"]:
                all_tasks.add(error["task_name"])

    # 从BENCHMARK_INDICES_MAP获取所有应该测试的任务
    # 这样可以包含100%通过的任务
    for category, indices in BENCHMARK_INDICES_MAP.items():
        if category == "examples":  # 跳过examples
            continue
        for idx in indices:
            # 构造任务名称，这里需要根据实际的命名规则
            # 暂时只添加已知存在的任务
            task_name = f"aikg_kernelbench_{idx}_"
            # 这里可能需要更复杂的逻辑来确定完整的任务名

    # 从目录结构中查找所有任务
    for task_dir in task_dirs:
        # 查找所有aikg_kernelbench_开头的子目录
        for subdir in task_dir.glob("aikg_kernelbench_*"):
            if subdir.is_dir():
                all_tasks.add(subdir.name)

    return sorted(all_tasks)


def shorten_task_name(task_name: str) -> str:
    """缩短任务名称，移除公共前缀"""
    # 移除 aikg_kernelbench_ 前缀
    if task_name.startswith("aikg_kernelbench_"):
        return task_name.replace("aikg_kernelbench_", "")
    return task_name


def get_task_category(task_name: str) -> str:
    """根据任务名获取类别"""
    if not task_name.startswith("aikg_kernelbench_"):
        return "Unknown"

    parts = task_name.replace("aikg_kernelbench_", "").split("_")
    if parts[0].isdigit():
        task_index = int(parts[0])

        # 根据索引判断类别
        for category, indices in BENCHMARK_INDICES_MAP.items():
            if category == "examples":  # 跳过examples类别
                continue
            if task_index in indices:
                return category.capitalize()

    return "Unknown"


def format_timestamp(dir_name: str) -> str:
    """格式化时间戳为短格式"""
    # task_logs_20250819_040219 -> 0402
    if dir_name.startswith("task_logs_"):
        timestamp = dir_name.replace("task_logs_", "")
        # 20250819_040219 -> 取时分
        parts = timestamp.split("_")
        if len(parts) == 2:
            time_part = parts[1]  # 040219
            return time_part[:4]  # 0402
    return dir_name


def create_overall_table(
    all_tasks: List[str],
    task_paths: List[Path],
    error_type_symbols: Dict,
    base_dir: Path,
) -> List[str]:
    """创建不分类的总表"""
    md_lines = []
    
    md_lines.append("## 全部用例总览")
    md_lines.append("\n按任务编号排序显示所有用例的执行结果。点击错误符号可跳转到对应的错误日志文件。\n")

    # 表头
    header = "| 用例 |"
    separator = "|------|"
    for task_dir in task_paths:
        short_time = format_timestamp(task_dir.name)
        header += f" {short_time} |"
        separator += "------|"
    header += " 错误数 | 成功率 | 类别 |"
    separator += "--------|--------|------|"

    md_lines.append(header)
    md_lines.append(separator)

    # 按任务编号排序
    def get_task_index(task_name: str) -> int:
        if task_name.startswith("aikg_kernelbench_"):
            parts = task_name.replace("aikg_kernelbench_", "").split("_")
            if parts[0].isdigit():
                return int(parts[0])
        return 9999  # 未识别的任务放到最后
    
    sorted_tasks = sorted(all_tasks, key=get_task_index)

    # 表格内容
    for task_name in sorted_tasks:
        short_name = shorten_task_name(task_name)
        category = get_task_category(task_name)
        row = f"| {short_name} |"
        task_error_count = 0

        for task_dir in task_paths:
            error_analysis = parse_error_analysis(task_dir)
            error_found = False

            if error_analysis and "detailed_errors" in error_analysis:
                for error in error_analysis["detailed_errors"]:
                    if error["task_name"] == task_name:
                        error_type = extract_error_type(error)
                        symbol = error_type_symbols.get(error_type, "❓")

                        # 生成日志文件链接
                        log_path = get_error_log_path(task_dir, task_name)
                        if log_path:
                            relative_path = log_path.relative_to(base_dir)
                            row += f" [{symbol}]({relative_path}) |"
                        else:
                            row += f" {symbol} |"

                        error_found = True
                        task_error_count += 1
                        break

            if not error_found:
                row += " ✅ |"

        # 添加任务级别的统计
        task_success_rate = (
            ((len(task_paths) - task_error_count) / len(task_paths) * 100)
            if len(task_paths) > 0
            else 0
        )
        row += f" {task_error_count} | {task_success_rate:.0f}% | {category} |"

        md_lines.append(row)

    return md_lines


def create_category_table(
    category_name: str,
    task_indices: List[int],
    all_tasks: List[str],
    task_paths: List[Path],
    error_type_symbols: Dict,
    base_dir: Path,
) -> tuple:
    """为特定类别创建表格"""
    md_lines = []
    error_counts = {task_dir.name: 0 for task_dir in task_paths}

    # 筛选属于该类别的任务
    category_tasks = []
    for task_name in all_tasks:
        # 从任务名提取索引
        if task_name.startswith("aikg_kernelbench_"):
            parts = task_name.replace("aikg_kernelbench_", "").split("_")
            if parts[0].isdigit():
                task_index = int(parts[0])
                if task_index in task_indices:
                    category_tasks.append(task_name)

    if not category_tasks:
        return md_lines, error_counts

    md_lines.append(f"\n### {category_name}")

    # 表头
    header = "| 用例 |"
    separator = "|------|"
    for task_dir in task_paths:
        short_time = format_timestamp(task_dir.name)
        header += f" {short_time} |"
        separator += "------|"
    header += " 错误数 | 成功率 |"
    separator += "--------|--------|"

    md_lines.append(header)
    md_lines.append(separator)

    # 表格内容
    for task_name in category_tasks:
        short_name = shorten_task_name(task_name)
        row = f"| {short_name} |"
        task_error_count = 0

        for task_dir in task_paths:
            error_analysis = parse_error_analysis(task_dir)
            error_found = False

            if error_analysis and "detailed_errors" in error_analysis:
                for error in error_analysis["detailed_errors"]:
                    if error["task_name"] == task_name:
                        error_type = extract_error_type(error)
                        symbol = error_type_symbols.get(error_type, "❓")

                        # 生成日志文件链接
                        log_path = get_error_log_path(task_dir, task_name)
                        if log_path:
                            relative_path = log_path.relative_to(base_dir)
                            row += f" [{symbol}]({relative_path}) |"
                        else:
                            row += f" {symbol} |"

                        error_found = True
                        error_counts[task_dir.name] += 1
                        task_error_count += 1
                        break

            if not error_found:
                row += " ✅ |"

        # 添加任务级别的统计
        task_success_rate = (
            ((len(task_paths) - task_error_count) / len(task_paths) * 100)
            if len(task_paths) > 0
            else 0
        )
        row += f" {task_error_count} | {task_success_rate:.0f}% |"

        md_lines.append(row)

    # 分类统计行
    total_category_tasks = len(category_tasks)
    category_error_row = f"| **小计** |"
    category_success_row = f"| **成功率** |"

    for task_dir in task_paths:
        category_error_row += f" **{error_counts[task_dir.name]}** |"
        success_rate = (
            (
                (total_category_tasks - error_counts[task_dir.name])
                / total_category_tasks
                * 100
            )
            if total_category_tasks > 0
            else 0
        )
        category_success_row += f" **{success_rate:.0f}%** |"

    category_error_row += " - | - |"
    category_success_row += " - | - |"

    md_lines.append(category_error_row)
    md_lines.append(category_success_row)

    return md_lines, error_counts


def copy_main_logs_to_subdirs(task_dir: Path):
    """将main.log文件拷贝到对应的子目录中"""
    copied_count = 0

    # 查找所有的 aikg_kernelbench_*_main.log 文件
    for main_log in task_dir.glob("aikg_kernelbench_*_main.log"):
        # 从文件名提取任务名称
        # aikg_kernelbench_98_kldivloss_main.log -> aikg_kernelbench_98_kldivloss
        task_name = main_log.stem.replace("_main", "")

        # 对应的子目录
        task_subdir = task_dir / task_name

        if task_subdir.exists() and task_subdir.is_dir():
            # 目标文件路径
            dest_path = task_subdir / "main.log"

            # 只有当目标文件不存在时才拷贝
            if not dest_path.exists():
                try:
                    shutil.copy2(main_log, dest_path)
                    copied_count += 1
                except Exception as e:
                    print(
                        f"  警告：无法拷贝 {main_log.name} 到 {task_subdir.name}: {e}"
                    )

    return copied_count


def create_markdown_report(
    base_dir: Path, task_dirs: List[str], output_file: str = "error_report.md"
):
    """创建Markdown错误报告"""
    task_paths = []

    print(f"找到 {len(task_dirs)} 个任务目录")

    # 处理每个任务目录
    for dir_name in task_dirs:
        dir_path = base_dir / dir_name
        if dir_path.exists():
            task_paths.append(dir_path)

            # 拷贝main.log文件到子目录
            copied = copy_main_logs_to_subdirs(dir_path)
            if copied > 0:
                print(f"  {dir_name}: 拷贝了 {copied} 个main.log文件")

    if not task_paths:
        print("未找到任何任务目录")
        return

    all_tasks = get_all_task_names(task_paths)

    # 创建错误类型映射
    error_type_symbols = {
        "VerificationError": "❌",
        "CompileError": "🔧",
        "KernelExecError": "💥",
        "AssertionError": "⚠️",
        "UnknownError": "❓",
        "": "✅",
    }

    # 生成Markdown内容
    md_lines = []
    md_lines.append("# 错误分析报告")
    md_lines.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # 添加图例（紧凑版）
    md_lines.append("## 图例")
    legend_items = []
    for error_type, symbol in error_type_symbols.items():
        if error_type:
            legend_items.append(f"{symbol}={error_type[:6]}")
        else:
            legend_items.append(f"{symbol}=成功")
    md_lines.append(" | ".join(legend_items))
    md_lines.append("")

    # 添加不分类的总表
    overall_table = create_overall_table(
        all_tasks, task_paths, error_type_symbols, base_dir
    )
    md_lines.extend(overall_table)

    # 按类别创建表格
    md_lines.append("\n## 分类错误详情")
    md_lines.append("\n点击错误符号可跳转到对应的错误日志文件。\n")

    total_error_counts = {task_dir.name: 0 for task_dir in task_paths}

    # 跳过examples类别，处理其他类别
    categories = ["activation", "reduce", "norm", "loss", "pooling", "cumsum"]

    for category in categories:
        if category in BENCHMARK_INDICES_MAP:
            category_lines, category_errors = create_category_table(
                category.capitalize(),
                BENCHMARK_INDICES_MAP[category],
                all_tasks,
                task_paths,
                error_type_symbols,
                base_dir,
            )
            md_lines.extend(category_lines)

            # 累加错误统计
            for task_dir in task_paths:
                total_error_counts[task_dir.name] += category_errors[task_dir.name]

    # 总体统计
    md_lines.append("\n## 总体统计")
    total_tasks = len(all_tasks)

    header = "| 执行批次 |"
    separator = "|----------|"
    for task_dir in task_paths:
        short_time = format_timestamp(task_dir.name)
        header += f" {short_time} |"
        separator += "------|"

    md_lines.append(header)
    md_lines.append(separator)

    # 错误数行
    error_row = "| 总错误数 |"
    for task_dir in task_paths:
        error_row += f" {total_error_counts[task_dir.name]} |"
    md_lines.append(error_row)

    # 成功率行
    success_row = "| 总成功率 |"
    for task_dir in task_paths:
        success_rate = (
            ((total_tasks - total_error_counts[task_dir.name]) / total_tasks * 100)
            if total_tasks > 0
            else 0
        )
        success_row += f" {success_rate:.0f}% |"
    md_lines.append(success_row)

    # 计算每个任务的失败率并排序
    md_lines.append("\n## 修复优先级（按类别和失败率排序）")
    md_lines.append(
        "\n失败率最高的用例应该优先修复。点击错误链接可查看具体的错误日志。\n"
    )

    task_failure_stats = []
    for task_name in all_tasks:
        task_error_count = 0
        error_links = []

        # 收集所有错误链接
        for task_dir in task_paths:
            error_analysis = parse_error_analysis(task_dir)
            if error_analysis and "detailed_errors" in error_analysis:
                for error in error_analysis["detailed_errors"]:
                    if error["task_name"] == task_name:
                        task_error_count += 1
                        # 获取错误日志路径
                        log_path = get_error_log_path(task_dir, task_name)
                        if log_path:
                            relative_path = log_path.relative_to(base_dir)
                            error_links.append(str(relative_path))
                        break

        failure_rate = (
            (task_error_count / len(task_paths) * 100) if len(task_paths) > 0 else 0
        )
        task_failure_stats.append(
            {
                "name": task_name,
                "short_name": shorten_task_name(task_name),
                "error_count": task_error_count,
                "failure_rate": failure_rate,
                "category": get_task_category(task_name),
                "error_links": error_links,  # 保留所有错误链接
            }
        )

    # 按类别分组，每个类别内按失败率排序
    categories_order = ["activation", "reduce", "norm", "loss", "pooling", "cumsum"]

    for category in categories_order:
        category_name = category.capitalize()
        category_tasks = [
            t for t in task_failure_stats if t["category"] == category_name
        ]

        if not category_tasks:
            continue

        # 按失败率降序排序
        category_tasks.sort(key=lambda x: x["failure_rate"], reverse=True)

        md_lines.append(f"\n### {category_name}")
        md_lines.append("| 优先级 | 用例 | 失败次数 | 失败率 | 建议 | 错误链接 |")
        md_lines.append("|--------|------|----------|--------|------|----------|")

        priority = 1
        for task_stat in category_tasks:
            # 根据失败率确定建议
            if task_stat["failure_rate"] >= 80:
                suggestion = "🔴 紧急"
            elif task_stat["failure_rate"] >= 50:
                suggestion = "🟠 高"
            elif task_stat["failure_rate"] >= 30:
                suggestion = "🟡 中"
            elif task_stat["failure_rate"] > 0:
                suggestion = "🟢 低"
            else:
                suggestion = "✅ 已通过"

            # 生成错误链接
            if task_stat["error_links"]:
                # 为每个链接生成简短的标识（使用时间戳）
                link_parts = []
                for link in task_stat["error_links"]:
                    # 从路径中提取时间戳，如 task_logs_20250819_040219 -> 0402
                    if "task_logs_" in link:
                        parts = link.split("/")
                        for part in parts:
                            if part.startswith("task_logs_"):
                                timestamp = part.replace("task_logs_", "")
                                if "_" in timestamp:
                                    time_part = timestamp.split("_")[1][:4]  # 取时分
                                    link_parts.append(f"[{time_part}]({link})")
                                    break
                    else:
                        link_parts.append(f"[查看]({link})")
                links = " ".join(link_parts)
            else:
                links = "-"

            md_lines.append(
                f"| {priority} | {task_stat['short_name']} | {task_stat['error_count']}/{len(task_paths)} | {task_stat['failure_rate']:.0f}% | {suggestion} | {links} |"
            )
            priority += 1

    # 写入文件
    output_path = base_dir / output_file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"报告已生成: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="生成错误分析报告",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "base_dir",
        type=str,
        nargs="?",
        default="/home/zwx/air-dev/akg/aikg/examples/air/20",
        help="基础目录路径，包含task_logs目录"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default="error_report.md",
        help="输出报告文件名"
    )
    
    args = parser.parse_args()
    
    # 基础目录
    base_dir = Path(args.base_dir)
    
    if not base_dir.exists():
        print(f"错误：目录 {base_dir} 不存在")
        return 1

    # 获取所有task_logs目录
    task_dirs = sorted([d.name for d in base_dir.glob("task_logs_*") if d.is_dir()])

    if not task_dirs:
        print(f"在目录 {base_dir} 中未找到任何task_logs目录")
        return 1

    # 生成报告（包含拷贝main.log的功能）
    create_markdown_report(base_dir, task_dirs, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
