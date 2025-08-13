#!/usr/bin/env python3

import json
import os
import shutil
from pathlib import Path
import argparse
import sys
from collections import defaultdict

def extract_failed_tasks_by_exception(error_analysis_file):
    """从error_analysis.json中提取失败的任务，按异常类型分组"""
    try:
        with open(error_analysis_file, 'r') as f:
            data = json.load(f)
        
        tasks_by_exception = defaultdict(list)
        
        if 'detailed_errors' in data:
            for error in data['detailed_errors']:
                if 'task_name' in error and 'error_type' in error:
                    error_type = error['error_type']
                    task_info = {
                        'name': error['task_name'],
                        'stage': error.get('stage', 'UNKNOWN'),
                        'message': error.get('message', ''),
                        'location': error.get('location', '')
                    }
                    tasks_by_exception[error_type].append(task_info)
        
        return tasks_by_exception
    except Exception as e:
        print(f"错误：无法读取 {error_analysis_file}: {e}")
        return {}

def copy_error_logs_by_exception(task_log_dir, output_dir, tasks_by_exception):
    """按异常类型复制失败任务的错误日志"""
    task_log_path = Path(task_log_dir)
    output_path = Path(output_dir)
    
    total_copied = 0
    exception_stats = {}
    
    for exception_type, task_list in tasks_by_exception.items():
        exception_dir = output_path / exception_type
        exception_dir.mkdir(parents=True, exist_ok=True)
        
        copied_count = 0
        not_found = []
        
        for task_info in task_list:
            task_name = task_info['name']
            task_dir = task_log_path / task_name
            
            if not task_dir.exists():
                not_found.append(task_name)
                continue
            
            found = False
            
            for pattern in ["*_verifier_error_log.txt", "*_error.log", "*error*.log", "*error*.txt"]:
                for error_log in task_dir.glob(f"**/{pattern}"):
                    dest_name = f"{task_name}_error.log"
                    dest_file = exception_dir / dest_name
                    shutil.copy2(error_log, dest_file)

                    print(f"  [{exception_type}] {task_name} -> {dest_file.relative_to(output_path.parent)}")
                    copied_count += 1
                    found = True
                    break
                
                if found:
                    break
            
            if not found:
                verify_dir = task_dir.glob("**/Itask_*_S01_verify")
                for vdir in verify_dir:
                    verify_script = vdir / f"verify_{task_name}.py"
                    if verify_script.exists():
                        dest_name = f"{task_name}_verify.py"
                        dest_file = exception_dir / dest_name
                        shutil.copy2(verify_script, dest_file)
                        print(f"  [{exception_type}] {task_name} (验证脚本) -> {dest_file.relative_to(output_path.parent)}")
                        copied_count += 1
                        found = True
                        break
            
            if not found:
                not_found.append(task_name)
        
        exception_stats[exception_type] = {
            'total': len(task_list),
            'copied': copied_count,
            'not_found': not_found
        }
        total_copied += copied_count
    
    return total_copied, exception_stats

def generate_summary_report(output_dir, all_stats):
    """生成汇总报告"""
    output_path = Path(output_dir)
    report_file = output_path / "summary_report.md"
    
    with open(report_file, 'w') as f:
        f.write("# 错误日志分析报告\n\n")
        
        exception_summary = defaultdict(lambda: {'count': 0, 'directories': []})
        
        for dir_name, stats in all_stats.items():
            for exception_type, info in stats.items():
                exception_summary[exception_type]['count'] += info['total']
                exception_summary[exception_type]['directories'].append({
                    'name': dir_name,
                    'count': info['total'],
                    'copied': info['copied']
                })
        
        f.write("## 异常类型统计\n\n")
        f.write("| 异常类型 | 总计数 | 涉及目录数 |\n")
        f.write("|---------|--------|------------|\n")
        
        for exception_type, info in sorted(exception_summary.items(), key=lambda x: x[1]['count'], reverse=True):
            dir_count = len(info['directories'])
            f.write(f"| {exception_type} | {info['count']} | {dir_count} |\n")
        
        f.write("\n## 详细分布\n\n")
        
        for exception_type, info in sorted(exception_summary.items(), key=lambda x: x[1]['count'], reverse=True):
            f.write(f"### {exception_type}\n\n")
            f.write("| 目录 | 错误数 | 已复制 |\n")
            f.write("|------|--------|--------|\n")
            
            for dir_info in sorted(info['directories'], key=lambda x: x['count'], reverse=True):
                f.write(f"| {dir_info['name']} | {dir_info['count']} | {dir_info['copied']} |\n")
            f.write("\n")
    
    print(f"\n汇总报告已生成: {report_file}")

def process_single_directory(task_log_dir, output_dir=None):
    """处理单个任务日志目录，按异常类型分类"""
    task_log_path = Path(task_log_dir)
    
    if not task_log_path.exists():
        print(f"错误：目录不存在 - {task_log_dir}")
        return False, {}
    
    error_analysis_file = task_log_path / "error_analysis.json"
    
    if not error_analysis_file.exists():
        print(f"警告：未找到 error_analysis.json 在 {task_log_dir}")
        return False, {}
    
    if output_dir is None:
        output_dir = Path.cwd() / "error_by_exception" / task_log_path.name
    else:
        output_dir = Path(output_dir) / task_log_path.name
    
    tasks_by_exception = extract_failed_tasks_by_exception(error_analysis_file)
    
    if not tasks_by_exception:
        print(f"未找到失败的任务在 {task_log_dir}")
        return True, {}
    
    print(f"\n处理目录: {task_log_dir}")
    print(f"发现 {sum(len(tasks) for tasks in tasks_by_exception.values())} 个失败的任务，分为 {len(tasks_by_exception)} 种异常类型")
    
    for exception_type, tasks in tasks_by_exception.items():
        print(f"  - {exception_type}: {len(tasks)} 个任务")
    
    print(f"\n复制错误日志到: {output_dir}")
    
    copied_count, exception_stats = copy_error_logs_by_exception(task_log_path, output_dir, tasks_by_exception)
    
    print(f"\n成功复制 {copied_count} 个错误日志")
    
    for exception_type, stats in exception_stats.items():
        if stats['not_found']:
            print(f"警告：{exception_type} 类型中以下任务的错误日志未找到:")
            for task in stats['not_found']:
                print(f"  - {task}")
    
    return True, exception_stats

def process_batch_directories(pattern_or_list, output_base_dir=None):
    """批量处理多个目录，按异常类型分类"""
    from glob import glob
    
    if isinstance(pattern_or_list, str):
        if '*' in pattern_or_list or '?' in pattern_or_list:
            directories = glob(pattern_or_list)
        else:
            directories = [pattern_or_list]
    else:
        directories = pattern_or_list
    
    if output_base_dir is None:
        output_base_dir = Path.cwd() / "error_by_exception"
    else:
        output_base_dir = Path(output_base_dir)
    
    success_count = 0
    total_count = len(directories)
    all_stats = {}
    
    print(f"准备处理 {total_count} 个目录\n")
    
    for directory in directories:
        dir_name = Path(directory).name
        success, stats = process_single_directory(directory, output_base_dir)
        if success:
            success_count += 1
            if stats:
                all_stats[dir_name] = stats
        print("-" * 50)
    
    print(f"\n处理完成: {success_count}/{total_count} 个目录成功处理")
    
    if all_stats:
        generate_summary_report(output_base_dir, all_stats)

def main():
    parser = argparse.ArgumentParser(description='从任务日志目录中按异常类型分类复制失败测试的错误日志')
    parser.add_argument('directories', nargs='+', 
                        help='任务日志目录路径，可以是单个目录、多个目录或通配符模式')
    parser.add_argument('-o', '--output', default=None,
                        help='输出目录（默认: ./error_by_exception）')
    parser.add_argument('--batch', action='store_true',
                        help='批量模式，将每个目录的错误日志按异常类型分类')
    
    args = parser.parse_args()
    
    if len(args.directories) == 1 and not args.batch:
        process_single_directory(args.directories[0], args.output)
    else:
        process_batch_directories(args.directories, args.output)

if __name__ == "__main__":
    main()