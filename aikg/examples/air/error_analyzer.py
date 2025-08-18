#!/usr/bin/env python3
"""错误分析和归档系统

用于收集、分类和分析失败任务的错误信息
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
from collections import defaultdict
import traceback

logger = logging.getLogger(__name__)


class ErrorInfo:
    """错误信息封装类"""
    
    def __init__(self, task_name: str, error_type: str, stage: str, 
                 message: str, location: str = None, details: Dict = None):
        self.task_name = task_name
        self.error_type = error_type  # 异常类名
        self.stage = stage  # 错误阶段（AIR_SYNTAX, AIR_TO_CPP, CPP_COMPILE等）
        self.message = message
        self.location = location  # 错误发生的位置（文件:行号）
        self.details = details or {}
        self.timestamp = datetime.now().isoformat()
        
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'task_name': self.task_name,
            'error_type': self.error_type,
            'stage': self.stage,
            'message': self.message,
            'location': self.location,
            'details': self.details,
            'timestamp': self.timestamp
        }


class ErrorAnalyzer:
    """错误分析器"""
    
    # 错误阶段定义（来自 pyair/compile.py）
    ERROR_STAGES = {
        'AIR_SYNTAX': 'Air语法错误',
        'AIR_TO_CPP': 'Air到C++编译错误',
        'CPP_COMPILE': 'C++编译错误',
        'KERNEL_EXEC': '内核执行错误',
        'OUTPUT_PROCESS': '输出处理错误',
        'ENVIRONMENT': '环境配置错误',
        'INPUT_VALIDATION': '输入验证错误',
        'UNKNOWN': '未知错误'
    }
    
    # 错误模式匹配规则
    ERROR_PATTERNS = {
        # pyair.compile 异常
        r'AirSyntaxError.*?\[AIR_SYNTAX\]': ('AirSyntaxError', 'AIR_SYNTAX'),
        r'AirToCppError.*?\[AIR_TO_CPP\]': ('AirToCppError', 'AIR_TO_CPP'),
        r'CppCompileError.*?\[CPP_COMPILE\]': ('CppCompileError', 'CPP_COMPILE'),
        r'KernelExecutionError.*?\[KERNEL_EXEC\]': ('KernelExecutionError', 'KERNEL_EXEC'),
        r'OutputError.*?\[OUTPUT_PROCESS\]': ('OutputError', 'OUTPUT_PROCESS'),
        r'EnvironmentError.*?\[ENVIRONMENT\]': ('EnvironmentError', 'ENVIRONMENT'),
        
        # 其他常见错误
        r'File "([^"]+)", line (\d+)': None,  # 提取文件位置
        r'raise (\w+Error)\((.*?)\)': None,  # 提取 raise 语句
        r'Traceback \(most recent call last\)': None,  # Python traceback
        
        # Air 特定错误
        r'syntax error.*?unexpected': ('AirSyntaxError', 'AIR_SYNTAX'),
        r'undefined reference to': ('AirToCppError', 'AIR_TO_CPP'),
        r'error: .*?undeclared identifier': ('CppCompileError', 'CPP_COMPILE'),
    }
    
    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.errors: List[ErrorInfo] = []
        self.error_groups: Dict[str, List[ErrorInfo]] = defaultdict(list)
        
    def analyze_log_file(self, log_file: Path) -> Optional[ErrorInfo]:
        """分析单个日志文件"""
        try:
            content = log_file.read_text(encoding='utf-8', errors='ignore')
            task_name = log_file.stem.replace('_main', '')
            
            # 查找错误信息
            error_info = self._extract_error_info(content, task_name)
            
            if error_info:
                # 查找错误位置
                location = self._extract_error_location(content)
                if location:
                    error_info.location = location
                
                # 提取额外的详细信息
                error_info.details.update(self._extract_details(content))
                
            return error_info
            
        except Exception as e:
            logger.error(f"分析日志文件失败 {log_file}: {e}")
            return None
    
    def _extract_error_info(self, content: str, task_name: str) -> Optional[ErrorInfo]:
        """从日志内容中提取错误信息"""
        
        # 首先尝试精确匹配 pyair.compile 异常
        for pattern, error_info in self.ERROR_PATTERNS.items():
            if error_info:  # 有错误类型定义的模式
                match = re.search(pattern, content, re.MULTILINE | re.DOTALL)
                if match:
                    error_type, stage = error_info
                    
                    # 提取错误消息
                    message_pattern = rf'\[{stage}\]\s+(.+?)(?:\n|$)'
                    msg_match = re.search(message_pattern, content)
                    message = msg_match.group(1) if msg_match else "错误消息未找到"
                    
                    return ErrorInfo(
                        task_name=task_name,
                        error_type=error_type,
                        stage=stage,
                        message=message
                    )
        
        # 如果没有精确匹配，尝试查找通用错误模式
        if "Traceback" in content and "raise" in content:
            # 提取最后一个 raise 的异常
            raise_matches = list(re.finditer(r'raise (\w+Error)\((.*?)\)', content))
            if raise_matches:
                last_raise = raise_matches[-1]
                error_type = last_raise.group(1)
                
                # 尝试从异常名推断阶段
                stage = self._infer_stage_from_error_type(error_type)
                
                return ErrorInfo(
                    task_name=task_name,
                    error_type=error_type,
                    stage=stage,
                    message="从日志中提取的错误"
                )
        
        # 如果日志显示失败但没有找到具体异常
        if "FAIL" in content or "failed" in content.lower():
            return ErrorInfo(
                task_name=task_name,
                error_type="UnknownError",
                stage="UNKNOWN",
                message="任务失败但未捕获到具体异常"
            )
        
        return None
    
    def _extract_error_location(self, content: str) -> Optional[str]:
        """提取错误发生的位置"""
        
        # 优先查找 pyair/compile.py 的位置
        compile_pattern = r'File ".*?/pyair/compile\.py", line (\d+)'
        match = re.search(compile_pattern, content)
        if match:
            return f"pyair/compile.py:{match.group(1)}"
        
        # 查找最后一个 File/line 引用
        file_patterns = re.findall(r'File "([^"]+)", line (\d+)', content)
        if file_patterns:
            # 返回最后一个非标准库的文件位置
            for file_path, line_no in reversed(file_patterns):
                # 检查是否为系统库或虚拟环境路径
                # 使用更通用的方式识别标准库路径
                is_system_path = (
                    'site-packages' in file_path or
                    'dist-packages' in file_path or
                    '/anaconda' in file_path or
                    '/miniconda' in file_path or
                    '/conda' in file_path or
                    '/usr/lib/python' in file_path or
                    '/usr/local/lib/python' in file_path
                )
                if not is_system_path:
                    # 简化路径
                    if '/pyair/' in file_path:
                        file_path = file_path.split('/pyair/')[-1]
                        return f"pyair/{file_path}:{line_no}"
                    elif '/air-dev/' in file_path:
                        file_path = file_path.split('/air-dev/')[-1]
                        return f"{file_path}:{line_no}"
                    else:
                        return f"{Path(file_path).name}:{line_no}"
        
        return None
    
    def _extract_details(self, content: str) -> Dict[str, Any]:
        """提取额外的详细信息"""
        details = {}
        
        # 提取 stderr 内容
        stderr_match = re.search(r'STDERR.*?:\n(.*?)(?:\n\n|$)', content, re.DOTALL)
        if stderr_match:
            stderr_content = stderr_match.group(1).strip()
            if len(stderr_content) > 500:
                stderr_content = stderr_content[:500] + "...(truncated)"
            details['stderr_snippet'] = stderr_content
        
        # 提取错误代码片段
        code_match = re.search(r'```(?:python|air)?\n(.*?)```', content, re.DOTALL)
        if code_match:
            code_snippet = code_match.group(1).strip()
            if len(code_snippet) > 300:
                code_snippet = code_snippet[:300] + "...(truncated)"
            details['code_snippet'] = code_snippet
        
        # 提取行号
        line_match = re.search(r'line[:\s]+(\d+)', content, re.IGNORECASE)
        if line_match:
            details['error_line'] = int(line_match.group(1))
        
        return details
    
    def _infer_stage_from_error_type(self, error_type: str) -> str:
        """从错误类型推断阶段"""
        stage_mapping = {
            'AirSyntaxError': 'AIR_SYNTAX',
            'AirToCppError': 'AIR_TO_CPP',
            'CppCompileError': 'CPP_COMPILE',
            'KernelExecutionError': 'KERNEL_EXEC',
            'OutputError': 'OUTPUT_PROCESS',
            'EnvironmentError': 'ENVIRONMENT',
            'AirCompileError': 'UNKNOWN'
        }
        return stage_mapping.get(error_type, 'UNKNOWN')
    
    def analyze_all_logs(self, failed_tasks: List[str]) -> None:
        """分析所有失败任务的日志"""
        for task_name in failed_tasks:
            # 查找对应的日志文件
            log_patterns = [
                f"{task_name}_main.log",
                f"{task_name}.log",
                f"{task_name}/*.log"
            ]
            
            for pattern in log_patterns:
                log_files = list(self.log_dir.glob(pattern))
                for log_file in log_files:
                    error_info = self.analyze_log_file(log_file)
                    if error_info:
                        self.errors.append(error_info)
                        # 按阶段分组
                        self.error_groups[error_info.stage].append(error_info)
                        break  # 找到一个错误就停止
    
    def generate_error_report(self) -> Dict[str, Any]:
        """生成错误报告"""
        report = {
            'summary': {
                'total_errors': len(self.errors),
                'error_stages': {},
                'error_types': {},
                'error_locations': {}
            },
            'grouped_errors': {},
            'detailed_errors': []
        }
        
        # 统计错误阶段
        stage_counts = defaultdict(int)
        type_counts = defaultdict(int)
        location_counts = defaultdict(int)
        
        for error in self.errors:
            stage_counts[error.stage] += 1
            type_counts[error.error_type] += 1
            if error.location:
                # 提取文件名部分用于统计
                file_part = error.location.split(':')[0]
                location_counts[file_part] += 1
        
        report['summary']['error_stages'] = dict(stage_counts)
        report['summary']['error_types'] = dict(type_counts)
        report['summary']['error_locations'] = dict(location_counts)
        
        # 按阶段分组的错误
        for stage, errors in self.error_groups.items():
            stage_name = self.ERROR_STAGES.get(stage, stage)
            report['grouped_errors'][stage_name] = {
                'stage_code': stage,
                'count': len(errors),
                'tasks': [e.task_name for e in errors],
                'common_patterns': self._find_common_patterns(errors)
            }
        
        # 详细错误信息
        report['detailed_errors'] = [e.to_dict() for e in self.errors]
        
        return report
    
    def _find_common_patterns(self, errors: List[ErrorInfo]) -> List[str]:
        """查找错误中的共同模式"""
        patterns = []
        
        # 查找共同的错误消息模式
        messages = [e.message for e in errors]
        if messages:
            # 简单的共同词提取
            words_count = defaultdict(int)
            for msg in messages:
                for word in msg.split():
                    if len(word) > 3:  # 忽略短词
                        words_count[word] += 1
            
            # 找出出现最多的词
            common_words = sorted(words_count.items(), key=lambda x: x[1], reverse=True)[:3]
            if common_words:
                patterns.append(f"常见关键词: {', '.join([w[0] for w in common_words])}")
        
        # 查找共同的错误位置
        locations = [e.location for e in errors if e.location]
        if locations:
            location_count = defaultdict(int)
            for loc in locations:
                location_count[loc] += 1
            
            most_common_loc = max(location_count.items(), key=lambda x: x[1])
            if most_common_loc[1] > 1:
                patterns.append(f"多个错误发生在: {most_common_loc[0]}")
        
        return patterns
    
    def save_report(self, output_dir: Path = None) -> str:
        """保存错误报告"""
        if output_dir is None:
            output_dir = self.log_dir
        
        report = self.generate_error_report()
        
        # 保存 JSON 格式报告
        json_file = output_dir / "error_analysis.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # 生成可读的文本报告
        text_file = output_dir / "error_report.txt"
        with open(text_file, 'w', encoding='utf-8') as f:
            f.write(self._format_text_report(report))
        
        return str(text_file)
    
    def _format_text_report(self, report: Dict) -> str:
        """格式化文本报告"""
        lines = []
        lines.append("=" * 80)
        lines.append("错误分析报告")
        lines.append("=" * 80)
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        
        # 摘要
        lines.append("【错误摘要】")
        lines.append(f"  总错误数: {report['summary']['total_errors']}")
        lines.append("")
        
        # 按阶段统计
        if report['summary']['error_stages']:
            lines.append("【按错误阶段统计】")
            for stage, count in report['summary']['error_stages'].items():
                stage_name = self.ERROR_STAGES.get(stage, stage)
                lines.append(f"  {stage_name}: {count} 个")
            lines.append("")
        
        # 按错误类型统计
        if report['summary']['error_types']:
            lines.append("【按错误类型统计】")
            for error_type, count in report['summary']['error_types'].items():
                lines.append(f"  {error_type}: {count} 个")
            lines.append("")
        
        # 按错误位置统计
        if report['summary']['error_locations']:
            lines.append("【按错误位置统计】")
            for location, count in sorted(report['summary']['error_locations'].items(), 
                                         key=lambda x: x[1], reverse=True):
                lines.append(f"  {location}: {count} 个")
            lines.append("")
        
        # 分组错误详情
        lines.append("【错误分组详情】")
        lines.append("-" * 80)
        for stage_name, group_info in report['grouped_errors'].items():
            lines.append(f"\n◆ {stage_name} (共 {group_info['count']} 个)")
            lines.append(f"  影响的任务:")
            for task in group_info['tasks']:
                lines.append(f"    - {task}")
            
            if group_info['common_patterns']:
                lines.append(f"  共同模式:")
                for pattern in group_info['common_patterns']:
                    lines.append(f"    - {pattern}")
        
        lines.append("")
        lines.append("=" * 80)
        lines.append("详细错误信息已保存到 error_analysis.json")
        
        return "\n".join(lines)


def analyze_benchmark_errors(log_dir: str, failed_tasks: List[str]) -> str:
    """分析基准测试错误的主函数"""
    analyzer = ErrorAnalyzer(log_dir)
    analyzer.analyze_all_logs(failed_tasks)
    report_file = analyzer.save_report()
    
    # 打印简要信息
    report = analyzer.generate_error_report()
    print(f"\n📊 错误分析完成:")
    print(f"   - 总错误数: {report['summary']['total_errors']}")
    print(f"   - 错误报告: {report_file}")
    print(f"   - JSON数据: {Path(log_dir) / 'error_analysis.json'}")
    
    return report_file


if __name__ == "__main__":
    # 测试用例
    import sys
    if len(sys.argv) > 1:
        log_dir = sys.argv[1]
        # 假设有一些失败的任务
        failed_tasks = ["task1", "task2"]
        analyze_benchmark_errors(log_dir, failed_tasks)