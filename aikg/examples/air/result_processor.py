"""结果处理模块"""
import os
from datetime import datetime
from collections import defaultdict
from typing import List, Tuple, Dict, Optional


class ResultProcessor:
    """结果处理器"""
    
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        self.results: Dict[str, int] = defaultdict(int)
        self.summary_file = os.path.join(log_dir, "summary.txt")
        
    def process_results(self, results: List[Tuple[str, bool]]) -> Dict[str, int]:
        """处理任务执行结果
        
        Args:
            results: 任务执行结果列表 [(task_name, success), ...]
            
        Returns:
            Dict[str, int]: 结果字典 {task_name: 1/0}
        """
        for task_name, success in results:
            self.results[task_name] = 1 if success else 0
        return self.results
    
    def calculate_statistics(self) -> Dict:
        """计算统计信息
        
        Returns:
            Dict: 包含统计信息的字典
        """
        total_tasks = len(self.results)
        pass_num = sum(1 for r in self.results.values() if r)
        fail_num = total_tasks - pass_num
        pass_rate = pass_num / total_tasks if total_tasks > 0 else 0
        
        return {
            'total_tasks': total_tasks,
            'pass_num': pass_num,
            'fail_num': fail_num,
            'pass_rate': pass_rate
        }
    
    def extract_air_compile_path(self, log_file_path: str) -> Optional[str]:
        """从日志文件中提取Air编译路径
        
        Args:
            log_file_path: 日志文件路径
            
        Returns:
            Optional[str]: Air编译路径，如果未找到返回None
        """
        try:
            with open(log_file_path, 'r') as log_file:
                for line in log_file:
                    if 'Air compile directory:' in line:
                        return line.strip().split(': ', 1)[1]
        except Exception:
            pass
        return None
    
    def extract_compile_paths(self, task_name: str, task_id: str) -> Dict[str, str]:
        """提取编译路径信息
        
        Args:
            task_name: 任务名称
            task_id: 任务ID
            
        Returns:
            Dict[str, str]: 包含各种路径的字典
        """
        paths = {}
        
        # 日志文件路径
        log_file_path = os.path.join(self.log_dir, f"{task_id}_{task_name}.log")
        
        # 提取Air编译路径
        air_path = self.extract_air_compile_path(log_file_path)
        if air_path:
            paths['air_path'] = air_path
            
            # AscendC代码路径通常在Air路径下的demo/kernel_custom.cpp
            ascendc_path = os.path.join(air_path, "demo/kernel_custom.cpp")
            if os.path.exists(ascendc_path):
                paths['ascendc_path'] = ascendc_path
        
        return paths
    
    def print_results(self):
        """打印测试结果"""
        stats = self.calculate_statistics()
        
        print('\n' + '=' * 80)
        print("🎯 BENCHMARK测试结果:")
        print(f"总任务数: {stats['total_tasks']}")
        print(f"通过任务数: {stats['pass_num']}")
        print(f"失败任务数: {stats['fail_num']}")
        print(f"通过率: {stats['pass_rate']:.2%}")
        print('-' * 60)
        print("详细结果:")
        
        for op_name, result in sorted(self.results.items()):
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"  {op_name}: {status}")
        
        print('=' * 80)
    
    def save_summary(self, task_infos=None):
        """保存结果摘要
        
        Args:
            task_infos: 任务信息列表，用于提取更多信息
        """
        stats = self.calculate_statistics()
        
        # 如果有失败的任务，进行错误分析
        failed_tasks = [name for name, result in self.results.items() if not result]
        if failed_tasks:
            try:
                from error_analyzer import analyze_benchmark_errors
                error_report = analyze_benchmark_errors(self.log_dir, failed_tasks)
                print(f"\n📋 错误分析报告已生成: {error_report}")
            except Exception as e:
                logger.warning(f"错误分析失败: {e}")
        
        with open(self.summary_file, "w") as f:
            f.write("Air后端Benchmark测试结果\n")
            f.write(f"{'=' * 50}\n")
            f.write(f"测试时间: {datetime.now()}\n")
            f.write(f"日志目录: {self.log_dir}\n")
            f.write(f"\n统计信息:\n")
            f.write(f"  总任务数: {stats['total_tasks']}\n")
            f.write(f"  通过任务数: {stats['pass_num']}\n")
            f.write(f"  失败任务数: {stats['fail_num']}\n")
            f.write(f"  通过率: {stats['pass_rate']:.2%}\n")
            f.write(f"\n详细结果:\n")
            
            for op_name, result in sorted(self.results.items()):
                status = "PASS" if result else "FAIL"
                f.write(f"\n{op_name}: {status}\n")
                
                # 如果提供了任务信息，尝试提取路径
                if task_infos:
                    # 查找对应的任务信息
                    for task_info in task_infos:
                        if hasattr(task_info, 'task_name') and task_info.task_name == op_name:
                            # 如果任务失败，添加日志文件路径
                            if not result and hasattr(task_info, 'log_file') and task_info.log_file:
                                f.write(f"  日志文件: {task_info.log_file}\n")
                            
                            paths = self.extract_compile_paths(op_name, task_info.task_id)
                            if 'air_path' in paths:
                                f.write(f"  Air路径: {paths['air_path']}\n")
                            if 'ascendc_path' in paths:
                                f.write(f"  AscendC路径: {paths['ascendc_path']}\n")
                            break
        
        print(f"\n📄 结果摘要已保存到: {self.summary_file}")
    
    def generate_html_report(self):
        """生成HTML格式的测试报告"""
        stats = self.calculate_statistics()
        html_file = os.path.join(self.log_dir, "report.html")
        
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Air Backend Benchmark Test Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
        .stats {{ display: flex; justify-content: space-around; margin: 20px 0; }}
        .stat-box {{ background-color: #e0e0e0; padding: 15px; border-radius: 5px; text-align: center; }}
        .results-table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        .results-table th, .results-table td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        .results-table th {{ background-color: #4CAF50; color: white; }}
        .pass {{ color: green; font-weight: bold; }}
        .fail {{ color: red; font-weight: bold; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Air Backend Benchmark Test Report</h1>
        <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
    
    <div class="stats">
        <div class="stat-box">
            <h3>Total Tasks</h3>
            <p>{stats['total_tasks']}</p>
        </div>
        <div class="stat-box">
            <h3>Passed</h3>
            <p class="pass">{stats['pass_num']}</p>
        </div>
        <div class="stat-box">
            <h3>Failed</h3>
            <p class="fail">{stats['fail_num']}</p>
        </div>
        <div class="stat-box">
            <h3>Pass Rate</h3>
            <p>{stats['pass_rate']:.2%}</p>
        </div>
    </div>
    
    <table class="results-table">
        <tr>
            <th>Task Name</th>
            <th>Status</th>
            <th>Log File</th>
        </tr>
"""
        
        for op_name, result in sorted(self.results.items()):
            status_class = "pass" if result else "fail"
            status_text = "PASS" if result else "FAIL"
            # 猜测日志文件名（需要任务ID）
            log_file = f"*_{op_name}.log"
            
            html_content += f"""
        <tr>
            <td>{op_name}</td>
            <td class="{status_class}">{status_text}</td>
            <td>{log_file}</td>
        </tr>
"""
        
        html_content += """
    </table>
</body>
</html>
"""
        
        with open(html_file, 'w') as f:
            f.write(html_content)
        
        print(f"📊 HTML报告已生成: {html_file}")