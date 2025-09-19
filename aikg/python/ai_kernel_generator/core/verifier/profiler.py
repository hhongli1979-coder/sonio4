import os
import torch
import torch_npu
import pandas as pd
import sys
import contextlib

def suppress_output():
    """
    创建输出抑制上下文管理器，过滤特定的WARNING/INFO输出
    """
    class OutputFilter:
        def __init__(self, original_stream):
            self.original_stream = original_stream
            self.suppress_next_lines = 0  # 用于抑制后续的空行
        
        def write(self, text):
            # 如果正在抑制后续行，减少计数器
            if self.suppress_next_lines > 0:
                self.suppress_next_lines -= 1
                if not text.strip():  # 如果是空行，继续抑制
                    return
            
            # 过滤掉特定的输出模式
            filter_patterns = [
                "Please DO NOT tune args",
                "Invalid parameter export_type", 
                "Start parsing profiling data",
                "CANN profiling data parsed",
                "All profiling data parsed",
                "[WARNING]",
                "[INFO]",
                "profiler.py:"
            ]
            
            # 检查是否包含需要过滤的模式
            if any(pattern in text for pattern in filter_patterns):
                # 设置抑制后续2行空行
                self.suppress_next_lines = 2
                return
            
            # 过滤掉空行和只包含符号的行
            stripped_text = text.strip()
            
            # 完全空行
            if not stripped_text:
                return
            
            # 只包含单个或重复的符号字符
            symbol_chars = set('\\|/-_=+*#~`!@$%^&()[]{}.,;:\'"<>? ')
            if all(c in symbol_chars for c in stripped_text):
                # 如果整行都是符号字符，过滤掉
                unique_chars = set(stripped_text.replace(' ', '').replace('\t', ''))
                if len(unique_chars) <= 3 and len(stripped_text) <= 50:
                    return
            
            # 过滤掉看起来像进度条或装饰线的内容
            if len(stripped_text) > 1:
                char_counts = {
                    '\\': stripped_text.count('\\'),
                    '|': stripped_text.count('|'),
                    '-': stripped_text.count('-'),
                    '=': stripped_text.count('='),
                    '/': stripped_text.count('/')
                }
                
                # 如果任何符号占比超过30%，认为是装饰线
                for char, count in char_counts.items():
                    if count > len(stripped_text) * 0.3 and count > 2:
                        return
            
            # 其他内容正常输出
            self.original_stream.write(text)
        
        def flush(self):
            if hasattr(self.original_stream, 'flush'):
                self.original_stream.flush()
        
        def __getattr__(self, name):
            return getattr(self.original_stream, name)
    
    @contextlib.contextmanager
    def output_suppressor():
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        
        try:
            sys.stdout = OutputFilter(old_stdout)
            sys.stderr = OutputFilter(old_stderr)
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
    
    return output_suppressor()

def profiler_npu_core(fn, warmup=25, active=100, prof_dir=None):
    fn()
    torch.npu.synchronize()

    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False
    )
    skip_first = 1
    wait = 0
    repeat = 1
    total = skip_first + (wait + warmup + active) * repeat

    if prof_dir is not None:
        profile_path = prof_dir
    else:
        profile_path = os.path.join(os.getcwd(), "profile_results")

    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.NPU
        ],
        schedule=torch_npu.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip_first),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(profile_path),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental_config,
    ) as prof:
        for _ in range(total):
            fn()
            prof.step()
            torch.npu.synchronize()

    time = collect_time(profile_path, active)
    return time, profile_path

def profiler_npu(fn, warmup=25, active=100, prof_dir=None, keep_res=False, suppress_warnings=True):
    """
    NPU profiler主函数
    
    Args:
        fn: 要profile的函数
        warmup: warmup次数
        active: 有效测量次数
        prof_dir: profile结果目录
        keep_res: 是否保留结果文件
        suppress_warnings: 是否抑制WARNING/INFO输出
    """
    if suppress_warnings:
        with suppress_output():
            time, profile_path = profiler_npu_core(fn, warmup, active, prof_dir)
    else:
        time, profile_path = profiler_npu_core(fn, warmup, active, prof_dir)
    
    # 清理结果文件
    if not keep_res:
        import shutil
        if os.path.exists(profile_path):
            shutil.rmtree(profile_path)

    return time

def collect_time(base_dir: str, active: int):
    if not os.path.exists(base_dir):
        print(f"Base directory not found: {base_dir}")
        return float('inf')

    for root, _, files in os.walk(base_dir):
        for file in files:
            if file != 'op_statistic.csv':
                continue
            
            target_file = os.path.join(root, file)
            df = pd.read_csv(target_file)
            
            if 'Count' not in df.columns or 'Total Time(us)' not in df.columns:
                print(f"No valid columns found in {target_file}")
                return float('inf')
            
            valid_ops = df[df['Count'] % active == 0].copy()
            
            if valid_ops.empty:
                print(f"No valid ops found in {target_file}")
                return float('inf')
            
            total_time_sum = valid_ops['Total Time(us)'].sum()
            average_time = total_time_sum / active
            
            return average_time

    return float('inf')