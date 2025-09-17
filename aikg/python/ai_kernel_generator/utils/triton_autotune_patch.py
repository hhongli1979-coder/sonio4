"""
Triton Autotune详细信息补丁
用于在不修改site-packages的情况下启用详细的autotune信息打印和配置信息收集
"""
import os
import sys
import json
import logging
import warnings

# 全局变量存储配置信息
_collected_config_timings = {}


def patch_triton_autotuner():
    """
    动态补丁triton autotuner，添加详细信息打印功能和配置信息收集
    支持多版本triton，优雅处理导入失败和缺失属性
    """
    try:
        import triton.runtime.autotuner as autotuner_module
    except ImportError:
        # 静默处理导入失败，不阻塞用户
        return True
    
    try:
        import triton.runtime.autotiling_tuner as autotiling_module
    except ImportError:
        # autotiling_tuner可能在某些版本中不存在
        autotiling_module = None

    # 检查是否存在需要patch的类
    if not hasattr(autotuner_module, 'Autotuner'):
        return True
    
    # 保存原始的run方法
    original_autotuner_run = getattr(autotuner_module.Autotuner, 'run', None)
    if original_autotuner_run is None:
        return True
        
    original_autotiling_run = None
    if autotiling_module and hasattr(autotiling_module, 'AutoTilingTuner'):
        original_autotiling_run = getattr(autotiling_module.AutoTilingTuner, 'run', None)

    def _process_config_timings(self):
        """处理配置时间信息的通用逻辑"""
        if not (hasattr(self, 'best_config') and 
                hasattr(self, 'configs_timings') and 
                self.configs_timings and
                isinstance(self.configs_timings, dict)):
            return
        
        # 安全获取函数名
        func_name = "unknown_function"
        try:
            if hasattr(self, 'base_fn') and hasattr(self.base_fn, '__name__'):
                func_name = self.base_fn.__name__
            elif hasattr(self, 'fn') and hasattr(self.fn, '__name__'):
                func_name = self.fn.__name__
        except (AttributeError, TypeError):
            pass
        
        try:
            sorted_timings = sorted(self.configs_timings.items(), key=lambda x: x[1])
            
            # 收集配置信息
            config_data = []
            for i, (config, timing) in enumerate(sorted_timings):
                try:
                    is_best = config == self.best_config
                    timing_value = timing[0] if isinstance(timing, list) else timing
                    
                    # 根据后端进行单位转换
                    enable_bench_npu = os.getenv("TRITON_BENCH_METHOD", 'default').lower() == 'npu'
                    if enable_bench_npu:
                        timing_us = timing_value
                    else:
                        timing_us = timing_value * 1000
                    
                    config_data.append({
                        "config": str(config),
                        "timing_us": float(timing_us),
                        "is_best": is_best,
                        "rank": i + 1
                    })
                except (TypeError, ValueError, AttributeError):
                    # 跳过有问题的配置项
                    continue
            
            # 存储到全局变量
            if config_data:
                global _collected_config_timings
                _collected_config_timings[func_name] = config_data
            
            # 打印详细信息（如果用户启用）
            if os.getenv("TRITON_PRINT_AUTOTUNING", None) == "1":
                print(f"All config timings for {func_name}:")
                for i, (config, timing) in enumerate(sorted_timings):
                    try:
                        status = " (BEST)" if config == self.best_config else ""
                        timing_value = timing[0] if isinstance(timing, list) else timing
                        
                        enable_bench_npu = os.getenv("TRITON_BENCH_METHOD", 'default').lower() == 'npu'
                        if enable_bench_npu:
                            timing_us = timing_value
                        else:
                            timing_us = timing_value * 1000
                        
                        print(f"  Config {i+1}: {config} -> {timing_us:.4f}us{status}")
                    except (TypeError, ValueError, AttributeError):
                        continue
                        
        except (TypeError, ValueError, AttributeError):
            # 静默处理配置信息收集失败
            pass

    def patched_autotuner_run(self, *args, **kwargs):
        """补丁后的Autotuner.run方法，安全处理各种场景"""
        try:
            result = original_autotuner_run(self, *args, **kwargs)
        except Exception as e:
            # 如果原始方法失败，直接抛出异常，不进行patch处理
            raise e

        try:
            _process_config_timings(self)
        except Exception:
            # 静默处理所有patch相关的异常，不影响原始功能
            pass

        return result

    def patched_autotiling_run(self, *args, **kwargs):
        """补丁后的AutoTilingTuner.run方法，安全处理各种场景"""
        try:
            result = original_autotiling_run(self, *args, **kwargs)
        except Exception as e:
            # 如果原始方法失败，直接抛出异常，不进行patch处理
            raise e

        try:
            _process_config_timings(self)
        except Exception:
            # 静默处理所有patch相关的异常，不影响原始功能
            pass

        return result

    # 应用补丁
    try:
        autotuner_module.Autotuner.run = patched_autotuner_run
    except (AttributeError, TypeError):
        # 静默处理patch失败
        pass
    
    if original_autotiling_run is not None:
        try:
            autotiling_module.AutoTilingTuner.run = patched_autotiling_run
        except (AttributeError, TypeError):
            # 静默处理patch失败
            pass

    return True


def get_collected_config_timings():
    """
    获取收集的配置时间信息
    
    Returns:
        dict: 包含所有函数的配置时间信息
    """
    global _collected_config_timings
    return _collected_config_timings.copy()


def clear_collected_config_timings():
    """
    清除收集的配置时间信息
    """
    global _collected_config_timings
    _collected_config_timings = {}


def apply_triton_patches():
    """
    应用所有triton补丁
    """
    # 总是应用补丁以收集配置信息
    return patch_triton_autotuner()


def patch_do_bench_npu():
    """
    简单补丁do_bench_npu函数，只抑制特定的输出
    """
    try:
        import triton.testing as testing_module
        
        # 保存原始函数
        original_do_bench_npu = testing_module.do_bench_npu
        
        def quiet_do_bench_npu(*args, **kwargs):
            """抑制特定输出的do_bench_npu版本"""
            import contextlib
            import io
            import sys
            
            # 创建一个过滤器来捕获特定的输出
            class OutputFilter:
                def __init__(self, original_stream):
                    self.original_stream = original_stream
                    self.buffer = ""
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
            
            # 临时替换stdout和stderr
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            
            try:
                sys.stdout = OutputFilter(old_stdout)
                sys.stderr = OutputFilter(old_stderr)
                
                result = original_do_bench_npu(*args, **kwargs)
                
            finally:
                # 恢复原始输出流
                sys.stdout = old_stdout
                sys.stderr = old_stderr
            
            return result
        
        # 应用补丁
        testing_module.do_bench_npu = quiet_do_bench_npu
        return True
        
    except ImportError:
        return False
    except Exception as e:
        print(f"Warning: Failed to patch do_bench_npu: {e}")
        return False


# 自动应用补丁（当模块被导入时）
if __name__ != "__main__":
    apply_triton_patches()
    # 如果启用了NPU benchmark，过滤特定输出
    if os.getenv("TRITON_BENCH_METHOD", 'default').lower() == 'npu':
        patch_do_bench_npu()


if __name__ == "__main__":
    # 测试补丁
    print("Testing Triton autotuner patch...")
    os.environ["TRITON_PRINT_AUTOTUNING"] = "1"
    os.environ["TRITON_BENCH_METHOD"] = "npu"
    
    success1 = patch_triton_autotuner()
    success2 = patch_do_bench_npu()
    
    if success1:
        print("Autotuner patch applied successfully!")
    if success2:
        print("do_bench_npu patched to filter specific outputs!")
    
    if not any([success1, success2]):
        print("Failed to apply patches")
