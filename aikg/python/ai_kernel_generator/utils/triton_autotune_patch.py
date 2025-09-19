""" 
Triton Autotune详细信息补丁 
用于在不修改site-packages的情况下启用详细的autotune信息打印和配置信息收集 
""" 
import os 

 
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
           
            # 存储到全局变量（只存储一次，避免重复） 
            if config_data:
                global _collected_config_timings 
                if func_name not in _collected_config_timings:
                    _collected_config_timings[func_name] = config_data 
                   
                    # 只在第一次收集时打印详细信息（如果用户启用） 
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

 
def patch_driver_benchmarker():
    """ 
    补丁driver.active.get_benchmarker()，让autotune使用我们的profiler方法 
    """ 
    try:
        from triton.runtime import driver
       
        # 保存原始的get_benchmarker方法 
        original_get_benchmarker = driver.active.get_benchmarker
       
        def patched_get_benchmarker():
            """返回我们自定义的benchmarker函数""" 
           
            def custom_benchmarker(kernel_call, quantiles=(0.5, 0.2, 0.8)):
                """ 
                自定义的benchmarker，使用我们的profiler方法 
                 
                Args: 
                    kernel_call: 要测试的kernel函数 
                    quantiles: 分位数 (忽略，我们只返回单个时间值) 
                 
                Returns: 
                    float: 时间，单位微秒 
                """ 
                try:
                    from ai_kernel_generator.core.verifier.profiler import profiler_npu 
                   
                    # 使用我们的profiler，默认抑制输出 
                    time_us = profiler_npu(
                        kernel_call,
                        warmup=25,
                        active=100,
                        suppress_warnings=True 
                    )
                   
                    # 直接返回时间值，不考虑分位数 
                    return time_us 
                   
                except ImportError:
                    # 如果导入失败，使用原始方法 
                    original_benchmarker = original_get_benchmarker()
                    return original_benchmarker(kernel_call, quantiles)
           
            return custom_benchmarker 
       
        # 应用补丁 
        driver.active.get_benchmarker = patched_get_benchmarker 
        return True 
       
    except ImportError:
        return False 
    except Exception as e:
        print(f"Warning: Failed to patch driver benchmarker: {e}")
        return False 

 
def apply_triton_patches():
    """ 
    应用所有triton补丁 
    """ 
    # 总是应用补丁以收集配置信息 
    success1 = patch_triton_autotuner()
    # 补丁driver benchmarker，让autotune使用我们的profiler方法 
    success2 = patch_driver_benchmarker()
    return success1 or success2 

 
 
# 自动应用补丁（当模块被导入时） 
if __name__ != "__main__":
    apply_triton_patches()

 
if __name__ == "__main__":
    # 测试补丁 
    print("Testing Triton patches...")
    os.environ["TRITON_PRINT_AUTOTUNING"] = "1" 
   
    success1 = patch_triton_autotuner()
    success2 = patch_driver_benchmarker()
   
    if success1:
        print("Autotuner patch applied successfully!")
    if success2:
        print("Driver benchmarker patch applied successfully!")
   
    if not any([success1, success2]):
        print("Failed to apply patches")

 