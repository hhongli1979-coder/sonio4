"""
Triton Autotune详细信息补丁
用于在不修改site-packages的情况下启用详细的autotune信息打印
"""
import os
import sys


def patch_triton_autotuner():
    """
    动态补丁triton autotuner，添加详细信息打印功能
    """
    try:
        import triton.runtime.autotuner as autotuner_module
        import triton.runtime.autotiling_tuner as autotiling_module
    except ImportError:
        print("Warning: Could not import triton modules for patching")
        return False

    # 保存原始的run方法
    original_autotuner_run = autotuner_module.Autotuner.run
    original_autotiling_run = autotiling_module.AutoTilingTuner.run

    def patched_autotuner_run(self, *args, **kwargs):
        """补丁后的Autotuner.run方法"""
        result = original_autotuner_run(self, *args, **kwargs)

        # 添加详细信息打印
        if os.getenv("TRITON_PRINT_AUTOTUNING", None) == "1":
            if hasattr(self, 'best_config'):
                bench_time = getattr(self, 'bench_time', 0.0)
                print(f"Triton autotuning for function {getattr(self, 'base_fn', self.fn).__name__} "
                      f"finished after {bench_time:.2f}s; best config selected: {self.best_config};")

                # 打印所有配置的详细信息
                if hasattr(self, 'configs_timings') and self.configs_timings:
                    print(f"All config timings for {getattr(self, 'base_fn', self.fn).__name__}:")
                    sorted_timings = sorted(self.configs_timings.items(), key=lambda x: x[1])

                    for i, (config, timing) in enumerate(sorted_timings):
                        status = " (BEST)" if config == self.best_config else ""
                        timing_value = timing[0] if isinstance(timing, list) else timing

                        # 根据后端进行单位转换
                        enable_bench_npu = os.getenv("TRITON_BENCH_METHOD", 'default').lower() == 'npu'
                        if enable_bench_npu:
                            timing_us = timing_value
                        else:
                            timing_us = timing_value * 1000

                        print(f"  Config {i+1}: {config} -> {timing_us:.4f}us{status}")

        return result

    def patched_autotiling_run(self, *args, **kwargs):
        """补丁后的AutoTilingTuner.run方法"""
        result = original_autotiling_run(self, *args, **kwargs)

        # 添加详细信息打印（与autotuner相同的逻辑）
        if os.getenv("TRITON_PRINT_AUTOTUNING", None) == "1":
            if hasattr(self, 'best_config'):
                bench_time = getattr(self, 'bench_time', 0.0)
                print(f"Triton autotuning for function {getattr(self, 'base_fn', self.fn).__name__} "
                      f"finished after {bench_time:.2f}s; best config selected: {self.best_config};")

                if hasattr(self, 'configs_timings') and self.configs_timings:
                    print(f"All config timings for {getattr(self, 'base_fn', self.fn).__name__}:")
                    sorted_timings = sorted(self.configs_timings.items(), key=lambda x: x[1])

                    for i, (config, timing) in enumerate(sorted_timings):
                        status = " (BEST)" if config == self.best_config else ""
                        timing_value = timing[0] if isinstance(timing, list) else timing

                        enable_bench_npu = os.getenv("TRITON_BENCH_METHOD", 'default').lower() == 'npu'
                        if enable_bench_npu:
                            timing_us = timing_value
                        else:
                            timing_us = timing_value * 1000

                        print(f"  Config {i+1}: {config} -> {timing_us:.4f}us{status}")

        return result

    # 应用补丁
    autotuner_module.Autotuner.run = patched_autotuner_run
    autotiling_module.AutoTilingTuner.run = patched_autotiling_run

    print("Triton autotuner patched successfully for detailed output")
    return True


def apply_triton_patches():
    """
    应用所有triton补丁
    """
    if os.getenv("TRITON_PRINT_AUTOTUNING", None) == "1":
        return patch_triton_autotuner()
    return True


# 自动应用补丁（当模块被导入时）
if __name__ != "__main__":
    apply_triton_patches()


if __name__ == "__main__":
    # 测试补丁
    print("Testing Triton autotuner patch...")
    os.environ["TRITON_PRINT_AUTOTUNING"] = "1"
    success = patch_triton_autotuner()
    if success:
        print("Patch applied successfully!")
    else:
        print("Failed to apply patch")
