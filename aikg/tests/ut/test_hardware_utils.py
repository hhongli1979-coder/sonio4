# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
from unittest.mock import patch, mock_open
from ai_kernel_generator.utils.hardware_utils import get_cpu_info, get_hardware_doc


class TestHardwareUtils:
    """测试硬件工具函数"""

    @patch('platform.system')
    @patch('subprocess.run')
    def test_get_cpu_info_linux_success(self, mock_subprocess, mock_system):
        """测试Linux系统成功获取CPU信息"""
        mock_system.return_value = "Linux"
        mock_subprocess.return_value.returncode = 0
        mock_subprocess.return_value.stdout = """Architecture:                    x86_64
CPU(s):                          8
Thread(s) per core:              2
Core(s) per socket:              4
Socket(s):                       1
Model name:                      Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz
CPU MHz:                         2000.000
CPU max MHz:                     4000.000
L1d cache:                       128 KiB
L1i cache:                       128 KiB
L2 cache:                        1 MiB
L3 cache:                        8 MiB
Flags:                           fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht"""

        cpu_info = get_cpu_info()
        assert "# Linux CPU信息" in cpu_info
        assert "Architecture" in cpu_info
        assert "CPU(s)" in cpu_info

    @patch('platform.system')
    @patch('subprocess.run')
    def test_get_cpu_info_darwin_success(self, mock_subprocess, mock_system):
        """测试macOS系统成功获取CPU信息"""
        mock_system.return_value = "Darwin"
        mock_subprocess.return_value.returncode = 0
        mock_subprocess.return_value.stdout = """hw.ncpu: 8
hw.physicalcpu: 4
hw.logicalcpu: 8
hw.cpufrequency: 2000000000
hw.cpufrequency_max: 4000000000
hw.l1dcachesize: 131072
hw.l1icachesize: 131072
hw.l2cachesize: 1048576
hw.l3cachesize: 8388608
machdep.cpu.brand_string: Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz
machdep.cpu.core_count: 4
machdep.cpu.thread_count: 8"""

        cpu_info = get_cpu_info()
        assert "# macOS CPU信息" in cpu_info
        assert "hw.ncpu" in cpu_info
        assert "machdep.cpu.brand_string" in cpu_info

    @patch('platform.system')
    @patch('subprocess.run')
    def test_get_cpu_info_windows_success(self, mock_subprocess, mock_system):
        """测试Windows系统成功获取CPU信息"""
        mock_system.return_value = "Windows"
        mock_subprocess.return_value.returncode = 0
        mock_subprocess.return_value.stdout = """Name=Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz
NumberOfCores=4
NumberOfLogicalProcessors=8
L2CacheSize=1024
L3CacheSize=8192
MaxClockSpeed=2000
Architecture=9
Family=197
Manufacturer=GenuineIntel"""

        cpu_info = get_cpu_info()
        assert "# Windows CPU信息" in cpu_info
        assert "Name=" in cpu_info
        assert "NumberOfCores=" in cpu_info

    @patch('platform.system')
    @patch('subprocess.run')
    def test_get_cpu_info_subprocess_failure(self, mock_subprocess, mock_system):
        """测试子进程执行失败的情况"""
        mock_system.return_value = "Linux"
        mock_subprocess.side_effect = Exception("Subprocess failed")
        
        cpu_info = get_cpu_info()
        assert cpu_info == ""  # 应该返回空字符串

    @patch('platform.system')
    def test_get_cpu_info_unsupported_system(self, mock_system):
        """测试不支持的操作系统"""
        mock_system.return_value = "UnsupportedOS"
        
        cpu_info = get_cpu_info()
        assert cpu_info == ""  # 应该返回空字符串

    @patch('ai_kernel_generator.utils.hardware_utils.get_project_root')
    def test_get_hardware_doc_cpu_backend(self, mock_get_project_root):
        """测试CPU后端的硬件文档获取"""
        with patch('ai_kernel_generator.utils.hardware_utils.get_cpu_info') as mock_get_cpu_info:
            mock_get_cpu_info.return_value = "# CPU Information"
            
            doc = get_hardware_doc("cpu", "any_arch")
            assert doc == "# CPU Information"

    def test_get_hardware_doc_invalid_backend(self):
        """测试无效后端的硬件文档获取"""
        with pytest.raises(ValueError, match="不支持的backend"):
            get_hardware_doc("invalid_backend", "any_arch")

    def test_get_hardware_doc_invalid_architecture(self):
        """测试无效架构的硬件文档获取"""
        with pytest.raises(ValueError, match="不支持的architecture"):
            get_hardware_doc("ascend", "invalid_arch")

    @patch('ai_kernel_generator.utils.hardware_utils.get_project_root')
    @patch('builtins.open', new_callable=mock_open, read_data="# Hardware Documentation")
    def test_get_hardware_doc_success(self, mock_file, mock_get_project_root):
        """测试成功获取硬件文档"""
        mock_get_project_root.return_value = "/mock/project/root"
        
        doc = get_hardware_doc("ascend", "ascend910b4")
        assert doc == "# Hardware Documentation"
        mock_file.assert_called_once()

    @patch('ai_kernel_generator.utils.hardware_utils.get_project_root')
    @patch('builtins.open', side_effect=FileNotFoundError("File not found"))
    def test_get_hardware_doc_file_not_found(self, mock_file, mock_get_project_root):
        """测试硬件文档文件不存在的情况"""
        mock_get_project_root.return_value = "/mock/project/root"
        
        with pytest.raises(ValueError, match="硬件文档不存在"):
            get_hardware_doc("ascend", "ascend910b4")