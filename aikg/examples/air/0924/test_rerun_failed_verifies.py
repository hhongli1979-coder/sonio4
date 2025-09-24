#!/usr/bin/env python3
"""Pytest entrypoint for rerunning failed verify scripts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

PYTHON_EXECUTABLE = Path('/home/zwx/miniconda3/bin/python')
VERIFY_MARK = pytest.mark.verify_rerun

def _run_verify(script: Path) -> None:
    """Execute a verify script and fail if the subprocess exits with non-zero return code."""
    cmd = [str(PYTHON_EXECUTABLE), str(script)]
    subprocess.run(cmd, check=True)

@VERIFY_MARK
def test_aikg_kernelbench_42_max_pooling_2d():
    _run_verify(Path('/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_42_max_pooling_2d/Itask_23_S01_verify/verify_aikg_kernelbench_42_max_pooling_2d.py'))

@VERIFY_MARK
def test_aikg_kernelbench_43_max_pooling_3d():
    _run_verify(Path('/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_43_Max_Pooling_3D/Itask_24_S01_verify/verify_aikg_kernelbench_43_Max_Pooling_3D.py'))

@VERIFY_MARK
def test_aikg_kernelbench_44_average_pooling_1d():
    _run_verify(Path('/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_44_average_pooling_1d/Itask_25_S01_verify/verify_aikg_kernelbench_44_average_pooling_1d.py'))

@VERIFY_MARK
def test_aikg_kernelbench_45_average_pooling_2d():
    _run_verify(Path('/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_45_average_pooling_2d/Itask_26_S01_verify/verify_aikg_kernelbench_45_average_pooling_2d.py'))

@VERIFY_MARK
def test_aikg_kernelbench_49_max_reduction_over_a_dimension():
    _run_verify(Path('/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_49_max_reduction_over_a_dimension/Itask_30_S01_verify/verify_aikg_kernelbench_49_max_reduction_over_a_dimension.py'))

@VERIFY_MARK
def test_aikg_kernelbench_50_product_reduction_over_a_dimension():
    _run_verify(Path('/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_50_product_reduction_over_a_dimension/Itask_31_S01_verify/verify_aikg_kernelbench_50_product_reduction_over_a_dimension.py'))

@VERIFY_MARK
def test_aikg_kernelbench_91_cumsum_reverse():
    _run_verify(Path('/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_91_cumsum_reverse/Itask_38_S01_verify/verify_aikg_kernelbench_91_cumsum_reverse.py'))
