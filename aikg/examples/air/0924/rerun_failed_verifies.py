#!/usr/bin/env python3
"""Rerun failed verify scripts."""

from __future__ import annotations

import subprocess
import sys

COMMANDS = [
#    ['/home/zwx/miniconda3/bin/python', '/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_42_max_pooling_2d/Itask_23_S01_verify/verify_aikg_kernelbench_42_max_pooling_2d.py'],
#    ['/home/zwx/miniconda3/bin/python', '/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_43_Max_Pooling_3D/Itask_24_S01_verify/verify_aikg_kernelbench_43_Max_Pooling_3D.py'],
#    ['/home/zwx/miniconda3/bin/python', '/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_44_average_pooling_1d/Itask_25_S01_verify/verify_aikg_kernelbench_44_average_pooling_1d.py'],
#    ['/home/zwx/miniconda3/bin/python', '/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_45_average_pooling_2d/Itask_26_S01_verify/verify_aikg_kernelbench_45_average_pooling_2d.py'],
#    ['/home/zwx/miniconda3/bin/python', '/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_49_max_reduction_over_a_dimension/Itask_30_S01_verify/verify_aikg_kernelbench_49_max_reduction_over_a_dimension.py'],
    ['/home/zwx/miniconda3/bin/python', '/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_50_product_reduction_over_a_dimension/Itask_31_S01_verify/verify_aikg_kernelbench_50_product_reduction_over_a_dimension.py'],
    ['/home/zwx/miniconda3/bin/python', '/home/zwx/air/akg/aikg/examples/air/task_logs_20250923_231319/aikg_kernelbench_91_cumsum_reverse/Itask_38_S01_verify/verify_aikg_kernelbench_91_cumsum_reverse.py'],
]

def main() -> int:
    for cmd in COMMANDS:
        printable = ' '.join(cmd)
        print(f'Running: {printable}')
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f'Command failed with return code {result.returncode}', file=sys.stderr)
            return result.returncode
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
