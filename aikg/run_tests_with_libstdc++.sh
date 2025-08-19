#!/bin/bash

# 设置环境变量
source env.sh

# 使用LD_PRELOAD解决libstdc++版本不匹配问题
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

# 运行测试
python -m pytest "$@"