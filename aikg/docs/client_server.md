# AIKG Client-Server Architecture

This document describes how to use the Client-Server architecture for AI Kernel Generator (AIKG).

## Overview

The AIKG service is now available in a client-server model where:
- The **Server** runs the AIKG core functionality and executes kernel generation
- The **Client** submits tasks to the server and retrieves results
- Verification happens on the server side using local compute resources

## Architecture

```
[Client] <---> [Server (with AIKG Core)] <---> [Local Compute Resources]
```

## Setup

### 1. Install Dependencies

Make sure you have the required dependencies installed:

```bash
pip install -r requirements.txt
```

### 2. Start the Server

使用标准 Python 模块方式启动服务器：

```bash
# 使用默认配置启动（端口 8777）
python -m ai_kernel_generator.server

# 指定主机和端口
python -m ai_kernel_generator.server --host 0.0.0.0 --port 8777
```

The server will start and listen on the specified host and port.

**可用选项：**
- `--host`: 服务器绑定的主机地址 (默认: 0.0.0.0)
- `--port`: 服务器绑定的端口号 (默认: 8777)

### 3. Use the Client

From another machine or process, you can use the client SDK:

```python
from ai_kernel_generator.client.aikg_client import AIKGClient

# Initialize client
client = AIKGClient("http://server-address:8777")

# Submit a task
task_id = client.submit_task(
    op_name="relu",
    task_desc="...",  # Your task description
    dsl="triton",
    framework="torch",
    backend="cuda",
    arch="a100",
    max_rounds=1,
    parallel_num=1
)

# Wait for completion and get result
result = client.wait_for_completion(task_id)
```

## API Endpoints

- `GET /` - Health check and server info
- `POST /api/v1/tasks/submit` - Submit a new task
- `GET /api/v1/tasks/{task_id}/status` - Get task status
- `GET /api/v1/tasks/{task_id}/result` - Get task result (only when completed)
- `GET /api/v1/tasks/list` - List all tasks
- `GET /api/v1/health` - Health check

## Client SDK

The client SDK provides convenient methods to interact with the server:

- `AIKGClient.submit_task()` - Submit a new task
- `AIKGClient.get_task_status()` - Get task status
- `AIKGClient.get_task_result()` - Get task result
- `AIKGClient.wait_for_completion()` - Wait for task completion
- `AIKGClient.health_check()` - Check server health

## Task Schema

When submitting a task, the request body should include:

```json
{
  "op_name": "relu",
  "task_desc": "...",
  "dsl": "triton",
  "framework": "torch",
  "backend": "cuda",
  "arch": "a100",
  "config": {
    "workflow_config_path": "default_workflow.yaml",
    "log_dir": "~/aikg_logs",
    "agent_model_config": {...},
    "database_config": {...},
    "verify_timeout": 300
  },
  "max_rounds": 1,
  "parallel_num": 1,
  "device_list": [0]
}
```

## Example

### Using the Python Module (Recommended)

```python
# Start the server in one terminal
python -m ai_kernel_generator.server

# In another terminal or script, use the client
from ai_kernel_generator.client.aikg_client import AIKGClient

client = AIKGClient("http://localhost:8777")
task_id = client.submit_task(
    op_name="relu",
    task_desc="...",  # Your task description
    dsl="triton",
    framework="torch",
    backend="cuda",
    arch="a100",
    max_rounds=1,
    parallel_num=1
)

result = client.wait_for_completion(task_id)
```

### Using the Example Scripts

See `examples/client_server_example.py` for a complete client-server usage example.

## Notes

- The server needs access to the required compute resources (GPU/NPU) for verification
- Tasks are executed asynchronously in the background
- Task results are kept in memory until the server restarts
- Default timeout for task completion is 1 hour
- Verification happens using the server's local compute resources