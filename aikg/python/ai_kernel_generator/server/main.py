"""AIKG Server - Main FastAPI application with enhanced functionality"""

import asyncio
import logging
import json
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from typing import Dict, Any, Optional
from pydantic import BaseModel
import os

from ai_kernel_generator.server.task_manager import TaskManager, TaskStatus
from ai_kernel_generator.core.task import Task
from ai_kernel_generator.core.async_pool.device_pool import DevicePool
from ai_kernel_generator.core.async_pool.task_pool import TaskPool
from ai_kernel_generator.config.config_validator import load_config
from ai_kernel_generator.core.evolve import evolve
from ai_kernel_generator import get_project_root
from pathlib import Path

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AIKG Server",
    description="AI Kernel Generator Server for Client-Server Architecture",
    version="0.1.0"
)

# Global task manager instance
task_manager = TaskManager()

# Note: DEFAULT_CONFIG is no longer needed as we use load_config() to load proper configs


class TaskSubmitRequest(BaseModel):
    op_name: str
    task_desc: str
    dsl: str
    framework: str
    backend: str
    arch: str
    device_id: Optional[int] = 0  # Single device for single task
    workflow: Optional[str] = "default_workflow"  # Workflow to use (only for normal process)
    process_type: Optional[str] = "normal"  # Process type: "normal" or "evolve"


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Middleware to log all requests"""
    logger.info(f"Request: {request.method} {request.url}")
    response = await call_next(request)
    return response


@app.get("/")
async def root():
    return {
        "message": "Welcome to AIKG Server", 
        "status": "running",
        "api_docs": "/docs",
        "redoc": "/redoc"
    }


@app.post("/api/v1/tasks/submit")
async def submit_task(request: TaskSubmitRequest, background_tasks: BackgroundTasks):
    """Submit a new AIKG task"""
    try:
        # Convert request to dict
        task_data = request.dict()
        
        # Create task in task manager
        task_id = await task_manager.create_task(task_data)
        
        # Add task execution to background
        background_tasks.add_task(execute_aikg_task, task_id, task_data)
        
        logger.info(f"Task {task_id} submitted for op_name: {request.op_name}")
        
        return {
            "task_id": task_id,
            "status": "submitted",
            "message": "Task submitted successfully",
            "op_name": request.op_name
        }
    except Exception as e:
        logger.error(f"Error submitting task: {e}")
        raise HTTPException(status_code=500, detail=f"Error submitting task: {str(e)}")


async def execute_aikg_task(task_id: str, task_data: Dict[str, Any]):
    """Execute AIKG task in background (supports both normal and evolve processes)"""
    try:
        logger.info(f"Starting execution of task: {task_id}")
        
        # Update task status to running
        await task_manager.update_task_status(task_id, TaskStatus.RUNNING)
        
        # Extract parameters from task_data
        op_name = task_data["op_name"]
        task_desc = task_data["task_desc"]
        dsl = task_data["dsl"]
        framework = task_data["framework"] 
        backend = task_data["backend"]
        arch = task_data["arch"]
        device_id = task_data.get("device_id", 0)
        workflow = task_data.get("workflow", "default_workflow")
        process_type = task_data.get("process_type", "normal")
        
        logger.info(f"Task {task_id} - Running task for {op_name} using {dsl} on {backend}/{arch}")
        logger.info(f"Task {task_id} - Process type: {process_type}, Device: {device_id}")
        if process_type == "normal":
            logger.info(f"Task {task_id} - Workflow: {workflow}")
        
        # Initialize device pool
        device_pool = DevicePool([device_id])
        
        # Execute based on process type
        if process_type == "evolve":
            # Evolve process - use vllm evolve config
            # Construct config path: vllm_{dsl}_evolve_config.yaml
            config_path = Path(get_project_root()) / "config" / f"vllm_{dsl}_evolve_config.yaml"
            
            if not config_path.exists():
                raise ValueError(f"Evolve config file not found: {config_path}. "
                               f"Please ensure vllm_{dsl}_evolve_config.yaml exists in config directory.")
            
            # Load evolve config using config_path
            config = load_config(config_path=str(config_path))
            
            logger.info(f"Task {task_id} - Using evolve config: {config_path}")
            
            # Default evolve parameters (similar to EvolveConfig defaults)
            max_rounds = 5
            parallel_num = 4
            num_islands = 1
            migration_interval = 0
            elite_size = 0
            parent_selection_prob = 0.5
            
            logger.info(f"Task {task_id} - Evolve parameters: max_rounds={max_rounds}, parallel_num={parallel_num}, "
                       f"num_islands={num_islands}, migration_interval={migration_interval}, "
                       f"elite_size={elite_size}, parent_selection_prob={parent_selection_prob}")
            
            # Initialize task pool with parallel_num
            task_pool = TaskPool(max_concurrency=parallel_num)
            
            # Execute evolve process (no workflow parameter needed)
            evolution_result = await evolve(
                op_name=op_name,
                task_desc=task_desc,
                dsl=dsl,
                framework=framework,
                backend=backend,
                arch=arch,
                config=config,
                device_pool=device_pool,
                task_pool=task_pool,
                max_rounds=max_rounds,
                parallel_num=parallel_num,
                num_islands=num_islands,
                migration_interval=migration_interval,
                elite_size=elite_size,
                parent_selection_prob=parent_selection_prob
            )
            
            # Process evolve result
            # Evolve result format contains: best_implementations, total_tasks, successful_tasks, etc.
            best_impls = evolution_result.get("best_implementations", [])
            
            # Extract statistics from evolution_result
            statistics = {
                "total_tasks": evolution_result.get("total_tasks", 0),
                "successful_tasks": evolution_result.get("successful_tasks", 0),
                "success_rate": evolution_result.get("final_success_rate", 0.0),
                "best_success_rate": evolution_result.get("best_success_rate", 0.0),
                "total_rounds": evolution_result.get("total_rounds", 0)
            }
            
            # Get the best result if available
            if best_impls and len(best_impls) > 0:
                best_impl = best_impls[0]
                # Extract task info from best implementation
                task_info = best_impl.get("task_info", {})
                
                result = {
                    "op_name": op_name,
                    "success": True,
                    "process_type": "evolve",
                    "evolution_result": evolution_result,
                    "statistics": statistics,
                    "best_implementation": best_impl,
                    "storage_dir": task_info.get("storage_dir", evolution_result.get("storage_dir", "")),
                    "impl_code": task_info.get("coder_code", best_impl.get("impl_code", "")),
                    "verifier_result": task_info.get("verifier_result", False),
                    "verifier_error": task_info.get("verifier_error", ""),
                    "profile": best_impl.get("profile", task_info.get("profile", {}))
                }
            else:
                result = {
                    "op_name": op_name,
                    "success": False,
                    "process_type": "evolve",
                    "evolution_result": evolution_result,
                    "statistics": statistics,
                    "storage_dir": evolution_result.get("storage_dir", ""),
                    "error": "No successful implementation found in evolution process"
                }
        else:
            # Normal process (default)
            # Load proper config based on dsl (includes all agent configs and doc paths)
            config = load_config(dsl)
            
            task_pool = TaskPool(max_concurrency=1)
            
            # Create and execute single task
            task = Task(
                op_name=op_name,
                task_desc=task_desc,
                task_id=task_id,
                dsl=dsl,
                backend=backend,
                arch=arch,
                config=config,
                device_pool=device_pool,
                framework=framework,
                workflow=workflow
            )
            
            task_pool.create_task(task.run)
            results = await task_pool.wait_all()
            
            # Process result
            if results and len(results) > 0:
                op_name_result, success, task_info = results[0]
                
                result = {
                    "op_name": op_name_result,
                    "success": success,
                    "process_type": "normal",
                    "task_info": task_info,
                    "storage_dir": task_info.get("storage_dir", ""),
                    "impl_code": task_info.get("coder_code", ""),
                    "verifier_result": task_info.get("verifier_result", False),
                    "verifier_error": task_info.get("verifier_error", ""),
                    "profile": task_info.get("profile", {})
                }
            else:
                result = {
                    "op_name": op_name,
                    "success": False,
                    "process_type": "normal",
                    "error": "No result returned from task execution"
                }
        
        # Update task status with result
        await task_manager.update_task_status(task_id, TaskStatus.COMPLETED, result=result)
        
        logger.info(f"Task {task_id} completed successfully with success={result.get('success', False)}")
    except Exception as e:
        logger.error(f"Task {task_id} failed: {e}")
        import traceback
        error_msg = f"{type(e).__name__}: {str(e)}"
        error_trace = traceback.format_exc()
        logger.error(f"Traceback: {error_trace}")
        await task_manager.update_task_status(task_id, TaskStatus.FAILED, error=error_msg)


@app.get("/api/v1/tasks/{task_id}/status")
async def get_task_status(task_id: str):
    """Get the status of a task"""
    status_info = await task_manager.get_task_status(task_id)
    if not status_info:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return status_info


@app.get("/api/v1/tasks/{task_id}/result")
async def get_task_result(task_id: str):
    """Get the result of a completed task"""
    status_info = await task_manager.get_task_status(task_id)
    if not status_info:
        raise HTTPException(status_code=404, detail="Task not found")
    
    if status_info["status"] == "failed":
        raise HTTPException(status_code=500, detail=status_info.get("error", "Task failed"))
    elif status_info["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Task not completed yet. Current status: {status_info['status']}")
    
    return status_info.get("result")


@app.get("/api/v1/tasks/list")
async def list_tasks():
    """List all tasks"""
    tasks = []
    for task_id, task_info in task_manager.tasks.items():
        tasks.append({
            "task_id": task_info.task_id,
            "op_name": task_info.task_data.get("op_name", "unknown"),
            "status": task_info.status.value,
            "created_at": task_info.created_at.isoformat(),
            "updated_at": task_info.updated_at.isoformat()
        })
    return {"tasks": tasks}


@app.get("/api/v1/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "AIKG Server is running"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)