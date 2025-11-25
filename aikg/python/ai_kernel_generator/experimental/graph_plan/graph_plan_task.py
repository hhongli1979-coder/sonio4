# Copyright 2025 Huawei Technologies Co., Ltd

import json
import logging
import asyncio
from typing import Optional, Dict, Any, Tuple, List

from ai_kernel_generator.core.task import Task
from .graph_plan_agent import GraphPlanAgent
from ai_kernel_generator.core.verifier.kernel_verifier import KernelVerifier


logger = logging.getLogger(__name__)


class GraphPlanTask(Task):
    """
    GraphPlan 专用 Task：
    - 通过 workflow 加入新的 agent 名称：graph_plan
    - 复用基础 Task 的运行机制，但在初始化时增加 GraphPlanAgent
    - 使用 KernelVerifier 验证生成的代码
    """

    def _init_agents_from_workflow(self):
        """根据workflow.yaml配置动态初始化需要的agents（扩展 graph_plan）"""
        agent_names = set(self.conductor.agent_info.keys())
        self.agents = {}

        # graph_plan agent（核心agent）
        if 'graph_plan' in agent_names:
            self.graph_plan = GraphPlanAgent(
                op_name=self.op_name,
                task_desc=self.task_desc,
                dsl=self.dsl,
                framework=self.framework,
                backend=self.backend,
                arch=self.arch,
                workflow_config_path=self.workflow_config_path,
                config=self.config,
            )
            self.agents['graph_plan'] = self.graph_plan

        # 复用已有 KernelVerifier
        if 'verifier' in agent_names:
            self.verifier = KernelVerifier(
                self.op_name,
                self.task_desc,
                self.task_id,
                self.framework,
                self.dsl,
                self.backend,
                self.arch,
                config=self.config,
            )
            self.agents['verifier'] = self.verifier

    async def run(self, init_task_info: Optional[Dict[str, Any]] = None) -> Tuple[str, bool, dict]:
        """
        重写run方法以支持graph_plan agent
        
        Args:
            init_task_info: 初始任务信息字典，包含初始代码等
            
        Returns:
            Tuple[str, bool, dict]: (算子名称, 是否成功, 任务信息)
        """
        try:
            # 初始化conductor
            self.init_conductor(init_task_info)

            # 获取首个agent（通过yaml配置）
            current_agent = self.conductor.start_agent

            while current_agent != "finish":
                logger.info(f"Task {self.task_id}, op_name: {self.op_name}, current_agent: {current_agent}")
                try:
                    if current_agent == "graph_plan":
                        graph_plan = self.get_agent('graph_plan')
                        
                        graph_plan_res, graph_plan_prompt, graph_plan_reasoning = await graph_plan.run(
                            task_info=self.conductor.task_info
                        )
                        self.conductor.record_agent_execution(
                            agent_name="graph_plan",
                            result=graph_plan_res,
                            prompt=graph_plan_prompt,
                            reasoning=graph_plan_reasoning
                        )
                        
                    elif current_agent == "verifier":
                        device_id = await self.device_pool.acquire_device()
                        try:
                            current_step = len(self.conductor.trace.trace_list)
                            loop = asyncio.get_running_loop()
                            
                            # 如果有graph_plan生成的代码，更新verifier的framework_code
                            if "graph_plan_code" in self.conductor.task_info:
                                self.verifier.framework_code = self.conductor.task_info["graph_plan_code"]
                            
                            # 传递task_info
                            verify_res, verify_log = await loop.run_in_executor(
                                None,
                                self.verifier.run,
                                self.conductor.task_info, current_step, device_id
                            )
                            
                            self.conductor.record_agent_execution(
                                agent_name="verifier",
                                result=str(verify_res),
                                error_log=verify_log
                            )
                        finally:
                            await self.device_pool.release_device(device_id)
                    else:
                        raise ValueError(f"Unsupported agent: {current_agent}")

                    # 获取下一个agent
                    next_agent = await self.conductor.get_next_agent()
                    current_agent = next_agent

                except Exception as agent_error:
                    logger.error(f"Agent {current_agent} execution failed: {agent_error}")
                    logger.error(f"Error type: {type(agent_error).__name__}")
                    logger.error(f"Full error details: {repr(agent_error)}")

                    self.conductor.record_agent_execution(
                        agent_name=current_agent,
                        result=f"ERROR: Agent execution failed: {str(agent_error)}",
                        error_log=str(agent_error)
                    )
                    return self.op_name, False, self.conductor.task_info

            # 获取最终结果
            final_success = self.conductor.task_info.get('verifier_result', False)
            return self.op_name, final_success, self.conductor.task_info

        except Exception as e:
            logger.error(f"Task {self.task_id} failed: {e}")
            return self.op_name, False, self.conductor.task_info


