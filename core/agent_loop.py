"""
第 2 层：零框架纯手写 ReAct AgentLoop（核心控制环）。

对应 study-plan.md 第 2 章：
> "无框架手写 AgentLoop（含最大步数/token 熔断 + 多工具回包配对 + 死循环检测）"
> "判断标准：能说清楚你的循环在什么条件下一定终止，以及死循环时的兜底是什么。"

本文件刻意保持高度透明与精炼，你可以逐行追踪一次工具调用从：
  LLM 产生 `tool_use` -> 循环检测 -> ToolRegistry 执行 -> `tool_result` 配对回灌 -> ContextManager 安全裁剪 -> 下一轮推理
的完整生命周期！

显式终止条件（Guaranteed Termination — 缺一不可）：
1. `StopReason.END_TURN` 且无 `tool_calls` -> 正常完成退出
2. `step >= max_steps` -> 步数上限熔断
3. `total_usage.total_tokens >= max_total_tokens` -> Token 预算熔断
4. `consecutive_tool_errors >= max_consecutive_tool_errors` -> 工具连续报错熔断
5. `duplicate_call_streak >= 2` -> 死循环（重复调用同一工具与相同参数）拦截自愈/熔断
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from core.context_manager import ContextManager, verify_tool_pairing
from core.llm_client import ModelClient
from core.tool_registry import ToolRegistry
from core.tracer import TraceLogger
from core.types import Message, StopReason, ToolCall, ToolResult, Usage


@dataclass
class AgentRunResult:
    """一次 AgentLoop 运行的完整结构化结果（便于上层编排与 Eval 统计）。"""

    final_text: str
    messages: list[Message]
    steps: int
    tool_calls_count: int
    tool_errors_count: int
    usage: Usage = field(default_factory=Usage)
    termination_reason: str = "completed"
    succeeded: bool = True


class ReActAgentLoop:
    """纯净、可读、带完备熔断机制的 ReAct 智能体循环引擎。"""

    def __init__(
        self,
        llm: ModelClient,
        tools: ToolRegistry,
        *,
        system_prompt: str,
        max_steps: int = 12,
        max_total_tokens: int = 60_000,
        max_consecutive_tool_errors: int = 3,
        context_manager: ContextManager | None = None,
        tracer: TraceLogger | None = None,
        agent_name: str = "react_agent",
    ):
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_total_tokens = max_total_tokens
        self.max_consecutive_tool_errors = max_consecutive_tool_errors
        self.context_manager = context_manager or ContextManager(tracer=tracer)
        self.tracer = tracer
        self.agent_name = agent_name

    def run(
        self,
        initial_user_message: Message | str,
        *,
        existing_messages: list[Message] | None = None,
    ) -> AgentRunResult:
        messages: list[Message] = list(existing_messages or [])
        if isinstance(initial_user_message, str):
            messages.append(Message.user(initial_user_message))
        else:
            messages.append(initial_user_message)

        total_usage = Usage()
        steps = 0
        tool_calls_count = 0
        tool_errors_count = 0
        consecutive_tool_errors = 0
        seen_call_signatures: dict[str, int] = {}
        llm_tool_schemas = self.tools.to_llm_tools()

        while steps < self.max_steps:
            steps += 1

            # 1) 上下文预算检查与安全裁剪（保证不拆散 tool_use / tool_result 配对）
            messages = self.context_manager.compact_if_needed(messages, self.system_prompt)
            paired_ok, pair_err = verify_tool_pairing(messages)
            if not paired_ok:
                raise RuntimeError(f"发送给模型前配对不变量校验失败: {pair_err}")

            # 2) Token 预算熔断检查
            if total_usage.total_tokens >= self.max_total_tokens:
                return AgentRunResult(
                    final_text=self._extract_last_assistant_text(messages),
                    messages=messages,
                    steps=steps - 1,
                    tool_calls_count=tool_calls_count,
                    tool_errors_count=tool_errors_count,
                    usage=total_usage,
                    termination_reason="max_tokens_budget_exceeded",
                    succeeded=False,
                )

            # 3) 调用模型决策下一步（思考 / 工具调用 / 最终答复）
            response = self.llm.chat(
                messages,
                system=self.system_prompt,
                tools=llm_tool_schemas if llm_tool_schemas else None,
                tag=f"{self.agent_name}.step_{steps}",
            )
            total_usage.add(response.usage)
            messages.append(response.message)

            # 4) 终止条件检查：如果没有工具调用，代表模型给出最终结论
            if not response.message.has_tool_calls() or response.stop_reason != StopReason.TOOL_USE:
                return AgentRunResult(
                    final_text=response.message.text,
                    messages=messages,
                    steps=steps,
                    tool_calls_count=tool_calls_count,
                    tool_errors_count=tool_errors_count,
                    usage=total_usage,
                    termination_reason="completed",
                    succeeded=True,
                )

            # 5) 执行本轮全部工具调用，并严格 1:1 收集 ToolResult（支持单轮多工具并行调用！）
            batch_results: list[ToolResult] = []
            batch_had_error = False
            loop_detected = False

            for tc in response.message.tool_calls:
                tool_calls_count += 1
                sig = _call_signature(tc)
                seen_call_signatures[sig] = seen_call_signatures.get(sig, 0) + 1

                # 死循环检测：完全相同的工具+参数重复超过 2 次，直接拦截并提醒模型换策略
                if seen_call_signatures[sig] >= 3:
                    loop_detected = True
                    batch_had_error = True
                    tool_errors_count += 1
                    batch_results.append(
                        ToolResult(
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            content=(
                                f"[LOOP_GUARD_TRIGGERED] 检测到你已使用完全相同的参数第 {seen_call_signatures[sig]} 次"
                                f"重复调用 `{tc.name}`！禁止陷入死循环，请立即基于已有信息给出最终结果或更换参数。"
                            ),
                            is_error=True,
                        )
                    )
                    continue

                res = self.tools.execute(tc)
                if res.is_error:
                    batch_had_error = True
                    tool_errors_count += 1
                batch_results.append(res)

            # 将配对好的工具结果以单条 role="tool" 消息回灌上下文
            messages.append(Message.tool_results(batch_results))

            if batch_had_error:
                consecutive_tool_errors += 1
            else:
                consecutive_tool_errors = 0

            # 6) 连续工具失败熔断 / 死循环强制收口
            if consecutive_tool_errors >= self.max_consecutive_tool_errors:
                # 给模型最后一次无工具收口机会，汇总已有进展而非直接崩溃
                messages.append(
                    Message.user(
                        "[系统熔断通知] 工具已连续报错达到上限（或触发死循环保护）。"
                        "请停止调用工具，立即基于当前已掌握的信息输出最佳最终结果。"
                    )
                )
                final_resp = self.llm.chat(
                    messages,
                    system=self.system_prompt,
                    tools=None,
                    tag=f"{self.agent_name}.circuit_breaker_final",
                )
                total_usage.add(final_resp.usage)
                messages.append(final_resp.message)
                return AgentRunResult(
                    final_text=final_resp.message.text,
                    messages=messages,
                    steps=steps,
                    tool_calls_count=tool_calls_count,
                    tool_errors_count=tool_errors_count,
                    usage=total_usage,
                    termination_reason="loop_guard_breaker" if loop_detected else "consecutive_tool_errors_breaker",
                    succeeded=False,
                )

        # 7) 步数上限兜底：强制无工具收敛输出，保证调用方拿到可读文本
        messages.append(
            Message.user(
                f"[系统步数熔断] 已达到最大执行步数 {self.max_steps}。请不再调用工具，立即输出最终结果。"
            )
        )
        final_resp = self.llm.chat(
            messages,
            system=self.system_prompt,
            tools=None,
            tag=f"{self.agent_name}.max_steps_final",
        )
        total_usage.add(final_resp.usage)
        messages.append(final_resp.message)
        return AgentRunResult(
            final_text=final_resp.message.text,
            messages=messages,
            steps=steps,
            tool_calls_count=tool_calls_count,
            tool_errors_count=tool_errors_count,
            usage=total_usage,
            termination_reason="max_steps_reached",
            succeeded=False,
        )

    @staticmethod
    def _extract_last_assistant_text(messages: list[Message]) -> str:
        for msg in reversed(messages):
            if msg.role == "assistant" and msg.text:
                return msg.text
        return ""


def _call_signature(tc: ToolCall) -> str:
    payload = json.dumps({"name": tc.name, "args": tc.arguments}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()
