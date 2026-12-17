"""
第 2 层：上下文预算管理与安全裁剪器（ContextManager）。

对应 study-plan.md 第 4 章 核心铁律：
> "实现上下文超阈值裁剪/摘要，且【绝对不能拆散】 `tool_use` / `tool_result` 配对！"

为什么这是一道经典面试与工程坑题？
如果你按简单切片 `messages[-6:]` 裁剪历史消息：
- 一旦切点恰好落在 `assistant(tool_use)` 和 `tool(tool_result)` 之间，
- 下一轮发给 OpenAI 或 Anthropic API 时会直接报 HTTP 400：
  `An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'`！

本模块把消息历史切分为**原子交互组（Atomic Turns）**：
- `assistant(带 tool_use)` + 紧随其后的 `tool(tool_result)` 被绑定为一个不可分割的原子组；
- 超出 token 预算时，只压缩/淘汰较早的完整原子组，并将关键信息提炼为一条简洁的上下文摘要消息，
  同时通过 `verify_tool_pairing()` 断言配对不变量 100% 成立！
"""

from __future__ import annotations

from core.tracer import TraceLogger
from core.types import Message


def estimate_message_tokens(msg: Message) -> int:
    """轻量级多语言 Token 估算器（无需强依赖远程词表，中文按 ~1.5 字符/token，英文按 ~4 字符/token）。"""
    total = 6  # 消息角色与结构开销
    for b in msg.blocks:
        if b.type == "text" and b.text:
            total += _estimate_text_tokens(b.text)
        elif b.type == "image":
            # 典型高分辨率 VLM 图像切片开销估算
            total += 900
        elif b.type == "tool_use" and b.tool_call:
            total += 16 + _estimate_text_tokens(b.tool_call.name + str(b.tool_call.arguments))
        elif b.type == "tool_result" and b.tool_result:
            total += 12 + _estimate_text_tokens(b.tool_result.content)
    return total


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    cjk_chars = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef")
    other_chars = len(text) - cjk_chars
    return max(1, int(cjk_chars * 0.85 + other_chars / 3.8))


def group_into_atomic_turns(messages: list[Message]) -> list[list[Message]]:
    """
    将线性消息列表切分为不可拆分的原子交互组：
    - 若某条 assistant 消息包含 tool_use，它与紧随其后的 tool 消息属于同一原子组；
    - 其余单条消息各自构成长度为 1 的原子组。
    """
    groups: list[list[Message]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.role == "assistant" and msg.has_tool_calls():
            turn = [msg]
            i += 1
            while i < n and messages[i].role == "tool":
                turn.append(messages[i])
                i += 1
            groups.append(turn)
        else:
            groups.append([msg])
            i += 1
    return groups


def verify_tool_pairing(messages: list[Message]) -> tuple[bool, str]:
    """
    不变量校验器：验证所有 `tool_use` 都有对应的 `tool_result`，且不存在孤儿 `tool_result`。
    适合作为单元测试与运行时护栏！
    """
    pending_ids: set[str] = set()
    for idx, msg in enumerate(messages):
        if msg.role == "assistant":
            if pending_ids:
                return False, f"第 {idx} 条消息前存在未收到回包的 tool_call_id: {sorted(pending_ids)}"
            for tc in msg.tool_calls:
                pending_ids.add(tc.id)
        elif msg.role == "tool":
            if not pending_ids:
                return False, f"第 {idx} 条消息是孤儿 tool_result，缺少前序 assistant tool_use。"
            for tr in msg.tool_result_items:
                if tr.tool_call_id not in pending_ids:
                    return False, f"第 {idx} 条 tool_result 的 id `{tr.tool_call_id}` 无对应 tool_use。"
                pending_ids.remove(tr.tool_call_id)
        else:
            if pending_ids:
                return False, f"第 {idx} 条 {msg.role} 消息打断了尚未配对的 tool_call_id: {sorted(pending_ids)}"
    if pending_ids:
        return False, f"对话末尾存在未配对的 tool_call_id: {sorted(pending_ids)}"
    return True, "ok"


class ContextManager:
    """上下文窗口预算监控与安全压缩器。"""

    def __init__(
        self,
        token_limit: int = 24_000,
        keep_recent_turns: int = 4,
        tracer: TraceLogger | None = None,
    ):
        self.token_limit = token_limit
        self.keep_recent_turns = max(2, keep_recent_turns)
        self.tracer = tracer

    def estimate_total_tokens(self, messages: list[Message], system: str | None = None) -> int:
        base = _estimate_text_tokens(system or "")
        return base + sum(estimate_message_tokens(m) for m in messages)

    def compact_if_needed(self, messages: list[Message], system: str | None = None) -> list[Message]:
        """当估算 Token 超过预算时，保留首条用户任务 + 最近 N 个完整原子组，将中间历史压缩为结构化摘要。"""
        before_tokens = self.estimate_total_tokens(messages, system)
        if before_tokens <= self.token_limit:
            return messages

        groups = group_into_atomic_turns(messages)
        if len(groups) <= self.keep_recent_turns + 1:
            return messages

        # 始终保留第 1 组（通常是用户的原始漫画页任务描述）和最后 keep_recent_turns 组
        head_group = groups[0]
        middle_groups = groups[1 : -self.keep_recent_turns]
        tail_groups = groups[-self.keep_recent_turns :]

        summary_lines = ["[上下文自动压缩摘要：以下为早期已执行步骤的精简记录]"]
        for turn in middle_groups:
            for msg in turn:
                if msg.role == "assistant":
                    if msg.tool_calls:
                        names = ", ".join(f"{tc.name}({list(tc.arguments.keys())})" for tc in msg.tool_calls)
                        summary_lines.append(f"- Agent 调用工具: {names}")
                    elif msg.text:
                        summary_lines.append(f"- Agent 思考/回复: {msg.text[:160]}")
                elif msg.role == "tool":
                    for tr in msg.tool_result_items:
                        status = "ERROR" if tr.is_error else "OK"
                        summary_lines.append(f"  -> 工具返回 [{tr.tool_name}/{status}]: {tr.content[:140]}")
                elif msg.role == "user":
                    summary_lines.append(f"- 用户补充: {msg.text[:160]}")

        compacted: list[Message] = []
        compacted.extend(head_group)
        compacted.append(Message.user("\n".join(summary_lines)))
        for turn in tail_groups:
            compacted.extend(turn)

        # 运行时强断言：保证裁剪后配对不变量绝对不破坏
        ok, reason = verify_tool_pairing(compacted)
        if not ok:
            raise RuntimeError(f"ContextManager 裁剪破坏了工具配对不变量: {reason}")

        after_tokens = self.estimate_total_tokens(compacted, system)
        if self.tracer:
            self.tracer.log(
                "context_compact",
                {
                    "before_messages": len(messages),
                    "after_messages": len(compacted),
                    "before_tokens_est": before_tokens,
                    "after_tokens_est": after_tokens,
                    "dropped_turns": len(middle_groups),
                },
            )
        return compacted
