"""第 1/2/3 层通用 Agent 引擎单元测试（对应 study-plan.md 第 1~6 章关键不变量）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.settings import ModelEndpointConfig
from core.agent_loop import ReActAgentLoop
from core.checkpoint import CheckpointStore
from core.context_manager import ContextManager, verify_tool_pairing
from core.guardrails import MangaGuardrails
from core.llm_client import ModelClient
from core.tool_registry import ToolRegistry, ToolSpec
from core.tracer import TraceLogger, load_trace, redact_secrets
from core.types import LLMResponse, Message, StopReason, ToolCall, ToolResult, ToolRiskLevel, Usage


def test_trace_redacts_secrets_and_data_uris(tmp_path: Path) -> None:
    tracer = TraceLogger(tmp_path / "traces", run_id="test_redact")
    tracer.log(
        "test_event",
        {
            "api_key": "sk-super-secret-value-1234567890",
            "note": "Authorization: Bearer sk-anothersecret1234567890",
            "raw": "data:image/png;base64," + ("A" * 9000),
        },
    )
    events = load_trace(tracer.trace_path)
    payload = events[-1]["payload"]
    assert payload["api_key"] == "<REDACTED>"
    assert "sk-anothersecret" not in payload["note"]
    assert payload["raw"].startswith("<REDACTED_DATA_URI")

    # 独立脱敏函数校验
    assert redact_secrets("key is sk-1234567890abcdef") == "key is <REDACTED_SECRET>"


def test_context_manager_preserves_tool_pairing_on_compaction() -> None:
    """核心铁律测试：上下文触发裁剪后，绝对不得拆散任何 tool_use / tool_result 配对！"""
    msgs: list[Message] = [Message.user("初始任务：翻译第 1 页漫画")]
    for i in range(8):
        tc1 = ToolCall(id=f"c_{i}_a", name="glossary_lookup", arguments={"query": f"term_{i}"})
        tc2 = ToolCall(id=f"c_{i}_b", name="sfx_lookup", arguments={"kana": "ドキドキ"})
        msgs.append(Message.assistant(f"第 {i} 步查询" + "字" * 200, tool_calls=[tc1, tc2]))
        msgs.append(
            Message.tool_results([
                ToolResult(tool_call_id=tc1.id, tool_name=tc1.name, content="结果" * 200),
                ToolResult(tool_call_id=tc2.id, tool_name=tc2.name, content="结果" * 200),
            ])
        )

    assert verify_tool_pairing(msgs)[0] is True

    cm = ContextManager(token_limit=800, keep_recent_turns=2)
    compacted = cm.compact_if_needed(msgs, system="你是翻译专家")

    assert len(compacted) < len(msgs)
    ok, reason = verify_tool_pairing(compacted)
    assert ok, f"裁剪破坏了配对不变量: {reason}"
    # 确认首条用户任务和压缩摘要都在
    assert compacted[0].text.startswith("初始任务")
    assert "上下文自动压缩摘要" in compacted[1].text


def test_tool_registry_sandbox_truncation_hitl_and_dry_run(tmp_path: Path) -> None:
    approved_calls: list[str] = []

    def deny_all(spec: ToolSpec, args: dict) -> bool:
        approved_calls.append(spec.name)
        return False

    reg = ToolRegistry(
        workspace_root=tmp_path,
        default_max_output_chars=80,
        require_approval_for_high_risk=True,
        approval_callback=deny_all,
    )

    # 1. 沙箱越权拦截
    with pytest.raises(PermissionError):
        reg.resolve_sandboxed_path("../../Windows/System32/drivers/etc/hosts")

    # 2. 超长输出自动截断
    reg.register(
        ToolSpec(
            name="huge_read",
            description="returns huge output",
            input_schema={"type": "object", "properties": {}},
            handler=lambda: "X" * 500,
            risk_level=ToolRiskLevel.LOW,
        )
    )
    res = reg.execute(ToolCall(id="t1", name="huge_read", arguments={}))
    assert not res.is_error
    assert res.truncated is True
    assert "输出已截断" in res.content

    # 3. 高危工具 HITL 审批拒绝
    reg.register(
        ToolSpec(
            name="danger_delete",
            description="destructive",
            input_schema={"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
            handler=lambda target: f"deleted {target}",
            risk_level=ToolRiskLevel.HIGH,
        )
    )
    res_hi = reg.execute(ToolCall(id="t2", name="danger_delete", arguments={"target": "raw.png"}))
    assert res_hi.is_error is True
    assert "APPROVAL_DENIED" in res_hi.content
    assert "danger_delete" in approved_calls

    # 4. 参数校验可行动报错
    res_bad = reg.execute(ToolCall(id="t3", name="danger_delete", arguments={}))
    assert res_bad.is_error is True
    assert "INVALID_ARGUMENTS" in res_bad.content


def test_agent_loop_detects_infinite_loop_and_breaks(tmp_path: Path) -> None:
    """诱导死循环边界测试：模型反复用完全相同参数调用同一工具时，AgentLoop 必须触发熔断并安全收口！"""
    call_count = 0

    def stubborn_mock(messages, tools, system) -> LLMResponse:
        nonlocal call_count
        call_count += 1
        if tools is None:
            return LLMResponse(
                message=Message.assistant("收到熔断通知，基于已有信息输出兜底结果。"),
                stop_reason=StopReason.END_TURN,
                usage=Usage(input_tokens=50, output_tokens=20, total_tokens=70),
            )
        return LLMResponse(
            message=Message.assistant(
                "再查一次",
                tool_calls=[ToolCall(id=f"loop_{call_count}", name="echo", arguments={"x": "same"})],
            ),
            stop_reason=StopReason.TOOL_USE,
            usage=Usage(input_tokens=50, output_tokens=20, total_tokens=70),
        )

    reg = ToolRegistry(workspace_root=tmp_path)
    reg.register(
        ToolSpec(
            name="echo",
            description="echo",
            input_schema={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
            handler=lambda x: {"echo": x},
        )
    )
    llm = ModelClient(ModelEndpointConfig(provider="mock"), mock_handler=stubborn_mock)
    loop = ReActAgentLoop(
        llm=llm,
        tools=reg,
        system_prompt="test",
        max_steps=10,
        max_consecutive_tool_errors=2,
    )
    result = loop.run("触发死循环测试")
    assert result.succeeded is False
    assert result.termination_reason in ("loop_guard_breaker", "consecutive_tool_errors_breaker")
    assert "兜底结果" in result.final_text


def test_checkpoint_atomic_save_and_load(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "ckpt")
    store.save("job_001", {"series_name": "星影", "total_pages": 3, "completed_pages": [{"page_index": 1}]})
    assert store.exists("job_001")
    loaded = store.load("job_001")
    assert loaded is not None
    assert loaded["series_name"] == "星影"
    assert len(loaded["completed_pages"]) == 1


def test_guardrails_catches_kana_leak_meta_leak_and_glossary_mismatch() -> None:
    gr = MangaGuardrails()
    report = gr.check_translations(
        [
            {"id": "r01", "source_text": "星影流の技だ！", "translated_text": "这是星影派の招式！"},
            {"id": "r02", "source_text": "行くぞ", "translated_text": "翻译：我们走吧"},
        ],
        glossary={"星影流": "星影流"},
    )
    assert report.passed is False
    rules = {v.rule for v in report.violations}
    assert "kana_leak" in rules
    assert "glossary_mismatch" in rules
    assert "meta_text_leak" in rules
