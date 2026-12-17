"""
第 2 层：工具工程核心（ToolRegistry）。

对应 study-plan.md 第 3 章 & Anthropic《Writing effective tools for agents》：
1. 命名空间规范：所有工具采用 `<domain>_<action>` 命名（如 `glossary_lookup`、`layout_check_budget`），
   避免重名与语义模糊（同时兼容 OpenAI 函数名正则 `^[a-zA-Z0-9_-]+$`）。
2. 面向 Agent 上下文预算设计：
   - 任何工具返回值超过 `output_max_chars` 自动截断，并附带可行动提示（告诉模型如何用更精确的过滤/分页参数缩小结果）。
3. 可行动报错（Actionable Errors）：
   - 绝不把冰冷的 Python traceback 丢给模型；而是返回结构化错误 + 修复建议（如"参数缺失 X，可选值有 A/B/C"）。
4. 风险分级 + HITL（人在回路）+ dry-run：
   - `LOW`：直接执行
   - `MEDIUM`：记录审计日志，支持 `dry_run` 预览
   - `HIGH`：执行前强制触发 `approval_callback`（人工确认），拒绝时礼貌告知模型而非崩溃。
5. 目录沙箱（Workspace Sandbox）：
   - 提供 `resolve_sandboxed_path`，拦截 `../../` 越权路径穿越。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from core.tracer import TraceLogger
from core.types import ToolCall, ToolResult, ToolRiskLevel


class SandboxViolationError(PermissionError):
    """试图访问沙箱工作区之外的路径时抛出。"""


@dataclass
class ToolSpec:
    """单个工具的完整契约定义。"""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any]
    risk_level: ToolRiskLevel = ToolRiskLevel.LOW
    max_output_chars: int = 3500
    examples: list[str] = field(default_factory=list)

    def to_llm_schema(self) -> dict[str, Any]:
        desc = self.description
        if self.risk_level == ToolRiskLevel.HIGH:
            desc += " [高风险操作：执行前需人工确认]"
        return {
            "name": self.name,
            "description": desc,
            "input_schema": self.input_schema,
        }


ApprovalCallback = Callable[[ToolSpec, dict[str, Any]], bool]


class ToolRegistry:
    """统一管理工具注册、参数校验、沙箱约束、风险审批、截断与 Trace 记录。"""

    def __init__(
        self,
        workspace_root: Path,
        *,
        default_max_output_chars: int = 3500,
        require_approval_for_high_risk: bool = True,
        dry_run: bool = False,
        approval_callback: ApprovalCallback | None = None,
        tracer: TraceLogger | None = None,
    ):
        self.workspace_root = Path(workspace_root).resolve()
        self.default_max_output_chars = default_max_output_chars
        self.require_approval_for_high_risk = require_approval_for_high_risk
        self.dry_run = dry_run
        self.approval_callback = approval_callback
        self.tracer = tracer
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"工具 `{spec.name}` 已注册，禁止重复覆盖。")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def to_llm_tools(self) -> list[dict[str, Any]]:
        return [spec.to_llm_schema() for spec in self._tools.values()]

    def resolve_sandboxed_path(self, user_path: str | Path) -> Path:
        """将路径限制在 workspace_root 沙箱内，防止目录穿越攻击。"""
        raw = Path(user_path)
        candidate = raw.resolve() if raw.is_absolute() else (self.workspace_root / raw).resolve()
        try:
            candidate.relative_to(self.workspace_root)
        except ValueError as exc:
            raise SandboxViolationError(
                f"路径 `{user_path}` 超出允许的工作区沙箱 `{self.workspace_root}`。"
                "请使用工作区内的相对路径。"
            ) from exc
        return candidate

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """执行一次工具调用，保证永不向 AgentLoop 抛未捕获异常（转化为可行动 ToolResult）。"""
        start = time.perf_counter()
        spec = self._tools.get(tool_call.name)

        if spec is None:
            available = ", ".join(sorted(self._tools.keys()))
            return self._finalize(
                ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    content=(
                        f"[TOOL_NOT_FOUND] 未找到工具 `{tool_call.name}`。\n"
                        f"可用工具列表：{available}\n"
                        "请核对工具名称后重新调用。"
                    ),
                    is_error=True,
                    duration_ms=_elapsed_ms(start),
                ),
                tool_call.arguments,
            )

        # 1. 参数必填项与基础类型校验（提前拦截，给出可行动修复指南）
        validation_error = _validate_arguments(spec.input_schema, tool_call.arguments)
        if validation_error:
            return self._finalize(
                ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=spec.name,
                    content=f"[INVALID_ARGUMENTS] {validation_error}",
                    is_error=True,
                    duration_ms=_elapsed_ms(start),
                ),
                tool_call.arguments,
            )

        # 2. dry-run 模式：对中/高风险写操作只做演练预览，不产生真实副作用
        if self.dry_run and spec.risk_level in (ToolRiskLevel.MEDIUM, ToolRiskLevel.HIGH):
            return self._finalize(
                ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=spec.name,
                    content=json.dumps(
                        {
                            "status": "dry_run_skipped",
                            "risk_level": spec.risk_level.value,
                            "message": f"[DRY-RUN] 已模拟执行 `{spec.name}`，未产生实际写入副作用。",
                            "arguments": tool_call.arguments,
                        },
                        ensure_ascii=False,
                    ),
                    is_error=False,
                    duration_ms=_elapsed_ms(start),
                    metadata={"dry_run": True},
                ),
                tool_call.arguments,
            )

        # 3. 高风险工具强制人工审批（HITL）
        if spec.risk_level == ToolRiskLevel.HIGH and self.require_approval_for_high_risk:
            approved = False
            if self.approval_callback is not None:
                approved = bool(self.approval_callback(spec, tool_call.arguments))
            if self.tracer:
                self.tracer.log(
                    "hitl_decision",
                    {
                        "tool_name": spec.name,
                        "arguments": tool_call.arguments,
                        "approved": approved,
                    },
                )
            if not approved:
                return self._finalize(
                    ToolResult(
                        tool_call_id=tool_call.id,
                        tool_name=spec.name,
                        content=(
                            f"[APPROVAL_DENIED] 高风险工具 `{spec.name}` 未获人工批准，已取消执行。\n"
                            "请勿重复尝试该高危操作；改用只读或非破坏性方案继续，或向用户说明情况。"
                        ),
                        is_error=True,
                        duration_ms=_elapsed_ms(start),
                        metadata={"approval_denied": True},
                    ),
                    tool_call.arguments,
                )

        # 4. 真实执行工具并捕获可行动错误
        try:
            raw_output = spec.handler(**tool_call.arguments)
            serialized = _serialize_output(raw_output)
            limit = min(spec.max_output_chars, self.default_max_output_chars)
            truncated = False
            if len(serialized) > limit:
                truncated = True
                serialized = (
                    serialized[:limit]
                    + f"\n... [输出已截断：原始长度 {len(serialized)} 字符，预算上限 {limit} 字符。"
                    "请传入更具体的 query / page / limit 参数以精准检索。]"
                )
            return self._finalize(
                ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=spec.name,
                    content=serialized,
                    is_error=False,
                    truncated=truncated,
                    duration_ms=_elapsed_ms(start),
                ),
                tool_call.arguments,
            )
        except SandboxViolationError as exc:
            return self._finalize(
                ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=spec.name,
                    content=f"[SANDBOX_VIOLATION] {exc}",
                    is_error=True,
                    duration_ms=_elapsed_ms(start),
                ),
                tool_call.arguments,
            )
        except Exception as exc:
            return self._finalize(
                ToolResult(
                    tool_call_id=tool_call.id,
                    tool_name=spec.name,
                    content=(
                        f"[TOOL_EXECUTION_ERROR] 工具 `{spec.name}` 执行失败：{type(exc).__name__}: {exc}\n"
                        "建议检查传入参数是否合法，或改用其他工具获取信息。"
                    ),
                    is_error=True,
                    duration_ms=_elapsed_ms(start),
                ),
                tool_call.arguments,
            )

    def _finalize(self, result: ToolResult, arguments: dict[str, Any]) -> ToolResult:
        if self.tracer:
            self.tracer.log(
                "tool_call",
                {
                    "tool_call_id": result.tool_call_id,
                    "tool_name": result.tool_name,
                    "arguments": arguments,
                    "is_error": result.is_error,
                    "truncated": result.truncated,
                    "duration_ms": round(result.duration_ms, 1),
                    "output_preview": result.content[:1000],
                },
            )
        return result


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _serialize_output(output: Any) -> str:
    if isinstance(output, str):
        return output
    try:
        return json.dumps(output, ensure_ascii=False, indent=2)
    except TypeError:
        return str(output)


def _validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    if "_raw_arguments" in arguments:
        return (
            f"模型输出的 JSON 参数无法解析：{arguments['_raw_arguments'][:200]}。"
            "请严格输出合法的 JSON 对象。"
        )
    required = schema.get("required") or []
    missing = [k for k in required if k not in arguments or arguments[k] is None]
    if missing:
        props = list((schema.get("properties") or {}).keys())
        return f"缺少必填参数：{missing}。该工具接受的参数字段为：{props}。"

    props_schema = schema.get("properties") or {}
    for key, val in arguments.items():
        if key not in props_schema:
            continue
        expected_type = props_schema[key].get("type")
        if expected_type == "string" and not isinstance(val, str):
            return f"参数 `{key}` 应为 string，实际收到 {type(val).__name__}。"
        if expected_type == "integer" and (not isinstance(val, int) or isinstance(val, bool)):
            return f"参数 `{key}` 应为 integer，实际收到 {type(val).__name__}。"
        if expected_type == "number" and (not isinstance(val, (int, float)) or isinstance(val, bool)):
            return f"参数 `{key}` 应为 number，实际收到 {type(val).__name__}。"
        if expected_type == "boolean" and not isinstance(val, bool):
            return f"参数 `{key}` 应为 boolean，实际收到 {type(val).__name__}。"
        if expected_type == "array" and not isinstance(val, list):
            return f"参数 `{key}` 应为 array，实际收到 {type(val).__name__}。"
        enum_vals = props_schema[key].get("enum")
        if enum_vals and val not in enum_vals:
            return f"参数 `{key}` 的值 `{val}` 不在允许枚举 {enum_vals} 中。"
    return None
