"""
第 1 层：统一内部消息与 Tool Calling 协议数据结构。

为什么不直接用 OpenAI SDK 或 Anthropic SDK 的原始 dict？
（对应 study-plan.md 第 1 章：协议深潜）
- OpenAI 协议里工具调用挂在 `assistant.tool_calls`，回包是 `role="tool"`；
- Anthropic 协议里工具调用是 `content` 数组里的 `type="tool_use"` 块，回包是 `role="user"` 里的 `type="tool_result"` 块。
如果在业务逻辑里直接操作供应商 dict，换一个模型就会大面积重构，而且上下文裁剪极易把 `tool_use` 和 `tool_result` 拆散导致 API 400 报错。

因此，我们在内部定义一套供应商无关的强类型中间表示（IR），仅在 `llm_client.py` 边界处做序列化/反序列化！
"""

from __future__ import annotations

import base64
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class StopReason(str, Enum):
    """统一的模型停止原因（消除 OpenAI finish_reason 与 Anthropic stop_reason 差异）。"""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    ERROR = "error"


class ToolRiskLevel(str, Enum):
    """OpenAI Agent 工程指南推荐的风险分级（第 3 章工具工程核心）。"""

    LOW = "low"        # 只读查询、计算、查词典，无副作用
    MEDIUM = "medium"  # 可逆的工作区写入（保存翻译草稿、更新术语表、渲染预览图）
    HIGH = "high"      # 高危/不可逆操作（覆盖原图、批量删除、外部写入）——需 HITL 人工确认


class Usage(BaseModel):
    """单次或累计 Token 与成本计量。"""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens
        self.estimated_cost_usd = round(self.estimated_cost_usd + other.estimated_cost_usd, 6)


class ToolCall(BaseModel):
    """模型发出的一次工具调用意图（对应 tool_use / function_call）。"""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """工具执行后回灌给模型的观测结果（对应 tool_result / role=tool）。"""

    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool = False
    truncated: bool = False
    duration_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContentBlock(BaseModel):
    """多模态内容块：支持纯文本、图像（Base64）、工具调用、工具结果。"""

    type: Literal["text", "image", "tool_use", "tool_result"]
    text: str | None = None
    # 图像块（仅当 type == "image"）
    image_base64: str | None = None
    media_type: str = "image/jpeg"
    image_label: str | None = None  # 用于 Trace 日志脱敏占位，避免把几 MB base64 写进 trace
    # 工具调用块（仅当 type == "tool_use"）
    tool_call: ToolCall | None = None
    # 工具结果块（仅当 type == "tool_result"）
    tool_result: ToolResult | None = None

    @classmethod
    def from_text(cls, text: str) -> "ContentBlock":
        return cls(type="text", text=text)

    @classmethod
    def from_image_bytes(
        cls,
        data: bytes,
        media_type: str = "image/jpeg",
        label: str = "image",
    ) -> "ContentBlock":
        b64 = base64.b64encode(data).decode("ascii")
        return cls(
            type="image",
            image_base64=b64,
            media_type=media_type,
            image_label=f"{label} ({len(data)} bytes)",
        )

    @classmethod
    def from_image_path(cls, path: Path | str) -> "ContentBlock":
        p = Path(path)
        suffix = p.suffix.lower()
        media_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }
        return cls.from_image_bytes(
            p.read_bytes(),
            media_type=media_map.get(suffix, "image/png"),
            label=p.name,
        )

    @classmethod
    def from_tool_call(cls, tool_call: ToolCall) -> "ContentBlock":
        return cls(type="tool_use", tool_call=tool_call)

    @classmethod
    def from_tool_result(cls, tool_result: ToolResult) -> "ContentBlock":
        return cls(type="tool_result", tool_result=tool_result)


class Message(BaseModel):
    """统一对话消息结构。"""

    role: Literal["system", "user", "assistant", "tool"]
    blocks: list[ContentBlock] = Field(default_factory=list)

    @classmethod
    def system(cls, text: str) -> "Message":
        return cls(role="system", blocks=[ContentBlock.from_text(text)])

    @classmethod
    def user(cls, text: str, images: list[ContentBlock] | None = None) -> "Message":
        blocks = [ContentBlock.from_text(text)]
        if images:
            blocks.extend(images)
        return cls(role="user", blocks=blocks)

    @classmethod
    def assistant(
        cls,
        text: str = "",
        tool_calls: list[ToolCall] | None = None,
    ) -> "Message":
        blocks: list[ContentBlock] = []
        if text:
            blocks.append(ContentBlock.from_text(text))
        for tc in tool_calls or []:
            blocks.append(ContentBlock.from_tool_call(tc))
        return cls(role="assistant", blocks=blocks)

    @classmethod
    def tool_results(cls, results: list[ToolResult]) -> "Message":
        return cls(
            role="tool",
            blocks=[ContentBlock.from_tool_result(r) for r in results],
        )

    @property
    def text(self) -> str:
        parts = [b.text for b in self.blocks if b.type == "text" and b.text]
        return "\n".join(parts)

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [b.tool_call for b in self.blocks if b.type == "tool_use" and b.tool_call]

    @property
    def tool_result_items(self) -> list[ToolResult]:
        return [b.tool_result for b in self.blocks if b.type == "tool_result" and b.tool_result]

    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def has_tool_results(self) -> bool:
        return bool(self.tool_result_items)

    def to_redacted_dict(self) -> dict[str, Any]:
        """生成脱敏摘要字典（用于写入 Trace，绝不把大体积 base64 撑爆日志文件）。"""
        redacted_blocks: list[dict[str, Any]] = []
        for b in self.blocks:
            if b.type == "text":
                redacted_blocks.append({"type": "text", "text": b.text})
            elif b.type == "image":
                redacted_blocks.append({
                    "type": "image",
                    "media_type": b.media_type,
                    "label": b.image_label or "<redacted-image>",
                    "base64_chars": len(b.image_base64 or ""),
                })
            elif b.type == "tool_use" and b.tool_call:
                redacted_blocks.append({
                    "type": "tool_use",
                    "id": b.tool_call.id,
                    "name": b.tool_call.name,
                    "arguments": b.tool_call.arguments,
                })
            elif b.type == "tool_result" and b.tool_result:
                redacted_blocks.append({
                    "type": "tool_result",
                    "tool_call_id": b.tool_result.tool_call_id,
                    "tool_name": b.tool_result.tool_name,
                    "is_error": b.tool_result.is_error,
                    "truncated": b.tool_result.truncated,
                    "duration_ms": round(b.tool_result.duration_ms, 1),
                    "content": b.tool_result.content[:1500],
                })
        return {"role": self.role, "blocks": redacted_blocks}


class LLMResponse(BaseModel):
    """统一模型回包结构。"""

    message: Message
    stop_reason: StopReason = StopReason.END_TURN
    usage: Usage = Field(default_factory=Usage)
    model: str = ""
    latency_ms: float = 0.0
    raw_provider: str = ""
