"""
第 1 层 & 第 3 层：脱敏 JSONL Trace 记录器与 Trace 回放归因器。

对应 study-plan.md 第 1 章 & 第 5 章：
- "debug agent 不是加 print，是看完整调用链里模型看到了什么、它据此说了什么。"
- 每一次运行都会落盘一个独立的 `.jsonl` 文件，每行一条结构化事件：
  `run_start`, `llm_call`, `tool_call`, `guardrail`, `proofread_round`,
  `context_compact`, `checkpoint_saved`, `hitl_decision`, `run_end`。
- 内置自动脱敏（API Key、Bearer Token、长 Base64 字符串），防止把密钥写进日志。
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9_\-]{12,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9_\-\.]{12,})", re.IGNORECASE),
    re.compile(r"(x-api-key[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_\-]{10,})", re.IGNORECASE),
]


def redact_secrets(value: Any) -> Any:
    """递归脱敏任意 JSON 结构中的敏感凭证。"""
    if isinstance(value, str):
        out = value
        for pat in _SECRET_PATTERNS:
            out = pat.sub("<REDACTED_SECRET>", out)
        # 防止超长 base64 误入 trace
        if len(out) > 8000 and "data:image" in out[:64]:
            return f"<REDACTED_DATA_URI len={len(out)}>"
        return out
    if isinstance(value, dict):
        redacted = {}
        for k, v in value.items():
            kl = str(k).lower()
            if any(tok in kl for tok in ("api_key", "authorization", "secret", "password")):
                redacted[k] = "<REDACTED>"
            else:
                redacted[k] = redact_secrets(v)
        return redacted
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    return value


class TraceLogger:
    """面向 Agent 调试与归因的 JSONL Trace 写入器。"""

    def __init__(self, traces_dir: Path, run_id: str | None = None, task_name: str = "manga_translate"):
        self.traces_dir = Path(traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_id = run_id or f"{ts}_{uuid.uuid4().hex[:8]}"
        self.task_name = task_name
        self.trace_path = self.traces_dir / f"{self.run_id}.jsonl"
        self._seq = 0
        self._start_ts = time.perf_counter()

        self.log("run_start", {"task_name": task_name, "run_id": self.run_id})

    def log(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._seq += 1
        event = {
            "seq": self._seq,
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": round((time.perf_counter() - self._start_ts) * 1000, 1),
            "event_type": event_type,
            "payload": redact_secrets(payload),
        }
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event


def load_trace(trace_path: Path) -> list[dict[str, Any]]:
    """读取 JSONL Trace 文件的全部事件。"""
    events: list[dict[str, Any]] = []
    if not trace_path.exists():
        return events
    with trace_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def summarize_trace(trace_path: Path) -> dict[str, Any]:
    """生成 Trace 汇总统计，便于快速归因（耗时、Token、工具错误率、审校轮次）。"""
    events = load_trace(trace_path)
    llm_calls = 0
    tool_calls = 0
    tool_errors = 0
    guardrail_failures = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0
    total_llm_latency_ms = 0.0
    compactions = 0

    for ev in events:
        etype = ev.get("event_type")
        payload = ev.get("payload", {})
        if etype == "llm_call":
            llm_calls += 1
            usage = payload.get("usage", {})
            total_input_tokens += int(usage.get("input_tokens", 0))
            total_output_tokens += int(usage.get("output_tokens", 0))
            total_cost_usd += float(usage.get("estimated_cost_usd", 0.0))
            total_llm_latency_ms += float(payload.get("latency_ms", 0.0))
        elif etype == "tool_call":
            tool_calls += 1
            if payload.get("is_error"):
                tool_errors += 1
        elif etype == "guardrail":
            if not payload.get("passed", True):
                guardrail_failures += 1
        elif etype == "context_compact":
            compactions += 1

    return {
        "trace_file": trace_path.name,
        "run_id": events[0].get("run_id") if events else trace_path.stem,
        "event_count": len(events),
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "guardrail_failures": guardrail_failures,
        "context_compactions": compactions,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "estimated_cost_usd": round(total_cost_usd, 6),
        "total_llm_latency_ms": round(total_llm_latency_ms, 1),
        "total_elapsed_ms": events[-1].get("elapsed_ms", 0.0) if events else 0.0,
    }


def list_recent_traces(traces_dir: Path, limit: int = 20) -> list[dict[str, Any]]:
    """列出最近 N 次运行的 Trace 摘要。"""
    if not traces_dir.exists():
        return []
    files = sorted(traces_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [summarize_trace(p) for p in files[:limit]]
