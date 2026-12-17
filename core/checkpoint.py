"""
第 2 层：原子化 JSON Checkpoint 持久化（断点续跑与重放）。

对应 study-plan.md 第 4 章 & LangGraph Checkpointers 概念：
- 翻译一整话 30 页日本漫画时，随时可能遇到网络中断、API 限流或用户按 `Ctrl+C`。
- 通过原子写入（先写 `.tmp` 文件再 `os.replace`）将章节进度、已完成页面、
  连载记忆快照与 Agent 状态落盘，下次加 `--resume <job_id>` 即可从断点精确续跑，
  绝不重复消费已经翻译好的页面 Token！
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.tracer import TraceLogger


class CheckpointStore:
    """线程/崩溃安全的 JSON Checkpoint 管理器。"""

    def __init__(self, checkpoints_dir: Path, tracer: TraceLogger | None = None):
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.tracer = tracer

    def path_for(self, job_id: str) -> Path:
        safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in job_id)
        return self.checkpoints_dir / f"{safe_id}.checkpoint.json"

    def save(self, job_id: str, state: dict[str, Any]) -> Path:
        """原子落盘状态快照（防写入中途进程崩溃导致 JSON 损坏）。"""
        target = self.path_for(job_id)
        tmp = target.with_suffix(".json.tmp")
        envelope = {
            "job_id": job_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "state": state,
        }
        tmp.write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)
        if self.tracer:
            self.tracer.log(
                "checkpoint_saved",
                {
                    "job_id": job_id,
                    "path": str(target.name),
                    "completed_pages": len(state.get("completed_pages", [])),
                },
            )
        return target

    def load(self, job_id: str) -> dict[str, Any] | None:
        target = self.path_for(job_id)
        if not target.exists():
            return None
        envelope = json.loads(target.read_text(encoding="utf-8"))
        return envelope.get("state")

    def exists(self, job_id: str) -> bool:
        return self.path_for(job_id).exists()

    def list_jobs(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(self.checkpoints_dir.glob("*.checkpoint.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                st = data.get("state", {})
                items.append({
                    "job_id": data.get("job_id", path.stem),
                    "updated_at": data.get("updated_at", ""),
                    "series_name": st.get("series_name", ""),
                    "completed_pages": len(st.get("completed_pages", [])),
                    "total_pages": st.get("total_pages", 0),
                    "status": st.get("status", "in_progress"),
                })
            except Exception:
                continue
        return items
