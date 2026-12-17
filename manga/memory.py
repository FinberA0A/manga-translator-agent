"""
跨页 / 跨话连载记忆库（SeriesMemory）。

对应 study-plan.md 第 4 章 LangGraph Memory 概念：
- 短期工作记忆（Working Memory）：当前页气泡与 ReAct 对话上下文
- 语义记忆（Semantic Memory）：跨话术语表（Glossary）与角色口癖档案（CharacterProfile）
- 情景记忆（Episodic Memory）：最近几页的滚动剧情摘要（Rolling Page Summaries）

持久化为 `<series_name>.memory.json`，翻译第 2 话、第 3 话时自动继承第 1 话沉淀下来的所有人名、招式名与人物口癖！
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from manga.models import CharacterProfile, GlossaryEntry


class SeriesMemoryData(BaseModel):
    series_name: str
    glossary: dict[str, GlossaryEntry] = Field(default_factory=dict)
    characters: dict[str, CharacterProfile] = Field(default_factory=dict)
    recent_page_summaries: list[dict[str, Any]] = Field(default_factory=list)


class SeriesMemory:
    """持久化连载漫画记忆管理器。"""

    def __init__(self, memory_dir: Path, series_name: str):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.series_name = series_name or "default_series"
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in self.series_name)
        self.file_path = self.memory_dir / f"{safe_name}.memory.json"
        self.data = self._load()

    def _load(self) -> SeriesMemoryData:
        if self.file_path.exists():
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
            return SeriesMemoryData.model_validate(raw)
        return SeriesMemoryData(series_name=self.series_name)

    def save(self) -> None:
        tmp = self.file_path.with_suffix(".json.tmp")
        tmp.write_text(self.data.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, self.file_path)

    # --- 术语表 CRUD ---
    def upsert_glossary(
        self,
        source_jp: str,
        target_zh: str,
        category: str = "term",
        notes: str = "",
    ) -> GlossaryEntry:
        entry = GlossaryEntry(
            source_jp=source_jp.strip(),
            target_zh=target_zh.strip(),
            category=category,
            notes=notes,
        )
        self.data.glossary[entry.source_jp] = entry
        self.save()
        return entry

    def lookup_glossary(self, query: str = "", limit: int = 25) -> list[dict[str, Any]]:
        q = query.strip()
        entries = list(self.data.glossary.values())
        if q:
            entries = [
                e for e in entries
                if q in e.source_jp or q in e.target_zh or q in e.notes or q == e.category
            ]
        return [e.model_dump() for e in entries[:limit]]

    def glossary_map(self) -> dict[str, str]:
        return {k: v.target_zh for k, v in self.data.glossary.items()}

    # --- 角色人设 CRUD ---
    def upsert_character(
        self,
        name_jp: str,
        name_zh: str,
        *,
        gender: str = "unknown",
        first_person_jp: str = "",
        speech_style: str = "",
        relationships: dict[str, str] | None = None,
    ) -> CharacterProfile:
        existing = self.data.characters.get(name_jp)
        merged_rel = dict(existing.relationships) if existing else {}
        if relationships:
            merged_rel.update(relationships)
        profile = CharacterProfile(
            name_jp=name_jp.strip(),
            name_zh=name_zh.strip(),
            gender=gender or (existing.gender if existing else "unknown"),
            first_person_jp=first_person_jp or (existing.first_person_jp if existing else ""),
            speech_style=speech_style or (existing.speech_style if existing else ""),
            relationships=merged_rel,
        )
        self.data.characters[profile.name_jp] = profile
        # 同步登记到术语表，确保译名强一致
        self.data.glossary[profile.name_jp] = GlossaryEntry(
            source_jp=profile.name_jp,
            target_zh=profile.name_zh,
            category="character",
            notes=f"角色人设: {profile.speech_style}",
        )
        self.save()
        return profile

    def get_characters(self) -> list[dict[str, Any]]:
        return [c.model_dump() for c in self.data.characters.values()]

    # --- 滚动剧情摘要 ---
    def add_page_summary(self, chapter_name: str, page_index: int, summary: str) -> None:
        if not summary.strip():
            return
        self.data.recent_page_summaries.append({
            "chapter": chapter_name,
            "page": page_index,
            "summary": summary.strip()[:300],
        })
        # 仅保留最近 12 页摘要，控制语义记忆体积
        self.data.recent_page_summaries = self.data.recent_page_summaries[-12:]
        self.save()

    def get_context_snapshot(self, max_pages: int = 5) -> dict[str, Any]:
        return {
            "series_name": self.series_name,
            "glossary_count": len(self.data.glossary),
            "glossary": [e.model_dump() for e in list(self.data.glossary.values())[:30]],
            "characters": [c.model_dump() for c in self.data.characters.values()],
            "recent_pages": self.data.recent_page_summaries[-max_pages:],
        }
