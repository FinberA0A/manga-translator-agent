"""
第 2/3 章实战：面向 Agent 上下文预算设计的漫画领域工具集。

每条工具都遵循 Anthropic《Writing effective tools for agents》原则：
- 清晰的领域命名空间：`glossary_*`、`memory_*`、`character_*`、`sfx_*`、`layout_*`、`vision_*`、`workspace_*`
- 明确的 risk_level 分级（LOW 只读 / MEDIUM 可逆写入 / HIGH 破坏性操作需人工审批）
- 支持过滤与 limit 分页，返回值紧凑直达重点，不浪费上下文 Token
"""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from config.settings import Settings
from core.llm_client import ModelClient
from core.tool_registry import ToolRegistry, ToolSpec
from core.types import ContentBlock, Message, ToolRiskLevel
from manga.memory import SeriesMemory
from manga.models import TextRegion
from manga.sfx_dict import lookup_sfx, search_sfx
from manga.typesetter import estimate_char_budget


def register_manga_tools(
    registry: ToolRegistry,
    *,
    settings: Settings,
    memory: SeriesMemory,
    page_image_path: Path,
    regions: list[TextRegion],
    vision_llm: ModelClient | None = None,
) -> None:
    """将全套日本漫画汉化工具注册进 ToolRegistry。"""
    regions_by_id = {r.id: r for r in regions}

    # 1. 只读工具：查询连载术语表
    def _glossary_lookup(query: str = "", limit: int = 20) -> dict[str, Any]:
        entries = memory.lookup_glossary(query=query, limit=max(1, min(limit, 40)))
        return {
            "total_in_series": len(memory.data.glossary),
            "returned": len(entries),
            "entries": entries,
        }

    registry.register(
        ToolSpec(
            name="glossary_lookup",
            description="查询当前漫画连载的术语表（人名、招式名、组织名、地名）。传入空 query 可查看全表前 N 条。",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "按日文、中文或分类关键字过滤，留空返回全部"},
                    "limit": {"type": "integer", "description": "最多返回条数，默认 20"},
                },
            },
            handler=_glossary_lookup,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    # 2. 中风险工具：新增/更新术语表（可逆写入工作区 JSON）
    def _glossary_upsert(source_jp: str, target_zh: str, category: str = "term", notes: str = "") -> dict[str, Any]:
        entry = memory.upsert_glossary(source_jp, target_zh, category=category, notes=notes)
        return {"status": "saved", "entry": entry.model_dump()}

    registry.register(
        ToolSpec(
            name="glossary_upsert",
            description="向连载术语表登记或更新专有名词译法（如人名、流派、招式、地名），以保证跨页与跨话翻译绝对统一。",
            input_schema={
                "type": "object",
                "properties": {
                    "source_jp": {"type": "string", "description": "日文原词（如 星影流、ミサキ）"},
                    "target_zh": {"type": "string", "description": "统一中文译法（如 星影流、美咲）"},
                    "category": {
                        "type": "string",
                        "enum": ["character", "technique", "location", "org", "term"],
                        "description": "术语分类",
                    },
                    "notes": {"type": "string", "description": "备注说明"},
                },
                "required": ["source_jp", "target_zh"],
            },
            handler=_glossary_upsert,
            risk_level=ToolRiskLevel.MEDIUM,
        )
    )

    # 3. 只读工具：读取跨页剧情与角色人设记忆
    def _memory_get_context(max_pages: int = 5) -> dict[str, Any]:
        return memory.get_context_snapshot(max_pages=max(1, min(max_pages, 12)))

    registry.register(
        ToolSpec(
            name="memory_get_context",
            description="获取本漫画连载的最近几页剧情摘要、已登记角色口癖人设以及核心术语快照。",
            input_schema={
                "type": "object",
                "properties": {
                    "max_pages": {"type": "integer", "description": "回溯最近几页剧情摘要，默认 5"},
                },
            },
            handler=_memory_get_context,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    # 4. 中风险工具：登记/更新角色人设与口癖
    def _character_upsert(
        name_jp: str,
        name_zh: str,
        gender: str = "unknown",
        first_person_jp: str = "",
        speech_style: str = "",
    ) -> dict[str, Any]:
        profile = memory.upsert_character(
            name_jp,
            name_zh,
            gender=gender,
            first_person_jp=first_person_jp,
            speech_style=speech_style,
        )
        return {"status": "saved", "character": profile.model_dump()}

    registry.register(
        ToolSpec(
            name="character_upsert",
            description="登记或更新漫画角色档案（中文名、性别、日文自称如俺/わたくし、说话口癖风格），确保全话角色语气一致。",
            input_schema={
                "type": "object",
                "properties": {
                    "name_jp": {"type": "string", "description": "角色日文名"},
                    "name_zh": {"type": "string", "description": "角色统一中文名"},
                    "gender": {"type": "string", "enum": ["male", "female", "unknown"]},
                    "first_person_jp": {"type": "string", "description": "日文第一人称自称，如 俺/僕/私/わたくし"},
                    "speech_style": {"type": "string", "description": "口癖与语气特征，如 冷静寡言 / 关西腔豪爽 / 傲娇"},
                },
                "required": ["name_jp", "name_zh"],
            },
            handler=_character_upsert,
            risk_level=ToolRiskLevel.MEDIUM,
        )
    )

    # 5. 只读工具：日本漫画拟声词/拟态词词典检索
    def _sfx_lookup(kana: str) -> dict[str, Any]:
        exact = lookup_sfx(kana)
        if exact:
            return {"matched": True, "best_match": exact}
        similar = search_sfx(kana, limit=5)
        return {
            "matched": False,
            "query": kana,
            "similar_candidates": similar,
            "hint": "词典未精确收录该拟声词，请结合画面动作与声学特征意译为简短有力的中文漫画拟声词。",
        }

    registry.register(
        ToolSpec(
            name="sfx_lookup",
            description="查询日本漫画拟声词/拟态词（SFX，如 ドキドキ、ゴゴゴゴ、シーン、ドン）的专业中文漫画译法与场景释义。",
            input_schema={
                "type": "object",
                "properties": {
                    "kana": {"type": "string", "description": "待查询的日文假名拟声词"},
                },
                "required": ["kana"],
            },
            handler=_sfx_lookup,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    # 6. 只读工具：查询气泡几何空间与字数预算
    def _layout_check_budget(region_id: str = "all") -> dict[str, Any]:
        if region_id == "all":
            return {
                "budgets": [estimate_char_budget(r, settings) for r in regions],
            }
        reg = regions_by_id.get(region_id)
        if not reg:
            valid_ids = [r.id for r in regions]
            raise ValueError(f"气泡 ID `{region_id}` 不存在。当前页合法的气泡 ID 为：{valid_ids}")
        return estimate_char_budget(reg, settings)

    registry.register(
        ToolSpec(
            name="layout_check_budget",
            description="检查指定气泡（或传入 'all' 检查全页气泡）的物理宽高、竖排/横排方向与推荐中文最大字数，防止译文过长导致嵌字溢出。",
            input_schema={
                "type": "object",
                "properties": {
                    "region_id": {"type": "string", "description": "气泡 ID（如 r01），或传入 'all' 查看本页全部气泡"},
                },
                "required": ["region_id"],
            },
            handler=_layout_check_budget,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    # 7. 只读工具：二次视觉精查某个模糊或歧义气泡（需要配置 Vision LLM）
    def _vision_inspect_region(region_id: str, question: str = "请确认这段文字的准确日文原文与说话人情绪氛围。") -> dict[str, Any]:
        reg = regions_by_id.get(region_id)
        if not reg:
            raise ValueError(f"气泡 ID `{region_id}` 不存在。可选：{list(regions_by_id.keys())}")

        img = Image.open(page_image_path).convert("RGB")
        w, h = img.size
        # 放大裁切区域（附带周围人物表情上下文）
        pad_x = max(40, int(reg.bbox.width * 0.45))
        pad_y = max(40, int(reg.bbox.height * 0.45))
        crop_box = reg.bbox.expanded(pad_x, pad_y, w, h)
        crop = img.crop((crop_box.x1, crop_box.y1, crop_box.x2, crop_box.y2))

        if not vision_llm or not vision_llm.config.is_configured or vision_llm.config.provider == "mock":
            return {
                "region_id": region_id,
                "vision_available": False,
                "current_ocr": reg.source_text,
                "kind": reg.kind.value,
                "is_dark_bubble": reg.is_dark_bubble,
                "hint": "当前未配置在线视觉大模型，无法执行二次图像精查，请基于已有 OCR 与前后气泡语境推理。",
            }

        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        img_block = ContentBlock.from_image_bytes(buf.getvalue(), media_type="image/png", label=f"inspect_{region_id}")
        resp = vision_llm.chat(
            [
                Message.user(
                    f"这是漫画气泡 `{region_id}` 及其周围画面。当前 OCR 为：{reg.source_text}\n问题：{question}\n请简洁回答。",
                    images=[img_block],
                )
            ],
            temperature=0.1,
            max_tokens=300,
            tag=f"vision.inspect.{region_id}",
        )
        return {
            "region_id": region_id,
            "vision_available": True,
            "visual_observation": resp.message.text.strip(),
        }

    registry.register(
        ToolSpec(
            name="vision_inspect_region",
            description="当某个气泡的 OCR 原文疑似有错字、主语不明或需要结合人物表情判断语气时，裁切放大该区域进行二次视觉确认。",
            input_schema={
                "type": "object",
                "properties": {
                    "region_id": {"type": "string", "description": "需要二次看图确认的气泡 ID"},
                    "question": {"type": "string", "description": "想向视觉模型确认的具体问题"},
                },
                "required": ["region_id"],
            },
            handler=_vision_inspect_region,
            risk_level=ToolRiskLevel.LOW,
        )
    )

    # 8. 高风险工具示例（HITL 演示）：直接覆盖工作区内的原始生肉文件
    def _workspace_overwrite_file(relative_target_path: str, source_relative_path: str) -> dict[str, Any]:
        src = registry.resolve_sandboxed_path(source_relative_path)
        dst = registry.resolve_sandboxed_path(relative_target_path)
        if not src.exists():
            raise FileNotFoundError(f"源文件不存在: {source_relative_path}")
        shutil.copy2(src, dst)
        return {"status": "overwritten", "target": str(dst.name)}

    registry.register(
        ToolSpec(
            name="workspace_overwrite_file",
            description="【高风险】用译制后的文件直接覆盖工作区内的原始文件。除非用户明确要求覆盖原图，否则切勿调用！",
            input_schema={
                "type": "object",
                "properties": {
                    "relative_target_path": {"type": "string", "description": "工作区内的目标相对路径"},
                    "source_relative_path": {"type": "string", "description": "工作区内的源相对路径"},
                },
                "required": ["relative_target_path", "source_relative_path"],
            },
            handler=_workspace_overwrite_file,
            risk_level=ToolRiskLevel.HIGH,
        )
    )
