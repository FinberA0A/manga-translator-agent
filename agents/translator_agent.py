"""
日本漫画专业翻译智能体（MangaTranslatorAgent）。

支持两种执行范式（方便你亲手做 Workflow vs Agent 量化对比实验！）：
1. **Agentic ReAct 模式（默认）**：
   - 将整页按日漫阅读顺序排好的气泡交给 `ReActAgentLoop`；
   - Agent 自主决定先查术语表、读前几页剧情与角色人设、查拟声词典、检查气泡字数上限、
     遇到新角色或新专有名词主动调用 `glossary_upsert` / `character_upsert` 沉淀跨话记忆、
     遇到歧义可调用 `vision_inspect_region` 看图，最后输出严格结构化 JSON 译文。
2. **Fast Workflow 模式（`mode="workflow"`）**：
   - 跳过自主工具循环，由程序确定性地预装术语/记忆/拟声词提示并一次性调用 LLM 翻译；
   - Token 更省、延迟更低，适合简单日常页或与 Agentic 模式做 A/B Eval 对比！
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agents.tools import register_manga_tools
from config.settings import Settings
from core.agent_loop import AgentRunResult, ReActAgentLoop
from core.context_manager import ContextManager
from core.llm_client import ModelClient
from core.tool_registry import ApprovalCallback, ToolRegistry
from core.tracer import TraceLogger
from core.types import Message, Usage
from manga.memory import SeriesMemory
from manga.models import TextRegion
from manga.sfx_dict import lookup_sfx
from manga.typesetter import estimate_char_budget

_HONORIFIC_POLICY_DESC = {
    "keep_light": "【适度保留敬称】常见且有角色关系色彩的敬称自然保留（如 前辈、大人、小姐、老师；亲昵的 ちゃん/くん 视语境直呼小名或保留 酱/君，避免生硬机械）。",
    "localize": "【高度本土化】尽量转为地道中文称呼（先輩->学长/学姐/前辈，さん->先生/小姐/直呼其名），去除日式后缀感。",
    "otaku_faithful": "【忠实原味】忠实保留日式敬称体系（桑、君、酱、前辈、大人、殿下），满足资深漫迷偏好。",
}


def build_translator_system_prompt(settings: Settings, agentic: bool = True) -> str:
    honorific_rule = _HONORIFIC_POLICY_DESC.get(
        settings.manga.honorific_policy,
        _HONORIFIC_POLICY_DESC["keep_light"],
    )
    tool_guidance = (
        "你拥有一系列专业汉化工具。请按以下专业汉化组流程工作：\n"
        "1. 先调用 `glossary_lookup` 与 `memory_get_context` 了解既有译名、角色口癖与前页剧情。\n"
        "2. 如本页含拟声词（SFX），调用 `sfx_lookup` 获取地道中文漫画拟声词。\n"
        "3. 如对气泡容量有疑问，调用 `layout_check_budget` 查看建议字数上限，防止嵌字溢出。\n"
        "4. 若本页首次出现重要专有名词（人名、招式、流派、组织）或鲜明角色人设，请调用 `glossary_upsert` 或 `character_upsert` 记入长期记忆。\n"
        "5. 完成信息收集后，直接输出最终严格 JSON（不要再调工具）。\n"
        if agentic
        else "请基于提供的连载上下文、术语表与气泡空间预算，直接输出最终严格 JSON 汉化结果。\n"
    )

    return (
        "你是拥有十年经验的顶级日本漫画中文汉化组主笔翻译（精通少年漫、少女漫、青年漫与关西腔/敬语/古风口语）。\n\n"
        "## 核心汉化铁律（必须严格遵守）\n"
        "1. **彻底消灭翻译腔**：译文必须是活生生的中文漫画口语！绝不要写出“那样的事情我做不到啊”这种生硬日译中，而应自然地说“那种事我可办不到啊”。\n"
        "2. **严守人物人设与口癖（キャラ口調）**：\n"
        "   - 热血/不良少年（俺/てめえ/〜じゃねえ）-> 豪爽强硬、短促有力（老子/混蛋/别开玩笑了）\n"
        "   - 优雅大小姐（わたくし/〜ですわ）-> 优雅克制带轻微距离感（您/呢/失礼了）\n"
        "   - 关西腔（〜やねん/なんでや/〜やで）-> 活泼直爽带市井幽默感，切忌生硬翻译成东北腔除非人设契合\n"
        "   - 旁白方框（narration）-> 凝练有节奏感的中文书面叙事体\n"
        "3. **敬称策略**：" + honorific_rule + "\n"
        "4. **补全日语省略主语**：日语经常省略主语与宾语，请结合同一页前后气泡与连载剧情准确推断，让中文读者一眼读懂谁在对谁说话。\n"
        "5. **气泡空间自律**：中文要精炼有冲击力，严格控制字数贴合气泡空间预算，避免长篇大论导致嵌字缩小到看不清。\n"
        "6. **纯净台词铁律**：`translated_text` 字段会**直接嵌字渲染进漫画气泡**！绝对禁止残留任何日文平假名/片假名，绝对禁止夹带“翻译：”“注：”等解释性文字。\n"
        "7. **标点规范**：省略号统一使用中文六点 `……`，破折号使用 `——`，感叹疑问使用全角 `！` `？` `！？`。\n\n"
        "## 工作流\n"
        + tool_guidance
        + "\n## 最终输出格式（严格 JSON 对象，不要包含额外说明）\n"
        "{\n"
        '  "page_summary": "一句话概括本页发生了什么关键剧情（用于跨页连载记忆）",\n'
        '  "translations": [\n'
        "    {\n"
        '      "id": "r01",\n'
        '      "translated_text": "直接用于嵌字的纯净中文台词",\n'
        '      "speaker": "推断的说话人（未知写未知，旁白写旁白，拟声词写SFX）",\n'
        '      "emotion": "情绪/语气标签（如 焦急/冷静/傲娇/怒吼）",\n'
        '      "notes": "简短翻译决策备注（不会嵌进图片）"\n'
        "    }\n"
        "  ]\n"
        "}"
    )


class MangaTranslatorAgent:
    """支持 Agentic ReAct 模式与 Fast Workflow 模式的漫画翻译引擎。"""

    def __init__(
        self,
        settings: Settings,
        text_llm: ModelClient,
        vision_llm: ModelClient | None = None,
        tracer: TraceLogger | None = None,
        approval_callback: ApprovalCallback | None = None,
    ):
        self.settings = settings
        self.text_llm = text_llm
        self.vision_llm = vision_llm
        self.tracer = tracer
        self.approval_callback = approval_callback

    def translate_page(
        self,
        *,
        page_image_path: Path,
        page_index: int,
        regions: list[TextRegion],
        memory: SeriesMemory,
        mode: str = "agentic",
    ) -> tuple[list[TextRegion], str, dict[str, Any]]:
        """翻译整页漫画的全部气泡，返回 (更新后的 regions, page_summary, 运行统计)。"""
        active_regions = [r for r in regions if r.enabled and r.source_text.strip()]
        if not active_regions:
            return regions, "", {"mode": mode, "steps": 0, "tool_calls": 0, "usage": Usage().model_dump()}

        if mode == "workflow":
            return self._run_workflow_mode(page_index, regions, active_regions, memory)
        return self._run_agentic_mode(page_image_path, page_index, regions, active_regions, memory)

    def _run_agentic_mode(
        self,
        page_image_path: Path,
        page_index: int,
        all_regions: list[TextRegion],
        active_regions: list[TextRegion],
        memory: SeriesMemory,
    ) -> tuple[list[TextRegion], str, dict[str, Any]]:
        registry = ToolRegistry(
            workspace_root=self.settings.workspace_dir,
            default_max_output_chars=self.settings.agent.tool_output_max_chars,
            require_approval_for_high_risk=self.settings.agent.require_approval_for_high_risk,
            dry_run=self.settings.agent.dry_run,
            approval_callback=self.approval_callback,
            tracer=self.tracer,
        )
        register_manga_tools(
            registry,
            settings=self.settings,
            memory=memory,
            page_image_path=page_image_path,
            regions=all_regions,
            vision_llm=self.vision_llm,
        )

        context_mgr = ContextManager(
            token_limit=self.settings.agent.context_token_limit,
            keep_recent_turns=self.settings.agent.context_keep_recent_turns,
            tracer=self.tracer,
        )

        loop = ReActAgentLoop(
            llm=self.text_llm,
            tools=registry,
            system_prompt=build_translator_system_prompt(self.settings, agentic=True),
            max_steps=self.settings.agent.max_steps,
            max_total_tokens=self.settings.agent.max_total_tokens,
            max_consecutive_tool_errors=self.settings.agent.max_consecutive_tool_errors,
            context_manager=context_mgr,
            tracer=self.tracer,
            agent_name=f"translator.page_{page_index}",
        )

        region_payload = [
            {
                "id": r.id,
                "order": r.order,
                "kind": r.kind.value,
                "orientation": r.orientation.value,
                "is_dark_bubble": r.is_dark_bubble,
                "source_text": r.source_text,
            }
            for r in sorted(active_regions, key=lambda x: x.order)
        ]

        user_prompt = (
            f"请汉化连载《{memory.series_name}》第 {page_index} 页的全部日文气泡（已按日漫右到左阅读顺序排列）：\n\n"
            f"{json.dumps(region_payload, ensure_ascii=False, indent=2)}\n\n"
            "请先善用工具检索连载术语、人物口癖、拟声词和气泡空间预算，必要时更新术语记忆，再输出最终 JSON。"
        )

        run_result: AgentRunResult = loop.run(user_prompt)
        summary = self._apply_translation_json(run_result.final_text, all_regions)

        stats = {
            "mode": "agentic",
            "steps": run_result.steps,
            "tool_calls": run_result.tool_calls_count,
            "tool_errors": run_result.tool_errors_count,
            "termination_reason": run_result.termination_reason,
            "succeeded": run_result.succeeded,
            "usage": run_result.usage.model_dump(),
        }
        return all_regions, summary, stats

    def _run_workflow_mode(
        self,
        page_index: int,
        all_regions: list[TextRegion],
        active_regions: list[TextRegion],
        memory: SeriesMemory,
    ) -> tuple[list[TextRegion], str, dict[str, Any]]:
        """确定性单次 Workflow 模式（预组装上下文，零工具循环开销）。"""
        snapshot = memory.get_context_snapshot(max_pages=4)
        budgets = {r.id: estimate_char_budget(r, self.settings)["comfortable_max_chars"] for r in active_regions}
        sfx_hints = {}
        for r in active_regions:
            if r.kind.value == "sfx":
                hit = lookup_sfx(r.source_text)
                if hit:
                    sfx_hints[r.source_text] = hit

        payload = [
            {
                "id": r.id,
                "order": r.order,
                "kind": r.kind.value,
                "max_chars_hint": budgets[r.id],
                "source_text": r.source_text,
            }
            for r in sorted(active_regions, key=lambda x: x.order)
        ]
        user_prompt = (
            f"连载《{memory.series_name}》第 {page_index} 页翻译任务：\n"
            f"【连载上下文与术语】\n{json.dumps(snapshot, ensure_ascii=False)}\n"
            f"【拟声词参考】\n{json.dumps(sfx_hints, ensure_ascii=False)}\n"
            f"【本页日文气泡】\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
            "请直接输出最终 JSON。"
        )

        resp = self.text_llm.chat(
            [Message.user(user_prompt)],
            system=build_translator_system_prompt(self.settings, agentic=False),
            json_mode=True,
            tag=f"workflow_translator.page_{page_index}",
        )
        summary = self._apply_translation_json(resp.message.text, all_regions)
        stats = {
            "mode": "workflow",
            "steps": 1,
            "tool_calls": 0,
            "tool_errors": 0,
            "termination_reason": "completed",
            "succeeded": True,
            "usage": resp.usage.model_dump(),
        }
        return all_regions, summary, stats

    def revise_regions(
        self,
        *,
        regions: list[TextRegion],
        feedback_items: list[dict[str, Any]],
        memory: SeriesMemory,
        round_index: int,
    ) -> tuple[list[TextRegion], Usage]:
        """针对校对反馈或气泡溢出报告，执行精准定向修订（Optimizer 环节）。"""
        current_items = [
            {
                "id": r.id,
                "order": r.order,
                "kind": r.kind.value,
                "source_text": r.source_text,
                "translated_text": r.translated_text,
                "speaker": r.speaker,
                "max_chars_hint": estimate_char_budget(r, self.settings)["comfortable_max_chars"],
            }
            for r in sorted(regions, key=lambda x: x.order)
            if r.enabled and r.source_text.strip()
        ]

        prompt = (
            f"以下是漫画页当前的初译结果与审校/排版反馈（第 {round_index} 轮修订）：\n\n"
            f"【术语表】\n{json.dumps(memory.glossary_map(), ensure_ascii=False)}\n\n"
            f"【当前译文】\n{json.dumps(current_items, ensure_ascii=False, indent=2)}\n\n"
            f"【必须修复的问题列表】\n{json.dumps(feedback_items, ensure_ascii=False, indent=2)}\n\n"
            "请只针对存在问题的气泡精准润色或精简字数，保持未报错气泡的优秀译文不变。"
            "严格返回 JSON：{\"translations\": [{\"id\": \"r01\", \"translated_text\": \"...\", \"notes\": \"...\"}]}"
        )

        resp = self.text_llm.chat(
            [Message.user(prompt)],
            system=build_translator_system_prompt(self.settings, agentic=False),
            json_mode=True,
            tag=f"optimizer.revise_round_{round_index}",
        )
        self._apply_translation_json(resp.message.text, regions)
        return regions, resp.usage

    @staticmethod
    def _apply_translation_json(raw_text: str, regions: list[TextRegion]) -> str:
        parsed = extract_json_dict(raw_text)
        by_id = {r.id: r for r in regions}
        for item in parsed.get("translations") or []:
            rid = str(item.get("id", ""))
            if rid in by_id:
                reg = by_id[rid]
                zh = str(item.get("translated_text", "") or "").strip()
                if zh:
                    reg.translated_text = zh
                if item.get("speaker"):
                    reg.speaker = str(item["speaker"]).strip()
                if item.get("emotion"):
                    reg.emotion = str(item["emotion"]).strip()
                if item.get("notes"):
                    reg.translator_notes = str(item["notes"]).strip()
        return str(parsed.get("page_summary", "") or "").strip()


def extract_json_dict(text: str) -> dict[str, Any]:
    """稳健提取模型输出中的 JSON 对象（容忍 Markdown 代码围栏与前后杂音）。"""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        s = cleaned.find("{")
        e = cleaned.rfind("}")
        if s != -1 and e != -1 and e > s:
            cleaned = cleaned[s : e + 1]
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}
