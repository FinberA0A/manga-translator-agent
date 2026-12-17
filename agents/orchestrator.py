"""
日本漫画汉化总控编排器（MangaOrchestrator）。

将「确定性图像处理 Workflow」与「自主决策 Agent 闭环」优雅结合（Anthropic 最佳实践）：
- 确定性阶段：输入解包 -> 气泡检测与日漫右到左排序 -> OCR -> 智能涂白 -> 专业竖排/横排嵌字 -> 导出成品与双语台本
- 智能体阶段：
  1. ReAct 翻译 Agent（查术语/记忆/拟声词/字数预算 + 沉淀新记忆）
  2. Evaluator-Optimizer 校对审校闭环（确定性 Guardrails + 5 维质量打分 + 定向修订）
  3. **排版溢出反馈闭环**：嵌字后如果发现气泡最小字号仍溢出，自动将物理溢出报告回传翻译 Agent 精简重译并重新嵌字！
- 工程韧性：
  - 每完成 1 页立即原子保存 Checkpoint（`Ctrl+C` 中断后可用 `--resume <job_id>` 无缝续跑）
  - 全链路写入脱敏 JSONL Trace，随时在 CLI 或 Web Studio 剖析每一步！
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agents.proofreader import ProofreaderEvaluatorOptimizer
from agents.translator_agent import MangaTranslatorAgent
from config.settings import Settings
from core.checkpoint import CheckpointStore
from core.guardrails import MangaGuardrails
from core.llm_client import ModelClient
from core.tool_registry import ApprovalCallback
from core.tracer import TraceLogger
from core.types import Usage
from manga.detector import MangaBubbleDetector
from manga.ingestion import (
    collect_input_images,
    export_bilingual_script_markdown,
    export_cbz,
    save_page_project,
)
from manga.inpainter import MangaInpainter
from manga.memory import SeriesMemory
from manga.models import ChapterProject, PageProject
from manga.ocr import MangaOCR
from manga.typesetter import MangaTypesetter

ProgressCallback = Callable[[str, dict[str, Any]], None]


class MangaOrchestrator:
    """整话/单页日本漫画汉化端到端总控编排器。"""

    def __init__(
        self,
        settings: Settings,
        *,
        tracer: TraceLogger | None = None,
        approval_callback: ApprovalCallback | None = None,
        progress_callback: ProgressCallback | None = None,
    ):
        self.settings = settings
        self.settings.ensure_dirs()
        self.tracer = tracer or TraceLogger(settings.traces_dir, task_name="manga_chapter_translate")
        self.progress_callback = progress_callback

        self.text_llm = ModelClient(settings.text_llm, tracer=self.tracer)
        self.vision_llm = ModelClient(settings.vision_llm, tracer=self.tracer)
        self.guardrails = MangaGuardrails(tracer=self.tracer)
        self.checkpoints = CheckpointStore(settings.checkpoints_dir, tracer=self.tracer)

        self.detector = MangaBubbleDetector(settings, vision_llm=self.vision_llm)
        self.ocr = MangaOCR(settings, vision_llm=self.vision_llm)
        self.inpainter = MangaInpainter(settings)
        self.typesetter = MangaTypesetter(settings)

        self.translator = MangaTranslatorAgent(
            settings=settings,
            text_llm=self.text_llm,
            vision_llm=self.vision_llm,
            tracer=self.tracer,
            approval_callback=approval_callback,
        )
        self.proofreader = ProofreaderEvaluatorOptimizer(
            settings=settings,
            text_llm=self.text_llm,
            translator=self.translator,
            guardrails=self.guardrails,
            tracer=self.tracer,
        )

    def close(self) -> None:
        self.text_llm.close()
        self.vision_llm.close()

    def translate_chapter(
        self,
        input_path: Path,
        *,
        series_name: str = "demo_series",
        chapter_name: str = "ch01",
        output_dir: Path | None = None,
        mode: str = "agentic",
        enable_proofread: bool = True,
        package_cbz: bool = False,
        job_id: str | None = None,
        resume: bool = False,
    ) -> ChapterProject:
        """
        汉化单页、章节目录或 `.cbz/.zip/.pdf` 压缩包，支持断点续跑。
        """
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        job_id = job_id or f"{series_name}_{chapter_name}_{ts}_{uuid.uuid4().hex[:6]}"
        out_root = Path(output_dir) if output_dir else (self.settings.workspace_dir / "outputs" / job_id)
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "cleaned").mkdir(exist_ok=True)
        (out_root / "translated").mkdir(exist_ok=True)
        (out_root / "projects").mkdir(exist_ok=True)

        image_paths = collect_input_images(input_path, extract_dir=out_root / "_extracted")
        if not image_paths:
            raise ValueError(f"在 `{input_path}` 中未找到任何可处理的漫画图片。")

        memory = SeriesMemory(self.settings.memory_dir, series_name=series_name)
        completed_map: dict[int, PageProject] = {}
        cumulative_usage = Usage()

        # 断点续跑加载
        if resume and self.checkpoints.exists(job_id):
            saved = self.checkpoints.load(job_id) or {}
            for page_dict in saved.get("completed_pages", []):
                pg = PageProject.model_validate(page_dict)
                completed_map[pg.page_index] = pg
            self._emit("resume_loaded", {"job_id": job_id, "restored_pages": len(completed_map)})

        pages: list[PageProject] = []
        total_pages = len(image_paths)

        for idx, img_path in enumerate(image_paths, start=1):
            if idx in completed_map:
                self._emit("page_skipped_from_checkpoint", {"page_index": idx, "page_name": img_path.name})
                pages.append(completed_map[idx])
                continue

            self._emit("page_start", {"page_index": idx, "total_pages": total_pages, "page_name": img_path.name})
            page_proj, page_usage = self.process_single_page(
                image_path=img_path,
                page_index=idx,
                memory=memory,
                out_root=out_root,
                chapter_name=chapter_name,
                mode=mode,
                enable_proofread=enable_proofread,
            )
            cumulative_usage.add(page_usage)
            pages.append(page_proj)

            # 每页完成立刻原子落盘 Checkpoint + 页面可编辑工程文件
            save_page_project(page_proj, out_root / "projects" / f"page_{idx:03d}.project.json")
            self.checkpoints.save(
                job_id,
                {
                    "job_id": job_id,
                    "series_name": series_name,
                    "chapter_name": chapter_name,
                    "output_dir": str(out_root),
                    "total_pages": total_pages,
                    "status": "in_progress" if idx < total_pages else "completed",
                    "completed_pages": [p.model_dump() for p in pages],
                },
            )
            self._emit(
                "page_done",
                {
                    "page_index": idx,
                    "total_pages": total_pages,
                    "regions": len(page_proj.regions),
                    "status": page_proj.status,
                },
            )

        chapter = ChapterProject(
            job_id=job_id,
            series_name=series_name,
            chapter_name=chapter_name,
            output_dir=str(out_root),
            trace_file=str(self.tracer.trace_path),
            pages=pages,
            total_usage=cumulative_usage.model_dump(),
            status="completed",
        )

        # 保存整话总索引 + 双语台本 Markdown
        (out_root / "chapter.project.json").write_text(chapter.model_dump_json(indent=2), encoding="utf-8")
        export_bilingual_script_markdown(chapter, out_root / "bilingual_script.md")
        if package_cbz:
            export_cbz(chapter, out_root / f"{series_name}_{chapter_name}_zh.cbz")

        self.tracer.log(
            "run_end",
            {
                "job_id": job_id,
                "pages": len(pages),
                "total_usage": chapter.total_usage,
                "output_dir": str(out_root),
            },
        )
        return chapter

    def process_single_page(
        self,
        *,
        image_path: Path,
        page_index: int,
        memory: SeriesMemory,
        out_root: Path,
        chapter_name: str = "ch01",
        mode: str = "agentic",
        enable_proofread: bool = True,
    ) -> tuple[PageProject, Usage]:
        """执行单页完整汉化流水线（检测 -> OCR -> 涂白 -> Agent 翻译 -> 审校 -> 嵌字 -> 溢出自愈）。"""
        page_usage = Usage()
        guardrail_reports: list[dict[str, Any]] = []

        # 1. 输入护栏检查
        in_report = self.guardrails.check_input_image(image_path)
        guardrail_reports.append(in_report.to_dict())
        if not in_report.passed:
            raise ValueError(f"输入图片校验未通过: {in_report.to_dict()}")

        # 2. 气泡检测 + 日漫右到左排序
        regions, width, height = self.detector.detect(image_path)

        # 3. OCR 识别与振假名清洗
        regions = self.ocr.recognize_regions(image_path, regions)

        # 4. 智能涂白（保护气泡边框）
        cleaned_path = out_root / "cleaned" / f"page_{page_index:03d}_cleaned.png"
        self.inpainter.clean_page(image_path, regions, cleaned_path)

        # 5. 核心翻译（Agentic ReAct 或 Fast Workflow）
        regions, page_summary, agent_stats = self.translator.translate_page(
            page_image_path=image_path,
            page_index=page_index,
            regions=regions,
            memory=memory,
            mode=mode,
        )
        page_usage.add(Usage.model_validate(agent_stats.get("usage", {})))

        # 6. 校对审校闭环（Evaluator-Optimizer）
        qa_history = []
        qa_passed = True
        if enable_proofread and any(r.source_text.strip() for r in regions):
            regions, qa_history, pr_guardrails, pr_usage, qa_passed = self.proofreader.evaluate_and_optimize(
                regions=regions,
                memory=memory,
                page_index=page_index,
            )
            guardrail_reports.extend(pr_guardrails)
            page_usage.add(pr_usage)

        # 7. 专业漫画嵌字（竖排/横排自动适配）
        translated_path = out_root / "translated" / f"page_{page_index:03d}_zh.png"
        _, layout_metrics = self.typesetter.render_page(cleaned_path, regions, translated_path)
        layout_report = self.guardrails.check_layout_metrics([m.model_dump() for m in layout_metrics])
        guardrail_reports.append(layout_report.to_dict())

        # 8. 溢出闭环自愈：如果某些气泡最小字号仍溢出，让翻译 Agent 定向精简字数再重新嵌字！
        if not layout_report.passed and self.settings.manga.enable_overflow_feedback:
            overflow_feedback = [
                {
                    "region_id": m.region_id,
                    "severity": "high",
                    "category": "bubble_overflow",
                    "feedback": (
                        f"气泡 `{m.region_id}` 嵌字溢出（当前 {m.char_count} 字，建议精简至 {m.recommended_max_chars} 字以内），"
                        "请在保留核心语义与语气的前提下大幅精简译文。"
                    ),
                }
                for m in layout_metrics
                if m.overflow
            ]
            if overflow_feedback:
                regions, fix_usage = self.translator.revise_regions(
                    regions=regions,
                    feedback_items=overflow_feedback,
                    memory=memory,
                    round_index=99,
                )
                page_usage.add(fix_usage)
                _, layout_metrics = self.typesetter.render_page(cleaned_path, regions, translated_path)
                recheck = self.guardrails.check_layout_metrics([m.model_dump() for m in layout_metrics])
                guardrail_reports.append(recheck.to_dict())

        # 9. 将本页剧情摘要沉淀进连载记忆，供下一页参考
        if page_summary:
            memory.add_page_summary(chapter_name, page_index, page_summary)

        page_proj = PageProject(
            page_index=page_index,
            page_name=image_path.name,
            source_image_path=str(image_path.resolve()),
            width=width,
            height=height,
            cleaned_image_path=str(cleaned_path.resolve()),
            translated_image_path=str(translated_path.resolve()),
            regions=regions,
            page_summary=page_summary,
            qa_history=qa_history,
            guardrail_reports=guardrail_reports,
            agent_stats=agent_stats,
            status="translated" if qa_passed else "needs_review",
        )
        return page_proj, page_usage

    def retypeset_page(self, page_project: PageProject) -> PageProject:
        """在 Web Studio 手动编辑某个气泡的译文/字号/方向后，0.2 秒极速重新嵌字！"""
        cleaned = Path(page_project.cleaned_image_path)
        output = Path(page_project.translated_image_path)
        if not cleaned.exists():
            self.inpainter.clean_page(Path(page_project.source_image_path), page_project.regions, cleaned)
        self.typesetter.render_page(cleaned, page_project.regions, output)
        return page_project

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.progress_callback:
            self.progress_callback(event, data)
