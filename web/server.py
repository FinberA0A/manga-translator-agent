"""
本地可视化日本漫画汉化工作台 + Agent Trace Inspector（FastAPI 后端，零 Node.js 依赖）。

启动方式：
  python main.py studio --port 8765
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agents.orchestrator import MangaOrchestrator
from config.settings import PROJECT_ROOT, build_settings
from core.tracer import list_recent_traces, load_trace, summarize_trace
from eval.runner import run_eval_suite
from manga.memory import SeriesMemory
from manga.models import ChapterProject, Orientation
from scripts.generate_demo_manga import generate_demo_chapter

STATIC_DIR = Path(__file__).resolve().parent / "static"


class UpdateRegionRequest(BaseModel):
    region_id: str
    translated_text: str
    orientation_override: str | None = None
    font_size_override: int | None = None
    enabled: bool = True


class GlossaryUpsertRequest(BaseModel):
    source_jp: str
    target_zh: str
    category: str = "term"
    notes: str = ""


class EvalRunRequest(BaseModel):
    mode: str = "agentic"
    k: int = 1
    mock: bool = True
    limit: int | None = 6


def create_app() -> FastAPI:
    app = FastAPI(title="Manga Translator Agent Studio", version="1.0.0")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        s = build_settings(mock=False)
        s.ensure_dirs()
        return {
            "text_llm": {
                "provider": s.text_llm.provider,
                "model": s.text_llm.model,
                "configured": s.text_llm.is_configured,
                "base_url": s.text_llm.base_url,
            },
            "vision_llm": {
                "provider": s.vision_llm.provider,
                "model": s.vision_llm.model,
                "configured": s.vision_llm.is_configured,
                "base_url": s.vision_llm.base_url,
            },
            "vision_pipeline": s.vision.model_dump(),
            "recent_traces": list_recent_traces(s.traces_dir, limit=15),
        }

    @app.get("/api/jobs")
    def list_jobs() -> dict[str, Any]:
        s = build_settings(mock=False)
        outputs_dir = s.workspace_dir / "outputs"
        jobs: list[dict[str, Any]] = []
        if outputs_dir.exists():
            for proj_file in sorted(
                outputs_dir.glob("*/chapter.project.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ):
                try:
                    ch = ChapterProject.model_validate_json(proj_file.read_text(encoding="utf-8"))
                    jobs.append({
                        "job_id": ch.job_id,
                        "series_name": ch.series_name,
                        "chapter_name": ch.chapter_name,
                        "pages_count": len(ch.pages),
                        "status": ch.status,
                        "total_usage": ch.total_usage,
                        "trace_file": Path(ch.trace_file).name if ch.trace_file else "",
                    })
                except Exception:
                    continue
        return {"jobs": jobs}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        proj_file = _resolve_job_project_file(job_id)
        return json.loads(proj_file.read_text(encoding="utf-8"))

    @app.post("/api/translate/demo")
    def translate_demo(
        mode: str = Query("agentic"),
        mock: bool = Query(False),
        enable_proofread: bool = Query(True),
    ) -> dict[str, Any]:
        settings = build_settings(mock=mock)
        if not mock and not settings.text_llm.is_configured:
            # 自动优雅降级或提示
            raise HTTPException(
                status_code=400,
                detail="未检测到有效 TEXT_LLM API Key，请勾选「离线 Mock 模式」或在 .env 中配置 DEEPSEEK_API_KEY。",
            )
        demo_dir = settings.demo_dir
        if not (demo_dir / "page_001.png").exists():
            generate_demo_chapter(demo_dir)

        orch = MangaOrchestrator(settings)
        try:
            chapter = orch.translate_chapter(
                demo_dir,
                series_name="星影の夜明け",
                chapter_name="ch01_demo",
                mode=mode,
                enable_proofread=enable_proofread,
                package_cbz=True,
            )
        finally:
            orch.close()
        return chapter.model_dump()

    @app.post("/api/translate/upload")
    async def translate_upload(
        files: list[UploadFile] = File(...),
        series_name: str = Form("custom_manga"),
        chapter_name: str = Form("ch01"),
        mode: str = Form("agentic"),
        mock: bool = Form(False),
        enable_proofread: bool = Form(True),
    ) -> dict[str, Any]:
        settings = build_settings(mock=mock)
        upload_id = uuid.uuid4().hex[:8]
        upload_dir = settings.workspace_dir / "uploads" / upload_id
        upload_dir.mkdir(parents=True, exist_ok=True)

        saved_files: list[Path] = []
        for idx, up in enumerate(files, start=1):
            fname = Path(up.filename or f"page_{idx:03d}.png").name
            dest = upload_dir / fname
            content = await up.read()
            dest.write_bytes(content)
            saved_files.append(dest)

        target_input = saved_files[0] if len(saved_files) == 1 else upload_dir
        orch = MangaOrchestrator(settings)
        try:
            chapter = orch.translate_chapter(
                target_input,
                series_name=series_name,
                chapter_name=chapter_name,
                mode=mode,
                enable_proofread=enable_proofread,
                package_cbz=True,
            )
        finally:
            orch.close()
        return chapter.model_dump()

    @app.post("/api/jobs/{job_id}/page/{page_index}/update-region")
    def update_region_and_retypeset(job_id: str, page_index: int, req: UpdateRegionRequest) -> dict[str, Any]:
        proj_file = _resolve_job_project_file(job_id)
        chapter = ChapterProject.model_validate_json(proj_file.read_text(encoding="utf-8"))

        target_page = next((p for p in chapter.pages if p.page_index == page_index), None)
        if not target_page:
            raise HTTPException(status_code=404, detail=f"未找到第 {page_index} 页")

        target_region = next((r for r in target_page.regions if r.id == req.region_id), None)
        if not target_region:
            raise HTTPException(status_code=404, detail=f"未找到气泡 {req.region_id}")

        target_region.translated_text = req.translated_text
        target_region.enabled = req.enabled
        target_region.font_size_override = req.font_size_override
        if req.orientation_override in ("vertical", "horizontal"):
            target_region.orientation_override = Orientation(req.orientation_override)
        else:
            target_region.orientation_override = None

        settings = build_settings(mock=True)
        orch = MangaOrchestrator(settings)
        try:
            orch.retypeset_page(target_page)
        finally:
            orch.close()

        proj_file.write_text(chapter.model_dump_json(indent=2), encoding="utf-8")
        return target_page.model_dump()

    @app.get("/api/image")
    def serve_image(path: str = Query(...)) -> FileResponse:
        # 仅允许读取项目目录（workspace / demo_manga）下的图片，防止任意文件读取漏洞
        p = Path(path).resolve()
        try:
            p.relative_to(PROJECT_ROOT.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="禁止访问项目沙箱目录之外的文件") from exc
        if not p.exists() or not p.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        return FileResponse(str(p))

    @app.get("/api/traces")
    def api_list_traces() -> dict[str, Any]:
        s = build_settings(mock=False)
        return {"traces": list_recent_traces(s.traces_dir, limit=30)}

    @app.get("/api/traces/{trace_name}")
    def api_get_trace(trace_name: str) -> dict[str, Any]:
        s = build_settings(mock=False)
        safe_name = Path(trace_name).name
        p = s.traces_dir / safe_name
        if not p.exists():
            raise HTTPException(status_code=404, detail="Trace 文件不存在")
        return {
            "summary": summarize_trace(p),
            "events": load_trace(p),
        }

    @app.get("/api/memory/{series_name}")
    def api_get_memory(series_name: str) -> dict[str, Any]:
        s = build_settings(mock=False)
        mem = SeriesMemory(s.memory_dir, series_name)
        return mem.data.model_dump()

    @app.post("/api/memory/{series_name}/glossary")
    def api_upsert_glossary(series_name: str, req: GlossaryUpsertRequest) -> dict[str, Any]:
        s = build_settings(mock=False)
        mem = SeriesMemory(s.memory_dir, series_name)
        entry = mem.upsert_glossary(req.source_jp, req.target_zh, category=req.category, notes=req.notes)
        return {"status": "saved", "entry": entry.model_dump()}

    @app.post("/api/eval/run")
    def api_run_eval(req: EvalRunRequest) -> dict[str, Any]:
        s = build_settings(mock=req.mock)
        return run_eval_suite(s, mode=req.mode, k=req.k, limit=req.limit)

    return app


def _resolve_job_project_file(job_id: str) -> Path:
    s = build_settings(mock=False)
    safe_id = Path(job_id).name
    proj = s.workspace_dir / "outputs" / safe_id / "chapter.project.json"
    if not proj.exists():
        raise HTTPException(status_code=404, detail=f"未找到任务 `{job_id}`")
    return proj
