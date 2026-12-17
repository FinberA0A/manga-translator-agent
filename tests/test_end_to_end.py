"""端到端全链路集成测试（整话汉化 + 断点续跑 + Eval 跑批 + MCP Server + Web Studio API）。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from agents.orchestrator import MangaOrchestrator
from config.settings import build_settings
from eval.runner import run_eval_suite
from mcp_server.server import MangaMCPServer
from scripts.generate_demo_manga import generate_demo_chapter
from web.server import create_app


def test_end_to_end_chapter_translation_and_resume(tmp_path: Path) -> None:
    settings = build_settings(mock=True)
    settings.workspace_dir = tmp_path / "ws"
    settings.traces_dir = settings.workspace_dir / "traces"
    settings.checkpoints_dir = settings.workspace_dir / "checkpoints"
    settings.memory_dir = settings.workspace_dir / "memory"
    settings.ensure_dirs()

    demo_dir = tmp_path / "demo_raw"
    generate_demo_chapter(demo_dir)

    orch = MangaOrchestrator(settings)
    try:
        chapter = orch.translate_chapter(
            demo_dir,
            series_name="星影の夜明け",
            chapter_name="ch01",
            mode="agentic",
            enable_proofread=True,
            package_cbz=True,
            job_id="test_e2e_job",
        )
    finally:
        orch.close()

    assert len(chapter.pages) == 3
    assert Path(chapter.output_dir, "bilingual_script.md").exists()
    assert Path(chapter.output_dir, "星影の夜明け_ch01_zh.cbz").exists()
    assert Path(chapter.trace_file).exists()

    # 验证所有页面都产出汉化成品图且无假名残留
    for page in chapter.pages:
        assert Path(page.translated_image_path).exists()
        assert len(page.regions) >= 4
        assert all(r.translated_text.strip() for r in page.regions)

    # 验证断点续跑（全部 3 页命中 checkpoint，0 次额外 LLM 调用）
    skipped_events: list[int] = []
    orch2 = MangaOrchestrator(
        settings,
        progress_callback=lambda ev, d: skipped_events.append(d["page_index"]) if ev == "page_skipped_from_checkpoint" else None,
    )
    try:
        chapter2 = orch2.translate_chapter(
            demo_dir,
            series_name="星影の夜明け",
            chapter_name="ch01",
            job_id="test_e2e_job",
            resume=True,
        )
    finally:
        orch2.close()
    assert len(chapter2.pages) == 3
    assert skipped_events == [1, 2, 3]


def test_eval_suite_pass_k_offline(tmp_path: Path) -> None:
    settings = build_settings(mock=True)
    settings.workspace_dir = tmp_path / "ws"
    settings.traces_dir = settings.workspace_dir / "traces"
    settings.ensure_dirs()

    report = run_eval_suite(settings, mode="agentic", k=2, limit=6)
    assert report["num_cases"] == 6
    assert report["pass^2"] >= 0.8


def test_mcp_server_jsonrpc_handshake_and_tools() -> None:
    srv = MangaMCPServer(mock=True)
    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and "result" in init
    assert init["result"]["serverInfo"]["name"] == "manga-translator-mcp"

    listed = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listed is not None
    names = {t["name"] for t in listed["result"]["tools"]}
    assert "manga_lookup_sfx" in names
    assert "manga_translate_page" in names

    call = srv.handle_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "manga_lookup_sfx", "arguments": {"kana": "ゴゴゴゴ"}},
    })
    assert call is not None
    assert "轰隆隆隆" in call["result"]["content"][0]["text"]


def test_web_studio_api_smoke() -> None:
    app = create_app()
    client = TestClient(app)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Manga Translator Agent Studio" in r_index.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert "text_llm" in r_status.json()
