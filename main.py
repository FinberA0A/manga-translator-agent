"""
日本漫画汉化 Agent 统一 CLI 入口。

常用命令：
  python main.py check-env                           # 检查本机 API / 视觉引擎 / 中文字体环境
  python main.py demo                                # 使用当前配置的 LLM 一键汉化 3 页日漫演示话
  python main.py demo --mock                         # 零费用离线模式体验完整 ReAct + 校对 + 嵌字闭环
  python main.py translate ./raw_ch01 --series mymanga --cbz
  python main.py translate ./raw_ch01 --job-id xxx --resume   # 断点续跑
  python main.py eval --compare --k 2 --mock         # 量化对比 Agentic vs Workflow 及 pass^k
  python main.py trace                               # 查看最近运行的 JSONL Trace 摘要
  python main.py studio --port 8765                  # 启动本地可视化汉化工作台 + Trace 剖析器
  python main.py mcp                                 # 启动标准 JSON-RPC 2.0 MCP Server
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agents.orchestrator import MangaOrchestrator
from config.settings import PROJECT_ROOT, build_settings
from core.tool_registry import ToolSpec
from core.tracer import list_recent_traces, load_trace, summarize_trace
from eval.runner import run_eval_suite
from manga.models import RegionKind
from manga.typesetter import resolve_font_path
from scripts.generate_demo_manga import generate_demo_chapter

console = Console()


def _cli_hitl_approval(spec: ToolSpec, arguments: dict[str, Any]) -> bool:
    """高风险工具（HIGH）终端交互确认回调（HITL）。"""
    console.print(
        Panel.fit(
            f"[bold red]高风险工具执行确认（HITL）[/bold red]\n"
            f"工具名: [cyan]{spec.name}[/cyan]\n"
            f"说明: {spec.description}\n"
            f"参数: {json.dumps(arguments, ensure_ascii=False)}",
            border_style="red",
        )
    )
    ans = console.input("[bold yellow]是否批准执行？[y/N]: [/bold yellow]").strip().lower()
    return ans in ("y", "yes")


def cmd_check_env(_: argparse.Namespace) -> int:
    s = build_settings(mock=False)
    table = Table(title="日本漫画汉化 Agent 本机环境体检", show_lines=True)
    table.add_column("检查项", style="cyan")
    table.add_column("状态 / 当前值")
    table.add_column("说明", style="dim")

    table.add_row(
        "Text LLM (翻译/校对 Agent)",
        f"[green]已配置[/green] {s.text_llm.provider} / {s.text_llm.model}"
        if s.text_llm.is_configured
        else "[yellow]未配置 Key[/yellow]",
        s.text_llm.base_url,
    )
    table.add_row(
        "Vision LLM (在线读图/气泡检测)",
        f"[green]已配置[/green] {s.vision_llm.provider} / {s.vision_llm.model}"
        if s.vision_llm.is_configured
        else "[yellow]未配置（将自动使用本地 OpenCV / 侧车 / manga-ocr）[/yellow]",
        s.vision_llm.base_url,
    )

    for label, mod in [("本地 manga-ocr (日漫竖排OCR)", "manga_ocr"), ("本地 RapidOCR", "rapidocr_onnxruntime"), ("本地 LaMa GPU 修图", "simple_lama_inpainting")]:
        try:
            __import__(mod)
            status = "[green]已安装[/green]"
        except ImportError:
            status = "[dim]未安装（可选，见 requirements-local-vision.txt）[/dim]"
        table.add_row(label, status, f"pip 模块: {mod}")

    dialogue_font = resolve_font_path(RegionKind.DIALOGUE, s)
    narration_font = resolve_font_path(RegionKind.NARRATION, s)
    table.add_row("对话嵌字字体", dialogue_font or "[red]未找到[/red]", "自动探测本机粗黑/思源黑体")
    table.add_row("旁白嵌字字体", narration_font or "[red]未找到[/red]", "自动探测本机宋体/思源宋体")
    table.add_row("工作区目录", str(s.workspace_dir), "存放成品、Checkpoint、连载记忆与 Trace")
    console.print(table)
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    settings = build_settings(mock=args.mock)
    settings.agent.dry_run = args.dry_run
    if args.detector:
        settings.vision.detector_backend = args.detector
    if args.ocr:
        settings.vision.ocr_backend = args.ocr

    def on_progress(event: str, data: dict[str, Any]) -> None:
        if event == "page_start":
            console.print(
                f"[cyan]▶ 正在处理第 {data['page_index']}/{data['total_pages']} 页：[/cyan]{data['page_name']}"
            )
        elif event == "page_done":
            console.print(
                f"[green]✓ 第 {data['page_index']} 页完成[/green] "
                f"(气泡数: {data['regions']}, 状态: {data['status']})"
            )
        elif event == "page_skipped_from_checkpoint":
            console.print(f"[yellow]↷ 第 {data['page_index']} 页命中 Checkpoint，跳过重复翻译[/yellow]")

    orch = MangaOrchestrator(
        settings,
        approval_callback=_cli_hitl_approval,
        progress_callback=on_progress,
    )
    try:
        chapter = orch.translate_chapter(
            Path(args.input),
            series_name=args.series,
            chapter_name=args.chapter,
            output_dir=Path(args.output) if args.output else None,
            mode=args.mode,
            enable_proofread=not args.no_proofread,
            package_cbz=args.cbz,
            job_id=args.job_id,
            resume=args.resume,
        )
    finally:
        orch.close()

    _print_chapter_summary(chapter)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    settings = build_settings(mock=args.mock)
    demo_dir = settings.demo_dir
    if args.regenerate or not (demo_dir / "page_001.png").exists():
        paths = generate_demo_chapter(demo_dir)
        console.print(f"[green]已生成 {len(paths)} 页演示日漫生肉：[/green]{demo_dir}")

    if not args.mock and not settings.text_llm.is_configured:
        console.print("[yellow]未检测到有效 API Key，自动切换为 --mock 离线演示模式。[/yellow]")
        settings = build_settings(mock=True)

    ns = argparse.Namespace(
        input=str(demo_dir),
        series="星影の夜明け",
        chapter="ch01_demo",
        output=args.output,
        mode=args.mode,
        no_proofread=args.no_proofread,
        cbz=True,
        job_id=args.job_id,
        resume=args.resume,
        dry_run=False,
        mock=(settings.text_llm.provider == "mock"),
        detector=None,
        ocr=None,
    )
    return cmd_translate(ns)


def cmd_eval(args: argparse.Namespace) -> int:
    settings = build_settings(mock=args.mock)
    modes = ["agentic", "workflow"] if args.compare else [args.mode]
    reports = []
    for m in modes:
        console.print(f"\n[bold cyan]▶ 运行 Eval 基准：mode={m}, k={args.k}, provider={settings.text_llm.provider}[/bold cyan]")
        rep = run_eval_suite(settings, mode=m, k=args.k, limit=args.limit)
        reports.append(rep)

    table = Table(title="量化 Eval 汇总报表（含 pass^k 一致性）", show_lines=True)
    table.add_column("模式", style="cyan")
    table.add_column("模型")
    table.add_column("Case 数")
    table.add_column("单次通过率")
    table.add_column(f"pass^{args.k}")
    table.add_column("平均步数 / 工具")
    table.add_column("总 Token")
    table.add_column("平均耗时(ms)")

    for r in reports:
        pk = r[f"pass^{args.k}"]
        table.add_row(
            r["mode"],
            r["model"],
            str(r["num_cases"]),
            f"{r['single_trial_pass_rate'] * 100:.1f}%",
            f"[bold green]{pk * 100:.1f}%[/bold green]" if pk >= 0.85 else f"[yellow]{pk * 100:.1f}%[/yellow]",
            f"{r['avg_steps']} / {r['avg_tool_calls']}",
            str(r["total_tokens"]),
            str(r["avg_latency_ms"]),
        )
    console.print(table)
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    s = build_settings(mock=False)
    if args.file:
        p = s.traces_dir / Path(args.file).name
        if not p.exists():
            console.print(f"[red]未找到 Trace 文件: {p}[/red]")
            return 1
        summary = summarize_trace(p)
        console.print(Panel(json.dumps(summary, ensure_ascii=False, indent=2), title=f"Trace 汇总: {p.name}"))
        events = load_trace(p)
        for ev in events[: args.limit]:
            console.print(f"[cyan]#{ev['seq']:02d} [{ev['event_type']}][/cyan] +{ev['elapsed_ms']}ms")
            preview = json.dumps(ev["payload"], ensure_ascii=False)
            console.print(f"  {preview[:260]}{'...' if len(preview) > 260 else ''}")
        return 0

    traces = list_recent_traces(s.traces_dir, limit=15)
    table = Table(title="最近运行的 JSONL Trace 列表")
    table.add_column("文件名", style="cyan")
    table.add_column("LLM调用")
    table.add_column("工具调用(错)")
    table.add_column("护栏拦截")
    table.add_column("总Token")
    table.add_column("总耗时(ms)")
    for t in traces:
        table.add_row(
            t["trace_file"],
            str(t["llm_calls"]),
            f"{t['tool_calls']} ({t['tool_errors']})",
            str(t["guardrail_failures"]),
            str(t["total_tokens"]),
            str(t["total_elapsed_ms"]),
        )
    console.print(table)
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    import uvicorn
    from web.server import create_app

    console.print(
        Panel.fit(
            f"[bold green]Manga Translator Agent Studio 已启动[/bold green]\n"
            f"浏览器打开: [cyan]http://{args.host}:{args.port}[/cyan]\n"
            f"包含：漫画对比工作台 · 逐气泡实时重嵌字 · Agent Trace 时间线剖析器 · Eval 看板",
            border_style="green",
        )
    )
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from mcp_server.server import MangaMCPServer

    MangaMCPServer(mock=args.mock).serve_stdio()
    return 0


def _print_chapter_summary(chapter: Any) -> None:
    usage = chapter.total_usage
    console.print(
        Panel(
            f"[bold green]汉化完成！[/bold green]\n"
            f"Job ID: [cyan]{chapter.job_id}[/cyan]\n"
            f"输出目录: [cyan]{chapter.output_dir}[/cyan]\n"
            f"双语台本: [cyan]{Path(chapter.output_dir) / 'bilingual_script.md'}[/cyan]\n"
            f"Trace 日志: [cyan]{chapter.trace_file}[/cyan]\n"
            f"累计 Token: {usage.get('total_tokens', 0)} (估算成本: ${usage.get('estimated_cost_usd', 0.0)})",
            title=f"{chapter.series_name} / {chapter.chapter_name}",
            border_style="green",
        )
    )
    table = Table(title="译文结果预览（按日漫右到左阅读顺序）", show_lines=True)
    table.add_column("页/序", style="cyan", width=8)
    table.add_column("类型", width=10)
    table.add_column("说话人", width=10)
    table.add_column("日文原文")
    table.add_column("中文译文", style="bold green")
    table.add_column("字号", width=7)

    for page in chapter.pages:
        for reg in sorted(page.regions, key=lambda r: r.order):
            fs = f"{reg.layout_metric.font_size}px" if reg.layout_metric else "-"
            table.add_row(
                f"P{page.page_index}#{reg.order}",
                reg.kind.value,
                reg.speaker or "-",
                reg.source_text,
                reg.translated_text,
                fs,
            )
    console.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="日本漫画汉化 Agent 工程系统")
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("check-env", help="检查本机 API、视觉工具链与中文字体环境")
    p_env.set_defaults(func=cmd_check_env)

    p_tr = sub.add_parser("translate", help="汉化单张图片、章节目录、CBZ/ZIP 或 PDF")
    p_tr.add_argument("input", help="输入图片/目录/CBZ/PDF 路径")
    p_tr.add_argument("--series", default="my_manga", help="漫画连载名（用于跨话术语表与角色记忆）")
    p_tr.add_argument("--chapter", default="ch01", help="章节名")
    p_tr.add_argument("--output", default=None, help="自定义输出目录")
    p_tr.add_argument("--mode", choices=["agentic", "workflow"], default="agentic", help="执行范式")
    p_tr.add_argument("--detector", choices=["auto", "vlm", "opencv", "hybrid", "mock"], default=None)
    p_tr.add_argument("--ocr", choices=["auto", "vlm", "manga_ocr", "rapidocr", "mock"], default=None)
    p_tr.add_argument("--no-proofread", action="store_true", help="关闭 Evaluator-Optimizer 校对闭环")
    p_tr.add_argument("--cbz", action="store_true", help="同时打包为 .cbz 漫画阅读包")
    p_tr.add_argument("--job-id", default=None, help="指定 Job ID（配合 --resume 实现断点续跑）")
    p_tr.add_argument("--resume", action="store_true", help="从 Checkpoint 断点续跑")
    p_tr.add_argument("--dry-run", action="store_true", help="演练模式（拦截中/高风险写操作）")
    p_tr.add_argument("--mock", action="store_true", help="使用离线确定性 Mock 模型（0 API 费用）")
    p_tr.set_defaults(func=cmd_translate)

    p_demo = sub.add_parser("demo", help="生成并端到端汉化 3 页内置日本漫画演示章节")
    p_demo.add_argument("--mode", choices=["agentic", "workflow"], default="agentic")
    p_demo.add_argument("--mock", action="store_true", help="使用离线 Mock 演示")
    p_demo.add_argument("--no-proofread", action="store_true")
    p_demo.add_argument("--regenerate", action="store_true", help="重新生成演示生肉图片")
    p_demo.add_argument("--output", default=None)
    p_demo.add_argument("--job-id", default=None)
    p_demo.add_argument("--resume", action="store_true")
    p_demo.set_defaults(func=cmd_demo)

    p_eval = sub.add_parser("eval", help="运行量化 Eval 跑批与 pass^k 一致性基准")
    p_eval.add_argument("--mode", choices=["agentic", "workflow"], default="agentic")
    p_eval.add_argument("--compare", action="store_true", help="同时对比 agentic 与 workflow 两种范式")
    p_eval.add_argument("--k", type=int, default=1, help="pass^k 重复测试次数")
    p_eval.add_argument("--limit", type=int, default=None, help="仅运行前 N 条 Case")
    p_eval.add_argument("--mock", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_trace = sub.add_parser("trace", help="查看 JSONL Trace 归因日志")
    p_trace.add_argument("--file", default=None, help="指定要展开的 trace 文件名")
    p_trace.add_argument("--limit", type=int, default=40, help="最多显示前 N 条事件")
    p_trace.set_defaults(func=cmd_trace)

    p_studio = sub.add_parser("studio", help="启动本地可视化汉化工作台 + Trace Inspector")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    p_studio.set_defaults(func=cmd_studio)

    p_mcp = sub.add_parser("mcp", help="启动标准 JSON-RPC 2.0 over stdio MCP Server")
    p_mcp.add_argument("--mock", action="store_true")
    p_mcp.set_defaults(func=cmd_mcp)

    return parser


def main() -> int:
    # 确保在任意工作目录下都能正确 import 本项目模块
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
