"""
第 6 章实战：零外部 SDK 依赖的纯 Python MCP Server（JSON-RPC 2.0 over stdio）。

对应 study-plan.md 第 6 章：
> "读完 MCP 架构与传输层并完成 MCP 风格工具服务解耦"

你可以在任何支持 MCP 的宿主（如 Cursor、Claude Desktop 或你自己的 MCP Client）里直接挂载本服务，
将日本漫画汉化能力作为标准化的 Tools & Resources 暴露出去！

支持的标准 MCP 方法：
- `initialize`
- `notifications/initialized`
- `tools/list`
- `tools/call`
- `resources/list`
- `resources/read`

暴露的漫画工具：
1. `manga_lookup_sfx`：查询日漫拟声词专业中文译法
2. `manga_glossary_manage`：读取或写入指定漫画连载的跨话术语表
3. `manga_check_guardrails`：对译文执行日文假名残留 / 术语一致性 / 元文本泄露护栏检查
4. `manga_translate_page`：端到端汉化一张日本漫画图片并输出成品路径与双语台本
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from agents.orchestrator import MangaOrchestrator
from config.settings import build_settings
from core.guardrails import MangaGuardrails
from manga.memory import SeriesMemory
from manga.sfx_dict import lookup_sfx, search_sfx


class MangaMCPServer:
    """标准 JSON-RPC 2.0 MCP Server 实现（清晰展示协议握手与工具解耦全貌）。"""

    PROTOCOL_VERSION = "2024-11-05"
    SERVER_INFO = {"name": "manga-translator-mcp", "version": "1.0.0"}

    def __init__(self, mock: bool = False):
        self.settings = build_settings(mock=mock)
        self.settings.ensure_dirs()

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        # Notification（无 id）不需要回复
        if req_id is None:
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": self.SERVER_INFO,
                }
            elif method == "tools/list":
                result = {"tools": self._list_tools()}
            elif method == "tools/call":
                result = self._call_tool(params.get("name", ""), params.get("arguments") or {})
            elif method == "resources/list":
                result = {"resources": self._list_resources()}
            elif method == "resources/read":
                result = self._read_resource(params.get("uri", ""))
            elif method == "ping":
                result = {}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"},
            }

    def _list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "manga_lookup_sfx",
                "description": "查询日本漫画拟声词（如 ドキドキ、シーン、ゴゴゴゴ）的地道中文译法与场景释义。",
                "inputSchema": {
                    "type": "object",
                    "properties": {"kana": {"type": "string"}},
                    "required": ["kana"],
                },
            },
            {
                "name": "manga_glossary_manage",
                "description": "读取或更新某部漫画连载的持久化术语表。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "series_name": {"type": "string"},
                        "action": {"type": "string", "enum": ["list", "upsert"]},
                        "source_jp": {"type": "string"},
                        "target_zh": {"type": "string"},
                        "category": {"type": "string"},
                    },
                    "required": ["series_name", "action"],
                },
            },
            {
                "name": "manga_check_guardrails",
                "description": "对日漫中文译文执行确定性护栏校验（假名残留、术语一致、元文本泄露）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source_text": {"type": "string"},
                        "translated_text": {"type": "string"},
                        "glossary": {"type": "object"},
                    },
                    "required": ["source_text", "translated_text"],
                },
            },
            {
                "name": "manga_translate_page",
                "description": "端到端汉化一张日本漫画图片（检测->OCR->涂白->Agent翻译->审校->竖排嵌字）。",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string"},
                        "series_name": {"type": "string"},
                        "mode": {"type": "string", "enum": ["agentic", "workflow"]},
                    },
                    "required": ["image_path"],
                },
            },
        ]

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "manga_lookup_sfx":
            kana = str(args.get("kana", ""))
            hit = lookup_sfx(kana)
            payload = {"matched": bool(hit), "result": hit, "similar": search_sfx(kana, limit=5)}
            return _mcp_text_content(payload)

        if name == "manga_glossary_manage":
            mem = SeriesMemory(self.settings.memory_dir, str(args.get("series_name", "default")))
            if args.get("action") == "upsert":
                entry = mem.upsert_glossary(
                    str(args.get("source_jp", "")),
                    str(args.get("target_zh", "")),
                    category=str(args.get("category", "term")),
                )
                return _mcp_text_content({"status": "saved", "entry": entry.model_dump()})
            return _mcp_text_content({"entries": mem.lookup_glossary("", limit=50)})

        if name == "manga_check_guardrails":
            gr = MangaGuardrails()
            report = gr.check_translations(
                [{"id": "r01", "source_text": args.get("source_text", ""), "translated_text": args.get("translated_text", "")}],
                glossary=args.get("glossary") or {},
            )
            return _mcp_text_content(report.to_dict())

        if name == "manga_translate_page":
            img_path = Path(str(args["image_path"]))
            orch = MangaOrchestrator(self.settings)
            try:
                chapter = orch.translate_chapter(
                    img_path,
                    series_name=str(args.get("series_name", "mcp_series")),
                    mode=str(args.get("mode", "agentic")),
                )
            finally:
                orch.close()
            page = chapter.pages[0]
            return _mcp_text_content({
                "translated_image": page.translated_image_path,
                "page_summary": page.page_summary,
                "regions": [
                    {"id": r.id, "jp": r.source_text, "zh": r.translated_text, "speaker": r.speaker}
                    for r in page.regions
                ],
                "trace_file": chapter.trace_file,
            })

        return {
            "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
            "isError": True,
        }

    def _list_resources(self) -> list[dict[str, Any]]:
        resources = []
        for f in sorted(self.settings.memory_dir.glob("*.memory.json")):
            resources.append({
                "uri": f"manga://memory/{f.stem.replace('.memory', '')}",
                "name": f"Series Memory: {f.stem}",
                "mimeType": "application/json",
            })
        return resources

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri.startswith("manga://memory/"):
            series = uri.removeprefix("manga://memory/")
            mem = SeriesMemory(self.settings.memory_dir, series)
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": mem.data.model_dump_json(indent=2),
                    }
                ]
            }
        raise FileNotFoundError(f"Resource not found: {uri}")

    def serve_stdio(self) -> None:
        """按行读取 stdin 的 JSON-RPC 请求并向 stdout 写出响应。"""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def _mcp_text_content(obj: Any) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(obj, ensure_ascii=False, indent=2)}],
        "isError": False,
    }


if __name__ == "__main__":
    mock_flag = "--mock" in sys.argv
    MangaMCPServer(mock=mock_flag).serve_stdio()
