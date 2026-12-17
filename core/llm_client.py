"""
第 1 层：零框架稳健模型客户端（ModelClient）。

对应 study-plan.md 第 1 章：
- 直接使用 `httpx` 发送原始 HTTP POST 请求，完全暴露 OpenAI Chat Completions 协议与
  Anthropic Messages API 协议的序列化与解析细节，拒绝框架黑盒！
- 特性：
  1. 统一支持文本 + 多模态图片（base64）输入
  2. 统一支持 Tool Calling 定义、解析与多工具并行调用
  3. 指数退避重试（仅对 429 / 5xx / 网络超时重试；对 400 / 401 快速失败）
  4. 自动估算成本并写入脱敏 JSONL Trace
  5. 内置高质量 Mock 引擎（`provider="mock"`），允许在零 API 费用下完整跑通 ReAct 工具调用、
     翻译、审校修订、甚至注入边界故障测试！
"""

from __future__ import annotations

import json
import random
import re
import time
import uuid
from typing import Any, Callable

import httpx

from config.settings import ModelEndpointConfig
from core.tracer import TraceLogger
from core.types import (
    ContentBlock,
    LLMResponse,
    Message,
    StopReason,
    ToolCall,
    Usage,
)


class LLMClientError(RuntimeError):
    """模型调用异常（携带状态码与是否可重试元信息）。"""

    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class ModelClient:
    """供应商无关的统一 LLM 客户端（第 1 层基石）。"""

    def __init__(
        self,
        config: ModelEndpointConfig,
        tracer: TraceLogger | None = None,
        mock_handler: Callable[[list[Message], list[dict[str, Any]] | None, str | None], LLMResponse] | None = None,
    ):
        self.config = config
        self.tracer = tracer
        self.mock_handler = mock_handler
        self._http = httpx.Client(timeout=config.timeout_seconds)

    def close(self) -> None:
        self._http.close()

    def chat(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tag: str = "default",
    ) -> LLMResponse:
        """发送一次对话请求，自动完成协议适配、重试、成本估算与 Trace 记录。"""
        start = time.perf_counter()

        if self.config.provider == "mock":
            response = self._call_mock(messages, tools, system, tag)
        else:
            if not self.config.is_configured:
                raise LLMClientError(
                    f"模型端点未配置有效 API Key（provider={self.config.provider}, model={self.config.model}）。"
                    "请在 .env 中配置 API Key，或使用 --mock 模式离线体验。",
                    retryable=False,
                )
            response = self._call_with_retry(
                messages=messages,
                system=system,
                tools=tools,
                temperature=temperature if temperature is not None else self.config.temperature,
                max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
                json_mode=json_mode,
            )

        response.latency_ms = round((time.perf_counter() - start) * 1000, 1)

        if self.tracer:
            self.tracer.log(
                "llm_call",
                {
                    "tag": tag,
                    "provider": self.config.provider,
                    "model": response.model or self.config.model,
                    "system_preview": (system or "")[:400],
                    "message_count": len(messages),
                    "last_message": messages[-1].to_redacted_dict() if messages else None,
                    "tool_names": [t["name"] for t in (tools or [])],
                    "stop_reason": response.stop_reason.value,
                    "response": response.message.to_redacted_dict(),
                    "usage": response.usage.model_dump(),
                    "latency_ms": response.latency_ms,
                },
            )
        return response

    # ------------------------------------------------------------------
    # 重试调度（指数退避 + 随机抖动）
    # ------------------------------------------------------------------
    def _call_with_retry(
        self,
        *,
        messages: list[Message],
        system: str | None,
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> LLMResponse:
        last_err: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                if self.config.provider == "anthropic":
                    return self._call_anthropic(
                        messages=messages,
                        system=system,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                return self._call_openai_compatible(
                    messages=messages,
                    system=system,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
            except LLMClientError as err:
                last_err = err
                if not err.retryable or attempt >= self.config.max_retries:
                    raise
                delay = min(16.0, (2 ** (attempt - 1)) + random.uniform(0.1, 0.7))
                time.sleep(delay)
            except (httpx.TimeoutException, httpx.TransportError) as err:
                last_err = LLMClientError(f"网络通信异常: {err}", retryable=True)
                if attempt >= self.config.max_retries:
                    raise last_err from err
                delay = min(16.0, (2 ** (attempt - 1)) + random.uniform(0.1, 0.7))
                time.sleep(delay)
        raise last_err or LLMClientError("未知模型调用失败")

    # ------------------------------------------------------------------
    # 协议适配器 A：OpenAI Chat Completions 兼容协议（DeepSeek / GPT-4o / Qwen-VL / Gemini / Ollama）
    # ------------------------------------------------------------------
    def _call_openai_compatible(
        self,
        *,
        messages: list[Message],
        system: str | None,
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> LLMResponse:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload_messages: list[dict[str, Any]] = []

        if system:
            payload_messages.append({"role": "system", "content": system})

        for msg in messages:
            if msg.role == "tool":
                # OpenAI 协议要求每个 tool_result 作为一条独立的 role="tool" 消息
                for tr in msg.tool_result_items:
                    payload_messages.append({
                        "role": "tool",
                        "tool_call_id": tr.tool_call_id,
                        "content": tr.content,
                    })
            elif msg.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.text or None}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                payload_messages.append(entry)
            else:
                # user / system（支持纯文本或图文混合多模态）
                has_image = any(b.type == "image" for b in msg.blocks)
                if not has_image:
                    payload_messages.append({"role": msg.role, "content": msg.text})
                else:
                    parts: list[dict[str, Any]] = []
                    for b in msg.blocks:
                        if b.type == "text" and b.text:
                            parts.append({"type": "text", "text": b.text})
                        elif b.type == "image" and b.image_base64:
                            parts.append({
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{b.media_type};base64,{b.image_base64}",
                                },
                            })
                    payload_messages.append({"role": msg.role, "content": parts})

        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": payload_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
            body["tool_choice"] = "auto"

        if json_mode and not tools:
            body["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }

        resp = self._http.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            retryable = resp.status_code in (408, 409, 429) or resp.status_code >= 500
            raise LLMClientError(
                f"OpenAI 兼容接口返回 HTTP {resp.status_code}: {resp.text[:500]}",
                status_code=resp.status_code,
                retryable=retryable,
            )

        data = resp.json()
        choice = data["choices"][0]
        raw_msg = choice["message"]
        finish_reason = choice.get("finish_reason") or "stop"

        blocks: list[ContentBlock] = []
        if raw_msg.get("content"):
            blocks.append(ContentBlock.from_text(str(raw_msg["content"])))

        parsed_tool_calls: list[ToolCall] = []
        for raw_tc in raw_msg.get("tool_calls") or []:
            fn = raw_tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            args = _safe_parse_json_args(raw_args)
            tc = ToolCall(
                id=raw_tc.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                name=fn.get("name", ""),
                arguments=args,
            )
            parsed_tool_calls.append(tc)
            blocks.append(ContentBlock.from_tool_call(tc))

        if parsed_tool_calls or finish_reason == "tool_calls":
            stop_reason = StopReason.TOOL_USE
        elif finish_reason == "length":
            stop_reason = StopReason.MAX_TOKENS
        else:
            stop_reason = StopReason.END_TURN

        raw_usage = data.get("usage") or {}
        in_tok = int(raw_usage.get("prompt_tokens", 0))
        out_tok = int(raw_usage.get("completion_tokens", 0))
        usage = Usage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=int(raw_usage.get("total_tokens", in_tok + out_tok)),
            estimated_cost_usd=self._estimate_cost(in_tok, out_tok),
        )

        return LLMResponse(
            message=Message(role="assistant", blocks=blocks),
            stop_reason=stop_reason,
            usage=usage,
            model=data.get("model", self.config.model),
            raw_provider="openai_compatible",
        )

    # ------------------------------------------------------------------
    # 协议适配器 B：Anthropic Messages 原生协议（与你 util.py 里的写法一脉相承！）
    # ------------------------------------------------------------------
    def _call_anthropic(
        self,
        *,
        messages: list[Message],
        system: str | None,
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/v1/messages") else f"{base}/v1/messages"

        anth_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                continue
            role = "user" if msg.role == "tool" else msg.role
            content: list[dict[str, Any]] = []
            for b in msg.blocks:
                if b.type == "text" and b.text:
                    content.append({"type": "text", "text": b.text})
                elif b.type == "image" and b.image_base64:
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": b.media_type,
                            "data": b.image_base64,
                        },
                    })
                elif b.type == "tool_use" and b.tool_call:
                    content.append({
                        "type": "tool_use",
                        "id": b.tool_call.id,
                        "name": b.tool_call.name,
                        "input": b.tool_call.arguments,
                    })
                elif b.type == "tool_result" and b.tool_result:
                    content.append({
                        "type": "tool_result",
                        "tool_use_id": b.tool_result.tool_call_id,
                        "content": b.tool_result.content,
                        "is_error": b.tool_result.is_error,
                    })
            if content:
                anth_messages.append({"role": role, "content": content})

        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": anth_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["input_schema"],
                }
                for t in tools
            ]

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
        }
        resp = self._http.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            retryable = resp.status_code in (408, 409, 429, 529) or resp.status_code >= 500
            raise LLMClientError(
                f"Anthropic 接口返回 HTTP {resp.status_code}: {resp.text[:500]}",
                status_code=resp.status_code,
                retryable=retryable,
            )

        data = resp.json()
        blocks: list[ContentBlock] = []
        for item in data.get("content") or []:
            itype = item.get("type")
            if itype == "text":
                blocks.append(ContentBlock.from_text(item.get("text", "")))
            elif itype == "tool_use":
                blocks.append(
                    ContentBlock.from_tool_call(
                        ToolCall(
                            id=item.get("id") or f"toolu_{uuid.uuid4().hex[:10]}",
                            name=item.get("name", ""),
                            arguments=item.get("input") or {},
                        )
                    )
                )

        raw_stop = data.get("stop_reason", "end_turn")
        stop_map = {
            "tool_use": StopReason.TOOL_USE,
            "max_tokens": StopReason.MAX_TOKENS,
            "stop_sequence": StopReason.STOP_SEQUENCE,
            "end_turn": StopReason.END_TURN,
        }
        stop_reason = stop_map.get(raw_stop, StopReason.END_TURN)

        raw_usage = data.get("usage") or {}
        in_tok = int(raw_usage.get("input_tokens", 0))
        out_tok = int(raw_usage.get("output_tokens", 0))
        usage = Usage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            estimated_cost_usd=self._estimate_cost(in_tok, out_tok),
        )

        return LLMResponse(
            message=Message(role="assistant", blocks=blocks),
            stop_reason=stop_reason,
            usage=usage,
            model=data.get("model", self.config.model),
            raw_provider="anthropic",
        )

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens / 1_000_000) * self.config.input_cost_per_million
            + (output_tokens / 1_000_000) * self.config.output_cost_per_million,
            6,
        )

    # ------------------------------------------------------------------
    # 内置离线 Mock 引擎（真实演示 ReAct 多轮工具调用、翻译、审校闭环）
    # ------------------------------------------------------------------
    def _call_mock(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        system: str | None,
        tag: str,
    ) -> LLMResponse:
        if self.mock_handler:
            return self.mock_handler(messages, tools, system)

        from manga.sfx_dict import lookup_sfx

        tool_names = {t["name"] for t in (tools or [])}
        last_msg = messages[-1] if messages else Message.user("")
        full_user_text = "\n".join(m.text for m in messages if m.role == "user")
        called_tools = [
            tc.name for m in messages if m.role == "assistant" for tc in m.tool_calls
        ]

        # 1) 审校 Evaluator 角色模拟
        if tag.startswith("proofread") or "漫画汉化总校对" in (system or ""):
            payload = _mock_proofread_response(full_user_text)
            return _make_mock_response(json.dumps(payload, ensure_ascii=False))

        # 2) 翻译 ReAct Agent：严格演示「先调工具查术语/记忆/拟声词 -> 再输出结构化汉化结果」
        if tools and "glossary_lookup" in tool_names and "glossary_lookup" not in called_tools:
            # 第一步：并行调用多个只读工具（演示一轮多 tool_calls 配对！）
            calls = [
                ToolCall(
                    id=f"mock_call_{uuid.uuid4().hex[:8]}",
                    name="glossary_lookup",
                    arguments={"query": ""},
                )
            ]
            if "memory_get_context" in tool_names:
                calls.append(
                    ToolCall(
                        id=f"mock_call_{uuid.uuid4().hex[:8]}",
                        name="memory_get_context",
                        arguments={},
                    )
                )
            # 检测文本中是否含拟声词
            sfx_hits = re.findall(r"([ァ-ヴー]{2,}[ッ！!]?)", full_user_text)
            if sfx_hits and "sfx_lookup" in tool_names:
                calls.append(
                    ToolCall(
                        id=f"mock_call_{uuid.uuid4().hex[:8]}",
                        name="sfx_lookup",
                        arguments={"kana": sfx_hits[0]},
                    )
                )
            return LLMResponse(
                message=Message.assistant("我将先查阅本话术语表、角色口癖记忆与拟声词词典，再进行精准汉化。", tool_calls=calls),
                stop_reason=StopReason.TOOL_USE,
                usage=Usage(input_tokens=320, output_tokens=95, total_tokens=415),
                model="mock-manga-translator",
                raw_provider="mock",
            )

        # 第二步：如果有气泡预算工具且尚未检查，调用检查气泡空间预算
        if tools and "layout_check_budget" in tool_names and "layout_check_budget" not in called_tools:
            region_ids = re.findall(r'"id"\s*:\s*"([^"]+)"', full_user_text)
            if region_ids:
                return LLMResponse(
                    message=Message.assistant(
                        "已获取术语和人设记忆，接下来检查气泡字数空间预算以防嵌字溢出。",
                        tool_calls=[
                            ToolCall(
                                id=f"mock_call_{uuid.uuid4().hex[:8]}",
                                name="layout_check_budget",
                                arguments={"region_id": region_ids[0]},
                            )
                        ],
                    ),
                    stop_reason=StopReason.TOOL_USE,
                    usage=Usage(input_tokens=450, output_tokens=70, total_tokens=520),
                    model="mock-manga-translator",
                    raw_provider="mock",
                )

        # 第三步：如果发现新术语且还没登记，调用 glossary_upsert 写入记忆（演示有副作用的中风险工具）
        if (
            tools
            and "glossary_upsert" in tool_names
            and "glossary_upsert" not in called_tools
            and "星影流" in full_user_text
        ):
            return LLMResponse(
                message=Message.assistant(
                    "检测到本话出现核心专有名词「星影流」，先写入跨话术语表以保持后续全话统一。",
                    tool_calls=[
                        ToolCall(
                            id=f"mock_call_{uuid.uuid4().hex[:8]}",
                            name="glossary_upsert",
                            arguments={
                                "source_jp": "星影流",
                                "target_zh": "星影流",
                                "category": "technique",
                                "notes": "主角所属剑术流派，保留原汉字名称",
                            },
                        )
                    ],
                ),
                stop_reason=StopReason.TOOL_USE,
                usage=Usage(input_tokens=510, output_tokens=85, total_tokens=595),
                model="mock-manga-translator",
                raw_provider="mock",
            )

        # 最终输出结构化翻译 JSON
        regions_match = re.findall(
            r'"id"\s*:\s*"([^"]+)".*?"source_text"\s*:\s*"([^"]*)"',
            full_user_text,
            re.DOTALL,
        )
        translations = []
        for rid, jp in regions_match:
            zh, speaker, emotion, notes = _mock_translate_line(jp, lookup_sfx)
            translations.append({
                "id": rid,
                "translated_text": zh,
                "speaker": speaker,
                "emotion": emotion,
                "notes": notes,
            })

        result_obj = {
            "page_summary": "本页呈现角色紧张对峙与关键剧情推进，已按人物口癖、敬称策略与气泡字数上限完成本地化汉化。",
            "translations": translations,
        }
        return _make_mock_response(json.dumps(result_obj, ensure_ascii=False, indent=2))


def _safe_parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw_arguments": raw}


def _make_mock_response(text: str) -> LLMResponse:
    out_tok = max(40, len(text) // 2)
    return LLMResponse(
        message=Message.assistant(text),
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=580, output_tokens=out_tok, total_tokens=580 + out_tok),
        model="mock-manga-translator",
        raw_provider="mock",
    )


_MOCK_DEMO_DICT: dict[str, tuple[str, str, str, str]] = {
    "待ってよ、レン先輩！": ("等等我，莲前辈！", "美咲", "焦急", "保留前辈称呼，口语自然"),
    "こんな夜更けに旧校舎へ行くなんて…": ("这么晚了还要去旧校舍……", "美咲", "不安", "省略号转为中文六点省略号"),
    "静かにしろ。気配が近い。": ("小声点。有动静，就在附近。", "莲", "冷静警惕", "男主简短冷峻语气"),
    "ドキドキ": ("扑通扑通", "SFX", "紧张", "心跳拟声词"),
    "ここは星影流の封印があった場所だ…": ("这里曾是星影流设下封印的地方……", "莲", "严肃", "术语星影流保持统一"),
    "なんでやねん！俺も一緒に行くで！": ("搞什么啊！老子也要一起去！", "健太", "热血豪爽", "关西腔转为豪爽口语"),
    "ふふっ、ようやく見つけましたわ。": ("呵呵，总算找到您了呢。", "黑衣大小姐", "优雅挑衅", "大小姐敬语口吻"),
    "逃がすかァァ！！": ("休想逃走啊啊！！", "莲", "怒吼", "黑底呐喊气泡，简短有冲击力"),
    "ゴゴゴゴ": ("轰隆隆隆", "SFX", "压迫感", "经典压迫感拟声词"),
    "その夜、二人の運命は大きく動き出した——": ("那一夜，两人的命运齿轮就此开始转动——", "旁白", "史诗感", "方框旁白采用书面叙事体"),
    "バカね…一人で行かせるわけないでしょ。": ("笨蛋……怎么可能让你一个人去嘛。", "美咲", "傲娇关切", "女性口语，带轻微傲娇"),
    "ありがとう、ミサキ。行くぞ！": ("谢了，美咲。我们上！", "莲", "坚定", "角色名片假名统一译为美咲"),
    "ドン！！": ("咚！！", "SFX", "震撼", "重击/定格拟声词"),
}


def _mock_translate_line(jp: str, lookup_sfx: Callable[[str], dict[str, str] | None]) -> tuple[str, str, str, str]:
    cleaned = jp.strip().replace("\\n", "")
    if cleaned in _MOCK_DEMO_DICT:
        return _MOCK_DEMO_DICT[cleaned]
    for k, v in _MOCK_DEMO_DICT.items():
        if k in cleaned or cleaned in k:
            return v
    sfx = lookup_sfx(cleaned)
    if sfx:
        return sfx["zh"], "SFX", "拟声", f"命中内置拟声词典: {sfx['meaning']}"
    # 通用兜底（用于任意评测单测句子）
    if "先輩" in cleaned:
        return "前辈，交给我吧！", "未知", "认真", "自动处理敬称"
    if "なんで" in cleaned or "やねん" in cleaned:
        return "搞什么鬼啊！", "未知", "吐槽", "关西腔本土化"
    if "わたくし" in cleaned or "ですわ" in cleaned:
        return "这件事就请交由我来处理吧。", "大小姐", "优雅", "大小姐语气"
    if "俺" in cleaned or "てめえ" in cleaned:
        return "别小看老子啊，混蛋！", "热血角色", "强硬", "粗犷男声语气"
    return f"（译）{cleaned[:14]}", "未知", "中性", "离线 mock 兜底翻译"


def _mock_proofread_response(prompt_text: str) -> dict[str, Any]:
    # 如果检测到明显日语假名残留，返回需要修订
    has_kana_leak = bool(re.search(r'"translated_text"\s*:\s*"[^"]*[\u3040-\u309F\u30A0-\u30FF]+', prompt_text))
    if has_kana_leak:
        return {
            "overall_score": 6.2,
            "passed": False,
            "summary": "检测到译文中残留未翻译的日文假名，需要彻底中文化。",
            "issues": [
                {
                    "region_id": "all",
                    "severity": "high",
                    "category": "kana_leak",
                    "feedback": "请移除所有残留的日文平假名/片假名，改用自然中文漫画口语。",
                    "suggested_fix": "",
                }
            ],
        }
    return {
        "overall_score": 9.1,
        "passed": True,
        "summary": "译文流畅自然、无翻译腔，角色人设口癖区分明显，敬称与术语统一，适配气泡空间。",
        "issues": [],
    }
