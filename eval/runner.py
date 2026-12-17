"""
第 5 章实战：量化 Eval 跑批与 τ-bench `pass^k` 一致性评估系统。

对应 study-plan.md 第 5 章：
- "没有 eval 的 agent 开发就是凭手感，而手感会骗人。"
- 支持对 12+ 固定日本漫画汉化边界 Case 跑批，计算：
  1. 单次通过率（Pass@1）
  2. 护栏零违规率（Guardrail Pass Rate：无假名残留、无元文本泄露、术语 100% 统一）
  3. 气泡空间达标率（不超出字数预算）
  4. **`pass^k` 一致性指标**（每个 Case 重复跑 k 次，全部 k 次都通过才算通过，衡量生产稳定性！）
  5. 平均步数、工具调用数、总 Token、预估成本、平均延迟
- 支持一键对比 `agentic` vs `workflow` 两种模式，用数据说话！
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

from agents.translator_agent import MangaTranslatorAgent
from config.settings import Settings
from core.guardrails import MangaGuardrails
from core.llm_client import ModelClient
from core.tracer import TraceLogger
from manga.memory import SeriesMemory
from manga.models import BBox, Orientation, RegionKind, TextRegion

DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"


def evaluate_single_case(
    case: dict[str, Any],
    *,
    settings: Settings,
    mode: str = "agentic",
    tracer: TraceLogger | None = None,
) -> dict[str, Any]:
    """在隔离临时目录中执行单个 Eval Case，避免跨 Case 记忆污染。"""
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # 生成一张空白画布供 layout/vision 工具读取尺寸
        dummy_img = tmp / "eval_page.png"
        Image.new("RGB", (900, 1280), (255, 255, 255)).save(dummy_img)

        memory = SeriesMemory(tmp / "mem", series_name=f"eval_{case['id']}")
        for jp, zh in (case.get("glossary") or {}).items():
            memory.upsert_glossary(jp, zh, category="term")

        regions: list[TextRegion] = []
        for idx, r in enumerate(case["regions"], start=1):
            b = r["bbox"]
            regions.append(
                TextRegion(
                    id=r["id"],
                    order=idx,
                    bbox=BBox(x1=b[0], y1=b[1], x2=b[2], y2=b[3]),
                    kind=RegionKind(r.get("kind", "dialogue")),
                    orientation=Orientation.VERTICAL,
                    is_dark_bubble=bool(r.get("is_dark_bubble", False)),
                    source_text=r["source_text"],
                )
            )

        llm = ModelClient(settings.text_llm, tracer=tracer)
        try:
            translator = MangaTranslatorAgent(settings=settings, text_llm=llm, tracer=tracer)
            translated_regions, _, stats = translator.translate_page(
                page_image_path=dummy_img,
                page_index=1,
                regions=regions,
                memory=memory,
                mode=mode,
            )
        finally:
            llm.close()

        guardrails = MangaGuardrails(tracer=tracer)
        gr = guardrails.check_translations(
            [r.model_dump() for r in translated_regions],
            glossary=case.get("glossary") or {},
        )

        combined_zh = " ".join(r.translated_text for r in translated_regions)
        checks: dict[str, bool] = {"guardrails_ok": gr.passed}

        # 语义关键词命中校验
        must_any = case.get("must_contain_any") or []
        if must_any:
            checks["keyword_any_ok"] = any(kw in combined_zh for kw in must_any)
        else:
            checks["keyword_any_ok"] = True

        must_all = case.get("must_contain_all") or []
        checks["keyword_all_ok"] = all(kw in combined_zh for kw in must_all)

        must_not = case.get("must_not_contain") or []
        checks["forbidden_absent_ok"] = all(bad not in combined_zh for bad in must_not)

        max_chars = int(case.get("max_chars", 999))
        checks["length_ok"] = all(len(r.translated_text.strip()) <= max_chars for r in translated_regions)

        passed = all(checks.values())
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        return {
            "case_id": case["id"],
            "category": case["category"],
            "passed": passed,
            "checks": checks,
            "guardrail_violations": [v.message for v in gr.violations],
            "translations": {r.id: r.translated_text for r in translated_regions},
            "steps": stats.get("steps", 0),
            "tool_calls": stats.get("tool_calls", 0),
            "total_tokens": stats.get("usage", {}).get("total_tokens", 0),
            "cost_usd": stats.get("usage", {}).get("estimated_cost_usd", 0.0),
            "latency_ms": latency_ms,
        }


def run_eval_suite(
    settings: Settings,
    *,
    mode: str = "agentic",
    k: int = 1,
    limit: int | None = None,
    dataset_path: Path = DATASET_PATH,
) -> dict[str, Any]:
    """运行整套 Eval 基准并计算 `pass^k` 一致性指标与成本报表。"""
    cases: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit is not None:
        cases = cases[:limit]

    k = max(1, k)
    tracer = TraceLogger(settings.traces_dir, task_name=f"eval_{mode}_k{k}")
    case_summaries: list[dict[str, Any]] = []

    all_trial_passes = 0
    total_trials = 0
    pass_pow_k_hits = 0
    total_steps = 0
    total_tool_calls = 0
    total_tokens = 0
    total_cost = 0.0
    total_latency_ms = 0.0

    for case in cases:
        trials: list[dict[str, Any]] = []
        for _ in range(k):
            res = evaluate_single_case(case, settings=settings, mode=mode, tracer=tracer)
            trials.append(res)
            total_trials += 1
            if res["passed"]:
                all_trial_passes += 1
            total_steps += res["steps"]
            total_tool_calls += res["tool_calls"]
            total_tokens += res["total_tokens"]
            total_cost += res["cost_usd"]
            total_latency_ms += res["latency_ms"]

        case_all_passed = all(t["passed"] for t in trials)
        if case_all_passed:
            pass_pow_k_hits += 1

        case_summaries.append({
            "case_id": case["id"],
            "category": case["category"],
            "description": case["description"],
            "pass_rate": round(sum(1 for t in trials if t["passed"]) / k, 3),
            "pass_pow_k": case_all_passed,
            "sample_translations": trials[0]["translations"],
            "sample_checks": trials[0]["checks"],
            "sample_violations": trials[0]["guardrail_violations"],
            "avg_steps": round(sum(t["steps"] for t in trials) / k, 2),
            "avg_tokens": round(sum(t["total_tokens"] for t in trials) / k, 1),
        })

    n_cases = max(1, len(cases))
    report = {
        "mode": mode,
        "model": settings.text_llm.model,
        "provider": settings.text_llm.provider,
        "k": k,
        "num_cases": len(cases),
        "single_trial_pass_rate": round(all_trial_passes / max(1, total_trials), 4),
        f"pass^{k}": round(pass_pow_k_hits / n_cases, 4),
        "avg_steps": round(total_steps / max(1, total_trials), 2),
        "avg_tool_calls": round(total_tool_calls / max(1, total_trials), 2),
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(total_cost, 6),
        "avg_latency_ms": round(total_latency_ms / max(1, total_trials), 1),
        "trace_file": str(tracer.trace_path),
        "cases": case_summaries,
    }

    report_path = settings.workspace_dir / f"eval_report_{mode}_k{k}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tracer.log("run_end", {"report_summary": {k_: v_ for k_, v_ in report.items() if k_ != "cases"}})
    return report
