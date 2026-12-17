"""
第 0 章 & 第 6 章实战：Evaluator-Optimizer 漫画审校与质量闭环。

对应 study-plan.md 第 0 章：
> "手写带显式终止条件的 `evaluator-optimizer`"

运行机制：
1. **确定性 Guardrails 先行（0 成本）**：
   先运行 `MangaGuardrails.check_translations` 检查日文假名残留、术语表不一致、元文本泄露、过度膨胀；
2. **LLM 资深校对打分（Evaluator）**：
   从 5 个维度（信/达/人设口癖/术语敬称/气泡空间感）对本页逐气泡评审并输出 0~10 分与具体修改意见；
3. **显式终止条件**：
   - 若 Guardrails 全部通过 AND 审校评分 >= `proofread_pass_score` -> 立即通过退出！
   - 若未通过且 `round_index <= max_proofread_rounds` -> 将确定性报错 + LLM 校对意见合并交给 Optimizer 定向修订，再次复检！
   - 超过 `max_proofread_rounds` -> 强制终止并标记页面为 `needs_review`（绝不无限循环烧 Token！）。
"""

from __future__ import annotations

import json
from typing import Any

from agents.translator_agent import MangaTranslatorAgent, extract_json_dict
from config.settings import Settings
from core.guardrails import MangaGuardrails
from core.llm_client import ModelClient
from core.tracer import TraceLogger
from core.types import Message, Usage
from manga.memory import SeriesMemory
from manga.models import QAFeedback, QAIssue, TextRegion

_PROOFREADER_SYSTEM = (
    "你是资深日本漫画汉化总校对（Proofreader / Evaluator）。\n"
    "你的职责是以最严格的标准审核主笔提交的中文漫画台词，从以下 5 个维度打分（满分 10 分）：\n"
    "1. 信（无漏译、误译、无日文假名残留）\n"
    "2. 达（彻底消灭翻译腔，读起来像原生中文漫画对白）\n"
    "3. 人设口癖（角色语气鲜明统一，关西腔/敬语/热血/旁白风格准确）\n"
    "4. 术语与敬称一致性（严格遵守术语表）\n"
    "5. 气泡空间适配（紧凑凝练，无冗余废话）\n\n"
    "严格只输出如下 JSON：\n"
    "{\n"
    '  "overall_score": 8.8,\n'
    '  "passed": true,\n'
    '  "summary": "一句总评",\n'
    '  "issues": [\n'
    "    {\n"
    '      "region_id": "r01",\n'
    '      "severity": "high|medium|low",\n'
    '      "category": "faithfulness|translationese|persona|glossary|space|kana_leak",\n'
    '      "feedback": "具体问题与改进方向",\n'
    '      "suggested_fix": "建议修改后的简短中文台词"\n'
    "    }\n"
    "  ]\n"
    "}"
)


class ProofreaderEvaluatorOptimizer:
    """带显式终止条件与护栏联动的审校优化闭环。"""

    def __init__(
        self,
        settings: Settings,
        text_llm: ModelClient,
        translator: MangaTranslatorAgent,
        guardrails: MangaGuardrails,
        tracer: TraceLogger | None = None,
    ):
        self.settings = settings
        self.text_llm = text_llm
        self.translator = translator
        self.guardrails = guardrails
        self.tracer = tracer

    def evaluate_and_optimize(
        self,
        *,
        regions: list[TextRegion],
        memory: SeriesMemory,
        page_index: int,
    ) -> tuple[list[TextRegion], list[QAFeedback], list[dict[str, Any]], Usage, bool]:
        """
        执行最多 `max_proofread_rounds` 轮评估与修订。
        返回：(修订后的 regions, 每轮 QAFeedback 列表, Guardrail 报告列表, 累计 Usage, 是否达标通过)。
        """
        qa_history: list[QAFeedback] = []
        guardrail_reports: list[dict[str, Any]] = []
        total_usage = Usage()
        max_rounds = max(0, self.settings.agent.max_proofread_rounds)
        pass_score = self.settings.agent.proofread_pass_score

        if max_rounds == 0:
            gr = self.guardrails.check_translations(
                [r.model_dump() for r in regions],
                glossary=memory.glossary_map(),
            )
            guardrail_reports.append(gr.to_dict())
            return regions, qa_history, guardrail_reports, total_usage, gr.passed

        for round_idx in range(1, max_rounds + 1):
            # Step A: 确定性护栏检查（0 Token 成本）
            gr = self.guardrails.check_translations(
                [r.model_dump() for r in regions],
                glossary=memory.glossary_map(),
            )
            guardrail_reports.append(gr.to_dict())

            # Step B: LLM 资深校对评审
            qa, eval_usage = self._evaluate_once(regions, memory, round_idx, page_index, gr.to_dict())
            total_usage.add(eval_usage)

            # 将确定性护栏 error 强制并入 QA 问题清单，确保护栏红线拥有一票否决权！
            for viol in gr.violations:
                if viol.severity == "error":
                    qa.passed = False
                    qa.overall_score = min(qa.overall_score, 6.5)
                    qa.issues.append(
                        QAIssue(
                            region_id=viol.region_id,
                            severity="high",
                            category=viol.rule,
                            feedback=f"[确定性护栏拦截] {viol.message}",
                        )
                    )

            passed = gr.passed and qa.passed and qa.overall_score >= pass_score
            qa.passed = passed
            qa_history.append(qa)

            if self.tracer:
                self.tracer.log(
                    "proofread_round",
                    {
                        "page_index": page_index,
                        "round": round_idx,
                        "score": qa.overall_score,
                        "passed": passed,
                        "issue_count": len(qa.issues),
                        "guardrail_passed": gr.passed,
                    },
                )

            if passed:
                return regions, qa_history, guardrail_reports, total_usage, True

            # 若尚未达到最大修订轮次，触发 Optimizer 定向修订
            if round_idx < max_rounds and qa.issues:
                feedback_payload = [issue.model_dump() for issue in qa.issues]
                regions, opt_usage = self.translator.revise_regions(
                    regions=regions,
                    feedback_items=feedback_payload,
                    memory=memory,
                    round_index=round_idx,
                )
                total_usage.add(opt_usage)

        # 显式兜底：达到最大轮次后停止循环，返回最终状态
        final_passed = bool(qa_history and qa_history[-1].passed)
        return regions, qa_history, guardrail_reports, total_usage, final_passed

    def _evaluate_once(
        self,
        regions: list[TextRegion],
        memory: SeriesMemory,
        round_idx: int,
        page_index: int,
        guardrail_dict: dict[str, Any],
    ) -> tuple[QAFeedback, Usage]:
        items = [
            {
                "id": r.id,
                "order": r.order,
                "kind": r.kind.value,
                "speaker": r.speaker,
                "source_text": r.source_text,
                "translated_text": r.translated_text,
            }
            for r in sorted(regions, key=lambda x: x.order)
            if r.enabled and r.source_text.strip()
        ]
        prompt = (
            f"请审校连载《{memory.series_name}》第 {page_index} 页（第 {round_idx} 轮审校）：\n\n"
            f"【术语表】\n{json.dumps(memory.glossary_map(), ensure_ascii=False)}\n\n"
            f"【角色档案】\n{json.dumps(memory.get_characters(), ensure_ascii=False)}\n\n"
            f"【确定性护栏初检结果】\n{json.dumps(guardrail_dict, ensure_ascii=False)}\n\n"
            f"【待审校气泡列表】\n{json.dumps(items, ensure_ascii=False, indent=2)}"
        )

        resp = self.text_llm.chat(
            [Message.user(prompt)],
            system=_PROOFREADER_SYSTEM,
            temperature=0.1,
            json_mode=True,
            tag=f"proofread.page_{page_index}.round_{round_idx}",
        )
        parsed = extract_json_dict(resp.message.text)
        raw_issues = parsed.get("issues") or []
        issues: list[QAIssue] = []
        for it in raw_issues:
            if isinstance(it, dict):
                issues.append(
                    QAIssue(
                        region_id=str(it.get("region_id", "unknown")),
                        severity=str(it.get("severity", "medium")),
                        category=str(it.get("category", "style")),
                        feedback=str(it.get("feedback", "")),
                        suggested_fix=str(it.get("suggested_fix", "")),
                    )
                )

        score = float(parsed.get("overall_score", 8.0))
        feedback = QAFeedback(
            round_index=round_idx,
            overall_score=score,
            passed=bool(parsed.get("passed", score >= self.settings.agent.proofread_pass_score)),
            summary=str(parsed.get("summary", "")),
            issues=issues,
        )
        return feedback, resp.usage
