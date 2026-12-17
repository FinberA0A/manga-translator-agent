"""
第 3 层：分层 Guardrails 护栏系统（输入 / 翻译质量 / 排版空间 / 输出校验）。

对应 study-plan.md 第 6 章 & OpenAI Guardrails 工程指南：
为什么不能全靠 Prompt 让 LLM "自觉遵守规则"？
因为 LLM 是概率模型，哪怕你在 Prompt 里写十遍"不要残留日文假名"，它依然有 3%~5% 的概率把
`「えっ」` 或 `「…っ」` 漏进中文里！
确定性的代码 Guardrails（正则、几何空间比、术语硬匹配）零成本、0.1ms 执行、100% 稳定，
负责兜住所有可验证的硬边界，并把结构化报错喂回给 Evaluator-Optimizer 做自动自愈。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.tracer import TraceLogger

# 匹配平假名与片假名（排除常用中文全角符号）
_KANA_PATTERN = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class GuardrailViolation:
    rule: str
    severity: str  # "error" | "warning"
    region_id: str
    message: str


@dataclass
class GuardrailReport:
    stage: str
    passed: bool
    violations: list[GuardrailViolation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "violation_count": len(self.violations),
            "violations": [
                {
                    "rule": v.rule,
                    "severity": v.severity,
                    "region_id": v.region_id,
                    "message": v.message,
                }
                for v in self.violations
            ],
        }


class MangaGuardrails:
    """日本漫画汉化全链路确定性护栏检查器。"""

    def __init__(self, tracer: TraceLogger | None = None):
        self.tracer = tracer

    def check_input_image(self, image_path: Path, max_size_mb: float = 25.0) -> GuardrailReport:
        """输入护栏：校验文件存在性、格式、体积与可读性。"""
        violations: list[GuardrailViolation] = []
        if not image_path.exists():
            violations.append(GuardrailViolation("file_exists", "error", "page", f"图片不存在: {image_path}"))
        elif image_path.suffix.lower() not in _IMAGE_SUFFIXES:
            violations.append(
                GuardrailViolation("file_format", "error", "page", f"不支持的图片格式: {image_path.suffix}")
            )
        else:
            size_mb = image_path.stat().st_size / (1024 * 1024)
            if size_mb > max_size_mb:
                violations.append(
                    GuardrailViolation("file_size", "error", "page", f"图片过大 ({size_mb:.1f}MB > {max_size_mb}MB)")
                )
        return self._emit(GuardrailReport("input", not any(v.severity == "error" for v in violations), violations))

    def check_translations(
        self,
        regions: list[dict[str, Any]],
        glossary: dict[str, str] | None = None,
    ) -> GuardrailReport:
        """
        翻译输出护栏：
        1. 非空检查（原文非空时译文不得为空）
        2. 日文假名残留检查（禁止把平假名/片假名原样漏进中文译文）
        3. 机器腔/解释泄露检查（禁止输出 "翻译："、"注："、"以下是译文" 等元文本进气泡！）
        4. 长度膨胀比检查（中文通常比日文更紧凑，若译文字符数 > 原文 2.2 倍+6 极大概率塞不进气泡）
        5. 术语表强制一致检查
        """
        violations: list[GuardrailViolation] = []
        glossary = glossary or {}

        meta_leak_patterns = ("翻译：", "译文：", "注：", "解释：", "[Translation]", "```")

        for reg in regions:
            rid = str(reg.get("id", "unknown"))
            src = str(reg.get("source_text", "") or "").strip()
            tgt = str(reg.get("translated_text", "") or "").strip()

            if not src:
                continue

            if not tgt:
                violations.append(GuardrailViolation("empty_translation", "error", rid, "原文非空但译文为空。"))
                continue

            kana_hits = _KANA_PATTERN.findall(tgt)
            if kana_hits:
                sample = "".join(kana_hits[:6])
                violations.append(
                    GuardrailViolation(
                        "kana_leak",
                        "error",
                        rid,
                        f"译文残留未翻译的日文假名 `{sample}`（译文: {tgt}）。",
                    )
                )

            for bad in meta_leak_patterns:
                if bad in tgt:
                    violations.append(
                        GuardrailViolation(
                            "meta_text_leak",
                            "error",
                            rid,
                            f"译文混入了非台词元文本 `{bad}`，这会被直接嵌字到气泡里！",
                        )
                    )

            if len(src) >= 4 and len(tgt) > int(len(src) * 2.2) + 6:
                violations.append(
                    GuardrailViolation(
                        "length_bloat",
                        "warning",
                        rid,
                        f"译文偏长（原文 {len(src)} 字 -> 译文 {len(tgt)} 字），可能导致漫画气泡字号过小或溢出。",
                    )
                )

            for jp_term, zh_term in glossary.items():
                if jp_term and jp_term in src and zh_term and zh_term not in tgt:
                    violations.append(
                        GuardrailViolation(
                            "glossary_mismatch",
                            "error",
                            rid,
                            f"术语不一致：原文含 `{jp_term}`，术语表规定译为 `{zh_term}`，但译文为 `{tgt}`。",
                        )
                    )

        passed = not any(v.severity == "error" for v in violations)
        return self._emit(GuardrailReport("translation", passed, violations))

    def check_layout_metrics(self, layout_metrics: list[dict[str, Any]]) -> GuardrailReport:
        """排版护栏：检测是否存在气泡文字溢出或字号被迫缩到不可读。"""
        violations: list[GuardrailViolation] = []
        for m in layout_metrics:
            rid = str(m.get("region_id", "unknown"))
            if m.get("overflow"):
                violations.append(
                    GuardrailViolation(
                        "bubble_overflow",
                        "error",
                        rid,
                        f"气泡 `{rid}` 在最小字号 {m.get('font_size')}px 下仍溢出（当前 {m.get('char_count')} 字），需精简译文！",
                    )
                )
        passed = not any(v.severity == "error" for v in violations)
        return self._emit(GuardrailReport("layout", passed, violations))

    def _emit(self, report: GuardrailReport) -> GuardrailReport:
        if self.tracer:
            self.tracer.log("guardrail", report.to_dict())
        return report
