"""
漫画汉化领域强类型数据模型。

每一页漫画在全链路中以 `PageProject` 流转，支持随时序列化为 JSON：
- 便于人工在 Web Studio 里微调某个气泡的译文/字号/方向并 0.2s 重嵌字；
- 便于 Checkpoint 断点续跑；
- 便于 Eval 评测脚本精准断言每个气泡的翻译与排版指标。
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RegionKind(str, Enum):
    """漫画文字区域类型（不同类型对应不同字体、描边与翻译语气）。"""

    DIALOGUE = "dialogue"      # 普通圆/椭圆对话气泡
    THOUGHT = "thought"        # 内心独白/思考气泡
    NARRATION = "narration"    # 矩形旁白框（通常书面叙事语气 + 宋体）
    SHOUT = "shout"            # 爆发/锯齿/黑底白字呐喊气泡（加粗 + 强描边）
    WHISPER = "whisper"        # 小声嘀咕/气泡外吐槽
    SFX = "sfx"                # 拟声词/拟态词（手写/特效字）
    SIGN = "sign"              # 招牌/路标/手机屏幕文字


class Orientation(str, Enum):
    VERTICAL = "vertical"      # 日漫传统竖排（从上到下，从右到左换列）
    HORIZONTAL = "horizontal"  # 横排（从左到右，从上到下换行）


class BBox(BaseModel):
    """像素坐标系边界框 [x1, y1, x2, y2]。"""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def clamped(self, img_w: int, img_h: int) -> "BBox":
        x1 = max(0, min(self.x1, img_w - 1))
        y1 = max(0, min(self.y1, img_h - 1))
        x2 = max(x1 + 1, min(self.x2, img_w))
        y2 = max(y1 + 1, min(self.y2, img_h))
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def expanded(self, pad_x: int, pad_y: int, img_w: int, img_h: int) -> "BBox":
        return BBox(
            x1=self.x1 - pad_x,
            y1=self.y1 - pad_y,
            x2=self.x2 + pad_x,
            y2=self.y2 + pad_y,
        ).clamped(img_w, img_h)

    def iou(self, other: "BBox") -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


class LayoutMetric(BaseModel):
    """嵌字引擎回传给 Agent 的几何排版反馈（实现「气泡溢出 -> 自动精简重译」闭环）。"""

    region_id: str
    orientation: Orientation
    font_size: int
    char_count: int
    line_count: int
    overflow: bool = False
    utilization_ratio: float = 0.0
    recommended_max_chars: int = 20


class TextRegion(BaseModel):
    """单个气泡/文字区域的完整状态。"""

    id: str
    order: int = 0  # 按日漫右到左、上到下排好的阅读顺序
    bbox: BBox
    kind: RegionKind = RegionKind.DIALOGUE
    orientation: Orientation = Orientation.VERTICAL
    is_dark_bubble: bool = False  # 黑底白字反转气泡（常见于呐喊、黑化、回忆）
    # OCR 阶段产物
    source_text: str = ""
    raw_ocr_text: str = ""
    ocr_confidence: float = 1.0
    # Agent 翻译阶段产物
    translated_text: str = ""
    speaker: str = ""
    emotion: str = ""
    translator_notes: str = ""
    # 排版参数（支持人工在 Web Studio 覆盖）
    font_size_override: int | None = None
    orientation_override: Orientation | None = None
    enabled: bool = True
    layout_metric: LayoutMetric | None = None


class GlossaryEntry(BaseModel):
    """连载术语表词条（人名、地名、招式名、组织名）。"""

    source_jp: str
    target_zh: str
    category: str = "term"  # character | technique | location | org | term
    notes: str = ""


class CharacterProfile(BaseModel):
    """角色人设与口癖档案（保证多话翻译人物性格不崩坏）。"""

    name_jp: str
    name_zh: str
    gender: str = "unknown"
    first_person_jp: str = ""   # 如 俺 / 僕 / 私 / わたくし / わし
    speech_style: str = ""      # 如 "热血豪爽，常用感叹号与口语" / "优雅大小姐敬语"
    relationships: dict[str, str] = Field(default_factory=dict)  # 对其他角色的称呼


class QAIssue(BaseModel):
    region_id: str
    severity: str = "medium"  # high | medium | low
    category: str = "style"
    feedback: str
    suggested_fix: str = ""


class QAFeedback(BaseModel):
    """校对 Evaluator 输出的结构化审校报告。"""

    round_index: int = 1
    overall_score: float = 0.0
    passed: bool = False
    summary: str = ""
    issues: list[QAIssue] = Field(default_factory=list)


class PageProject(BaseModel):
    """单页漫画汉化完整项目状态。"""

    page_index: int
    page_name: str
    source_image_path: str
    width: int = 0
    height: int = 0
    cleaned_image_path: str = ""
    translated_image_path: str = ""
    regions: list[TextRegion] = Field(default_factory=list)
    page_summary: str = ""
    qa_history: list[QAFeedback] = Field(default_factory=list)
    guardrail_reports: list[dict[str, Any]] = Field(default_factory=list)
    agent_stats: dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"  # pending | translated | needs_review | failed


class ChapterProject(BaseModel):
    """整话漫画汉化项目状态。"""

    job_id: str
    series_name: str
    chapter_name: str
    output_dir: str
    trace_file: str = ""
    pages: list[PageProject] = Field(default_factory=list)
    total_usage: dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"
