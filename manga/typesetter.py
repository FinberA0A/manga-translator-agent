"""
专业日本漫画中文嵌字引擎（Typesetter）。

为什么普通 Pillow `draw.text` 嵌出来的漫画惨不忍睹？
因为日本漫画有自己的一套排版美学与物理约束：
1. **真·竖排布局（Vertical CJK）**：
   - 列内自上而下排列，列与列之间**自右向左**推进！
   - 竖排专用标点替换（`「」`->`﹁﹂`、`……`->`︙`、`——`->`︱`、`（）`->`︵︶`、`【】`->`︻︼`）
   - **纵中横（Tate-chu-yoko）**：`！？`、`！！`、`？？` 合并为单格横向双标点，极具正版漫画质感！
   - `、` `。` `，` 在竖排格内微调至右上角，避免偏左下像横排硬拆！
2. **椭圆安全区自适应字号（二分搜索）**：
   - 气泡大多是椭圆而非直角矩形，若按矩形四角塞字，文字必然撞破气泡边框！
   - 通过计算安全排版框并二分搜索 `[min_font_size, max_font_size]` 内最大不溢出字号，兼顾清晰度与留白美感。
3. **字体语义路由 + 描边对比度**：
   - 对话 -> 粗黑/雅黑粗体；旁白 -> 宋体/思源宋体；呐喊/拟声词 -> 超粗体+高对比描边；
   - 自动适配白底黑字与黑底白字反转气泡！
4. **几何预算估算 + 溢出闭环反馈**：
   - 提供 `estimate_char_budget(region)` 供翻译 Agent 事前查气泡最多能塞几个字；
   - 嵌字后返回 `LayoutMetric`（含 `overflow`、`font_size`、`recommended_max_chars`），
     若溢出，编排器会把几何反馈发回翻译 Agent 触发自动精简重译！
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from config.settings import Settings
from manga.models import LayoutMetric, Orientation, RegionKind, TextRegion

# 竖排标点映射表（Unicode CJK Presentation Forms for Vertical）
_VERTICAL_PUNCT_MAP: dict[str, str] = {
    "「": "﹁",
    "」": "﹂",
    "『": "﹃",
    "』": "﹄",
    "（": "︵",
    "）": "︶",
    "(": "︵",
    ")": "︶",
    "【": "︻",
    "】": "︼",
    "《": "︽",
    "》": "︾",
    "—": "︱",
    "─": "︱",
    "-": "︱",
    "…": "︙",
    "～": "︴",
    "~": "︴",
    "“": "﹁",
    "”": "﹂",
    "‘": "﹃",
    "’": "﹄",
}

# 竖排中需要向格子右上方微偏的标点
_TOP_RIGHT_PUNCT = {"、", "。", "，", ".", ","}

# 禁止出现在行首/列首的标点（避头规则）
_NO_LINE_START = set("，。、！？!?：；…︙︱」﹂』﹄）︶】︼》︾")


def resolve_font_path(kind: RegionKind, settings: Settings) -> str | None:
    """按气泡语义自动寻找本机最佳中文字体（优先 Windows/Noto 思源系列）。"""
    if kind == RegionKind.NARRATION and settings.manga.narration_font_path:
        if Path(settings.manga.narration_font_path).exists():
            return settings.manga.narration_font_path
    if kind in (RegionKind.SFX, RegionKind.SHOUT) and settings.manga.sfx_font_path:
        if Path(settings.manga.sfx_font_path).exists():
            return settings.manga.sfx_font_path
    if settings.manga.default_font_path and Path(settings.manga.default_font_path).exists():
        return settings.manga.default_font_path

    win_fonts = Path("C:/Windows/Fonts")
    linux_fonts = [Path("/usr/share/fonts"), Path("/System/Library/Fonts")]

    if kind == RegionKind.NARRATION:
        preferred = [
            "NotoSerifSC-VF.ttf",
            "simsun.ttc",
            "simsunb.ttf",
            "msyh.ttc",
            "NotoSansSC-VF.ttf",
        ]
    elif kind in (RegionKind.SHOUT, RegionKind.SFX):
        preferred = [
            "msyhbd.ttc",
            "simhei.ttf",
            "Dengb.ttf",
            "NotoSansSC-VF.ttf",
            "msyh.ttc",
        ]
    elif kind in (RegionKind.THOUGHT, RegionKind.WHISPER):
        preferred = [
            "msyhl.ttc",
            "Dengl.ttf",
            "NotoSansSC-VF.ttf",
            "msyh.ttc",
        ]
    else:
        preferred = [
            "msyhbd.ttc",
            "simhei.ttf",
            "NotoSansSC-VF.ttf",
            "msyh.ttc",
            "Dengb.ttf",
        ]

    for fname in preferred:
        cand = win_fonts / fname
        if cand.exists():
            return str(cand)

    for root in linux_fonts:
        if root.exists():
            for ext in ("*.ttf", "*.ttc", "*.otf"):
                for fp in root.rglob(ext):
                    if any(k in fp.name.lower() for k in ("noto", "cjk", "han", "pingfang", "hei", "song")):
                        return str(fp)
    return None


def compute_safe_box(region: TextRegion, padding_ratio: float = 0.12) -> tuple[int, int, int, int]:
    """根据气泡类型计算文字安全排版矩形（椭圆气泡自动内缩更多以避开弧形拐角）。"""
    b = region.bbox
    if region.kind in (RegionKind.NARRATION, RegionKind.SIGN):
        px = max(6, int(b.width * 0.08))
        py = max(6, int(b.height * 0.08))
    elif region.kind == RegionKind.SFX:
        px = max(2, int(b.width * 0.03))
        py = max(2, int(b.height * 0.03))
    else:
        # 椭圆气泡内接矩形的理论安全系数约为 sqrt(2)/2 ≈ 0.707，即每侧约内缩 14%~15%
        ratio = max(padding_ratio, 0.145)
        px = max(8, int(b.width * ratio))
        py = max(8, int(b.height * ratio))

    x1 = b.x1 + px
    y1 = b.y1 + py
    x2 = max(x1 + 12, b.x2 - px)
    y2 = max(y1 + 12, b.y2 - py)
    return (x1, y1, x2, y2)


def estimate_char_budget(region: TextRegion, settings: Settings) -> dict[str, int | str]:
    """事前估算某气泡在舒适阅读字号（默认 ~20px）下最多能容纳的中文字数（暴露给翻译 Agent 工具）。"""
    x1, y1, x2, y2 = compute_safe_box(region, settings.manga.bubble_padding_ratio)
    sw = max(1, x2 - x1)
    sh = max(1, y2 - y1)
    comfortable_font = max(settings.manga.min_font_size + 4, min(24, int(min(sw, sh) * 0.22)))
    cols = max(1, int(sw / (comfortable_font * 1.18)))
    rows = max(1, int(sh / (comfortable_font * 1.12)))
    comfortable_chars = max(4, cols * rows)

    min_f = settings.manga.min_font_size
    max_cols = max(1, int(sw / (min_f * 1.15)))
    max_rows = max(1, int(sh / (min_f * 1.10)))
    hard_max_chars = max(comfortable_chars, max_cols * max_rows)

    orientation = decide_orientation(region, settings)
    return {
        "region_id": region.id,
        "safe_width_px": sw,
        "safe_height_px": sh,
        "orientation": orientation.value,
        "comfortable_max_chars": comfortable_chars,
        "hard_max_chars": hard_max_chars,
        "advice": (
            f"气泡 `{region.id}` 建议中文译文控制在 {comfortable_chars} 字以内"
            f"（极限不超过 {hard_max_chars} 字），采用{('竖排' if orientation == Orientation.VERTICAL else '横排')}嵌字。"
        ),
    }


def decide_orientation(region: TextRegion, settings: Settings) -> Orientation:
    if region.orientation_override is not None:
        return region.orientation_override
    if settings.manga.orientation_mode == "vertical":
        return Orientation.VERTICAL
    if settings.manga.orientation_mode == "horizontal":
        return Orientation.HORIZONTAL
    # auto 模式：极扁的横长气泡（宽 > 高 * 1.45）自动用横排，其余遵从原日漫竖排美学
    if region.bbox.width > region.bbox.height * 1.45:
        return Orientation.HORIZONTAL
    if region.kind == RegionKind.SFX and region.bbox.width > region.bbox.height * 1.15:
        return Orientation.HORIZONTAL
    return region.orientation


def tokenize_vertical_units(text: str) -> list[str]:
    """
    将中文译文拆分为竖排基本单元：
    - 将 `！？`、`？！`、`！！`、`？？` 合并为「纵中横」双字符单元；
    - 将 `……` 规范为两个 `︙` 或单个 `︙`；
    - 将横排括号与破折号转为竖排形式。
    """
    normalized = text.strip().replace("\r\n", "\n").replace("...", "……").replace("--", "——")
    tokens: list[str] = []
    i = 0
    n = len(normalized)
    while i < n:
        ch = normalized[i]
        if ch == "\n":
            tokens.append("\n")
            i += 1
            continue
        # 纵中横合并：!? / ！？ / ！！ / ？？
        if i + 1 < n:
            pair = normalized[i : i + 2]
            if pair in ("！？", "？！", "！！", "？？", "!?", "?!", "!!", "??"):
                tokens.append(pair.replace("!", "！").replace("?", "？"))
                i += 2
                continue
            if pair == "……":
                tokens.append("︙")
                i += 2
                continue
            if pair == "——":
                tokens.append("︱")
                tokens.append("︱")
                i += 2
                continue
        # 连续 2 位数字做纵中横
        if ch.isdigit() and i + 1 < n and normalized[i + 1].isdigit() and (i + 2 >= n or not normalized[i + 2].isdigit()):
            tokens.append(normalized[i : i + 2])
            i += 2
            continue
        tokens.append(_VERTICAL_PUNCT_MAP.get(ch, ch))
        i += 1
    return tokens


def wrap_vertical_columns(tokens: list[str], max_chars_per_col: int) -> list[list[str]]:
    """竖排分列算法（含显式换行支持 + 避头标点处理）。"""
    max_chars_per_col = max(1, max_chars_per_col)
    columns: list[list[str]] = []
    current: list[str] = []

    for tok in tokens:
        if tok == "\n":
            if current:
                columns.append(current)
                current = []
            continue
        if len(current) >= max_chars_per_col:
            # 避头规则：如果当前字符是禁止行首标点，允许顺延塞入当前列末尾
            if tok in _NO_LINE_START and len(current) == max_chars_per_col:
                current.append(tok)
                columns.append(current)
                current = []
                continue
            columns.append(current)
            current = [tok]
        else:
            current.append(tok)
    if current:
        columns.append(current)
    # 避头规则：如果最后一列只有 1 个标点或孤立双标点，并入前一列，避免丑陋孤标点列
    if len(columns) >= 2 and len(columns[-1]) == 1 and columns[-1][0] in (_NO_LINE_START | {"！？", "？！", "！！", "？？"}):
        columns[-2].append(columns[-1][0])
        columns.pop()
    return columns


def wrap_horizontal_lines(text: str, max_chars_per_line: int) -> list[str]:
    """横排均衡折行（含避头标点处理）。"""
    max_chars_per_line = max(1, max_chars_per_line)
    lines: list[str] = []
    for paragraph in text.strip().replace("\r\n", "\n").split("\n"):
        if not paragraph:
            continue
        cur = ""
        for ch in paragraph:
            if len(cur) >= max_chars_per_line:
                if ch in _NO_LINE_START and len(cur) == max_chars_per_line:
                    cur += ch
                    lines.append(cur)
                    cur = ""
                    continue
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        if cur:
            lines.append(cur)
    return lines


class MangaTypesetter:
    """专业中文漫画自动排版嵌字渲染器。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._font_cache: dict[tuple[str | None, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def _get_font(self, font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        key = (font_path, size)
        if key not in self._font_cache:
            if font_path:
                try:
                    self._font_cache[key] = ImageFont.truetype(font_path, size=size)
                except OSError:
                    self._font_cache[key] = ImageFont.load_default()
            else:
                self._font_cache[key] = ImageFont.load_default()
        return self._font_cache[key]

    def render_page(
        self,
        cleaned_image_path: Path,
        regions: list[TextRegion],
        output_path: Path,
    ) -> tuple[Path, list[LayoutMetric]]:
        img = Image.open(cleaned_image_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        metrics: list[LayoutMetric] = []

        for reg in regions:
            if not reg.enabled or not reg.translated_text.strip():
                continue
            metric = self._render_region(draw, reg)
            reg.layout_metric = metric
            metrics.append(metric)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
        return output_path, metrics

    def _render_region(self, draw: ImageDraw.ImageDraw, reg: TextRegion) -> LayoutMetric:
        text = reg.translated_text.strip()
        orientation = decide_orientation(reg, self.settings)
        font_path = resolve_font_path(reg.kind, self.settings)
        x1, y1, x2, y2 = compute_safe_box(reg, self.settings.manga.bubble_padding_ratio)
        safe_w = max(12, x2 - x1)
        safe_h = max(12, y2 - y1)

        min_fs = self.settings.manga.min_font_size
        max_fs = self.settings.manga.max_font_size
        if reg.kind in (RegionKind.SFX, RegionKind.SHOUT):
            max_fs = int(max_fs * 1.25)

        if reg.font_size_override is not None:
            best_fs = max(min_fs, min(72, reg.font_size_override))
            fits = self._fits(text, orientation, best_fs, safe_w, safe_h)
            overflow = not fits
        else:
            best_fs, overflow = self._search_optimal_font_size(
                text, orientation, min_fs, max_fs, safe_w, safe_h
            )

        # 确定字体颜色与描边（自动适配白底黑字 / 黑底白字 / SFX 强描边）
        if reg.is_dark_bubble:
            fill_color = (255, 255, 255)
            stroke_color = (15, 15, 15)
            stroke_width = max(1, best_fs // 10)
        elif reg.kind == RegionKind.SFX:
            fill_color = (25, 25, 28)
            stroke_color = (255, 255, 255)
            stroke_width = max(2, best_fs // 7)
        elif reg.kind == RegionKind.SHOUT:
            fill_color = (12, 12, 12)
            stroke_color = (255, 255, 255)
            stroke_width = max(2, best_fs // 10)
        elif reg.kind in (RegionKind.THOUGHT, RegionKind.WHISPER):
            fill_color = (55, 55, 62)
            stroke_color = (255, 255, 255)
            stroke_width = 1
        else:
            fill_color = (18, 18, 22)
            stroke_color = (255, 255, 255)
            stroke_width = max(1, best_fs // 16)

        font = self._get_font(font_path, best_fs)

        if orientation == Orientation.VERTICAL:
            line_count, used_area = self._draw_vertical(
                draw, text, font, font_path, best_fs, (x1, y1, x2, y2), fill_color, stroke_color, stroke_width
            )
        else:
            line_count, used_area = self._draw_horizontal(
                draw, text, font, best_fs, (x1, y1, x2, y2), fill_color, stroke_color, stroke_width
            )

        budget = estimate_char_budget(reg, self.settings)
        utilization = round(min(1.5, used_area / max(1.0, float(safe_w * safe_h))), 2)
        return LayoutMetric(
            region_id=reg.id,
            orientation=orientation,
            font_size=best_fs,
            char_count=len(re.sub(r"\s+", "", text)),
            line_count=line_count,
            overflow=overflow,
            utilization_ratio=utilization,
            recommended_max_chars=int(budget["comfortable_max_chars"]),
        )

    def _fits(self, text: str, orientation: Orientation, font_size: int, safe_w: int, safe_h: int) -> bool:
        if orientation == Orientation.VERTICAL:
            tokens = tokenize_vertical_units(text)
            step_y = font_size * 1.08
            step_x = font_size * 1.22
            max_per_col = max(1, int(safe_h / step_y))
            cols = wrap_vertical_columns(tokens, max_per_col)
            total_w = len(cols) * step_x
            max_col_len = max((len(c) for c in cols), default=0)
            total_h = max_col_len * step_y
            return total_w <= safe_w and total_h <= safe_h
        else:
            step_x = font_size * 1.04
            step_y = font_size * 1.24
            max_per_line = max(1, int(safe_w / step_x))
            lines = wrap_horizontal_lines(text, max_per_line)
            total_h = len(lines) * step_y
            max_line_len = max((len(ln) for ln in lines), default=0)
            total_w = max_line_len * step_x
            return total_w <= safe_w and total_h <= safe_h

    def _search_optimal_font_size(
        self,
        text: str,
        orientation: Orientation,
        min_fs: int,
        max_fs: int,
        safe_w: int,
        safe_h: int,
    ) -> tuple[int, bool]:
        if not self._fits(text, orientation, min_fs, safe_w, safe_h):
            return min_fs, True

        lo, hi = min_fs, max_fs
        best = min_fs
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._fits(text, orientation, mid, safe_w, safe_h):
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        # 略微留出 4% 呼吸感（仅当字号较大时），让气泡看起来更像专业漫画排版
        if best >= 24:
            best = max(min_fs, int(best * 0.96))
        return best, False

    def _draw_vertical(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        font_path: str | None,
        font_size: int,
        box: tuple[int, int, int, int],
        fill_color: tuple[int, int, int],
        stroke_color: tuple[int, int, int],
        stroke_width: int,
    ) -> tuple[int, float]:
        x1, y1, x2, y2 = box
        safe_w = x2 - x1
        safe_h = y2 - y1
        tokens = tokenize_vertical_units(text)

        step_y = font_size * 1.08
        step_x = font_size * 1.22
        max_per_col = max(1, int(safe_h / step_y))
        cols = wrap_vertical_columns(tokens, max_per_col)
        if not cols:
            return 0, 0.0

        total_w = len(cols) * step_x
        max_col_len = max(len(c) for c in cols)
        total_h = max_col_len * step_y

        # 整体在安全区内居中；列从右往左推进（第 0 列在最右侧！）
        block_right = x1 + (safe_w + total_w) / 2.0
        block_top = y1 + max(0.0, (safe_h - total_h) / 2.0)

        tcy_font = self._get_font(font_path, max(10, int(font_size * 0.72)))

        for col_idx, col in enumerate(cols):
            col_cx = block_right - (col_idx + 0.5) * step_x
            for row_idx, tok in enumerate(col):
                cell_cy = block_top + (row_idx + 0.5) * step_y

                # 纵中横双字符（如 ！？ / ！！ / 12），双标点收紧间距更接近正版日漫手感
                if len(tok) == 2:
                    tcy_display = tok.replace("！", "!").replace("？", "?")
                    draw.text(
                        (col_cx, cell_cy),
                        tcy_display,
                        font=tcy_font,
                        fill=fill_color,
                        anchor="mm",
                        stroke_width=stroke_width,
                        stroke_fill=stroke_color,
                    )
                elif tok in _TOP_RIGHT_PUNCT:
                    # 顿号、句号、逗号向格子右上方微偏
                    draw.text(
                        (col_cx + font_size * 0.24, cell_cy - font_size * 0.24),
                        tok,
                        font=font,
                        fill=fill_color,
                        anchor="mm",
                        stroke_width=stroke_width,
                        stroke_fill=stroke_color,
                    )
                else:
                    draw.text(
                        (col_cx, cell_cy),
                        tok,
                        font=font,
                        fill=fill_color,
                        anchor="mm",
                        stroke_width=stroke_width,
                        stroke_fill=stroke_color,
                    )
        return len(cols), total_w * total_h

    def _draw_horizontal(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        font_size: int,
        box: tuple[int, int, int, int],
        fill_color: tuple[int, int, int],
        stroke_color: tuple[int, int, int],
        stroke_width: int,
    ) -> tuple[int, float]:
        x1, y1, x2, y2 = box
        safe_w = x2 - x1
        safe_h = y2 - y1
        step_x = font_size * 1.04
        step_y = font_size * 1.24
        max_per_line = max(1, int(safe_w / step_x))
        lines = wrap_horizontal_lines(text, max_per_line)
        if not lines:
            return 0, 0.0

        total_h = len(lines) * step_y
        max_w = max(len(ln) for ln in lines) * step_x
        start_y = y1 + max(0.0, (safe_h - total_h) / 2.0)
        cx = (x1 + x2) / 2.0

        for idx, line in enumerate(lines):
            cy = start_y + (idx + 0.5) * step_y
            draw.text(
                (cx, cy),
                line,
                font=font,
                fill=fill_color,
                anchor="mm",
                stroke_width=stroke_width,
                stroke_fill=stroke_color,
            )
        return len(lines), max_w * total_h
