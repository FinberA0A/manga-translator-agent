"""
逼真 3 页日漫样张生成器（用于端到端实战演示与自动化验收）。

生成的样张包含真实日本漫画的典型挑战：
- 分镜格线、网点阴影与速度线背景
- 从右到左、从上到下的多行带分镜阅读顺序
- 白底椭圆对话气泡、矩形旁白框、黑底白字呐喊气泡、跨画面拟声词（SFX）
- 跨页术语（星影流）、角色名片假名统一（レン/ミサキ）、关西腔、大小姐敬语、傲娇口语
- 自动使用 Windows 原生日本语字体（YuGothB.ttc / msgothic.ttc）进行竖排渲染！
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def _find_jp_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_fonts = Path("C:/Windows/Fonts")
    for name in ("YuGothB.ttc", "YuGothM.ttc", "msgothic.ttc", "meiryo.ttc", "msyhbd.ttc"):
        p = win_fonts / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_screentone(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], step: int = 8, dot_r: int = 1, color=(205, 205, 210)) -> None:
    x1, y1, x2, y2 = box
    for y in range(y1 + 4, y2 - 4, step):
        offset = (step // 2) if ((y // step) % 2) else 0
        for x in range(x1 + 4 + offset, x2 - 4, step):
            draw.ellipse((x - dot_r, y - dot_r, x + dot_r, y + dot_r), fill=color)


def _draw_speedlines(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], count: int = 28) -> None:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    radius_outer = math.hypot(x2 - x1, y2 - y1) * 0.65
    radius_inner = min(x2 - x1, y2 - y1) * 0.28
    for i in range(count):
        ang = (2 * math.pi * i) / count
        sx = cx + math.cos(ang) * radius_inner
        sy = cy + math.sin(ang) * radius_inner
        ex = cx + math.cos(ang) * radius_outer
        ey = cy + math.sin(ang) * radius_outer
        draw.line((sx, sy, ex, ey), fill=(185, 185, 192), width=2)


def _draw_vertical_jp(
    draw: ImageDraw.ImageDraw,
    text: str,
    bbox: tuple[int, int, int, int],
    font_size: int,
    fill: tuple[int, int, int],
    stroke_fill: tuple[int, int, int] | None = None,
    stroke_width: int = 0,
    orientation: str = "vertical",
) -> None:
    x1, y1, x2, y2 = bbox
    font = _find_jp_font(font_size)
    if orientation == "horizontal":
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        draw.text((cx, cy), text, font=font, fill=fill, anchor="mm", stroke_width=stroke_width, stroke_fill=stroke_fill)
        return

    safe_h = max(20, (y2 - y1) - 34)
    step_y = font_size * 1.12
    step_x = font_size * 1.24
    max_rows = max(1, int(safe_h / step_y))
    cols = [text[i : i + max_rows] for i in range(0, len(text), max_rows)]
    total_w = len(cols) * step_x
    total_h = max(len(c) for c in cols) * step_y

    right = x1 + ((x2 - x1) + total_w) / 2
    top = y1 + ((y2 - y1) - total_h) / 2

    for ci, col in enumerate(cols):
        cx = right - (ci + 0.5) * step_x
        for ri, ch in enumerate(col):
            cy = top + (ri + 0.5) * step_y
            draw.text(
                (cx, cy),
                ch,
                font=font,
                fill=fill,
                anchor="mm",
                stroke_width=stroke_width,
                stroke_fill=stroke_fill,
            )


def _draw_bubble(draw: ImageDraw.ImageDraw, reg: dict[str, Any]) -> None:
    x1, y1, x2, y2 = reg["bbox"]
    kind = reg["kind"]
    is_dark = reg.get("is_dark_bubble", False)

    if kind == "narration":
        draw.rectangle((x1, y1, x2, y2), fill=(252, 252, 248), outline=(20, 20, 20), width=4)
        draw.rectangle((x1 + 5, y1 + 5, x2 - 5, y2 - 5), outline=(90, 90, 90), width=1)
        _draw_vertical_jp(draw, reg["source_text"], (x1, y1, x2, y2), 24, fill=(18, 18, 22), orientation=reg["orientation"])
    elif kind == "sfx":
        _draw_vertical_jp(
            draw,
            reg["source_text"],
            (x1, y1, x2, y2),
            34,
            fill=(25, 25, 30),
            stroke_fill=(255, 255, 255),
            stroke_width=4,
            orientation=reg["orientation"],
        )
    elif is_dark:
        draw.ellipse((x1, y1, x2, y2), fill=(18, 18, 22), outline=(10, 10, 10), width=5)
        _draw_vertical_jp(draw, reg["source_text"], (x1, y1, x2, y2), 25, fill=(255, 255, 255), orientation=reg["orientation"])
    else:
        draw.ellipse((x1, y1, x2, y2), fill=(255, 255, 255), outline=(22, 22, 24), width=4)
        _draw_vertical_jp(draw, reg["source_text"], (x1, y1, x2, y2), 22, fill=(18, 18, 22), orientation=reg["orientation"])


def generate_demo_chapter(output_dir: Path) -> list[Path]:
    """生成 3 页连贯剧情的日本漫画测试章节及对应 `.meta.json` 侧车标注。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    W, H = 900, 1280

    pages_spec: list[dict[str, Any]] = [
        {
            "filename": "page_001.png",
            "panels": [(40, 50, 860, 440), (40, 465, 435, 860), (460, 465, 860, 860), (40, 885, 860, 1230)],
            "speedline_panel": 0,
            "regions": [
                {
                    "id": "r01",
                    "bbox": [610, 75, 825, 355],
                    "kind": "dialogue",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "待ってよ、レン先輩！",
                },
                {
                    "id": "r02",
                    "bbox": [85, 85, 330, 395],
                    "kind": "dialogue",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "こんな夜更けに旧校舎へ行くなんて…",
                },
                {
                    "id": "r03",
                    "bbox": [520, 495, 790, 815],
                    "kind": "dialogue",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "静かにしろ。気配が近い。",
                },
                {
                    "id": "r04",
                    "bbox": [110, 610, 360, 720],
                    "kind": "sfx",
                    "orientation": "horizontal",
                    "is_dark_bubble": False,
                    "source_text": "ドキドキ",
                },
                {
                    "id": "r05",
                    "bbox": [495, 915, 815, 1195],
                    "kind": "dialogue",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "ここは星影流の封印があった場所だ…",
                },
            ],
        },
        {
            "filename": "page_002.png",
            "panels": [(40, 50, 440, 580), (465, 50, 860, 580), (40, 605, 860, 1230)],
            "speedline_panel": 2,
            "regions": [
                {
                    "id": "r01",
                    "bbox": [525, 85, 810, 495],
                    "kind": "dialogue",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "なんでやねん！俺も一緒に行くで！",
                },
                {
                    "id": "r02",
                    "bbox": [85, 95, 385, 485],
                    "kind": "dialogue",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "ふふっ、ようやく見つけましたわ。",
                },
                {
                    "id": "r03",
                    "bbox": [520, 650, 815, 1080],
                    "kind": "shout",
                    "orientation": "vertical",
                    "is_dark_bubble": True,
                    "source_text": "逃がすかァァ！！",
                },
                {
                    "id": "r04",
                    "bbox": [95, 940, 410, 1070],
                    "kind": "sfx",
                    "orientation": "horizontal",
                    "is_dark_bubble": False,
                    "source_text": "ゴゴゴゴ",
                },
            ],
        },
        {
            "filename": "page_003.png",
            "panels": [(40, 50, 860, 360), (40, 385, 860, 860), (40, 885, 860, 1230)],
            "speedline_panel": 1,
            "regions": [
                {
                    "id": "r01",
                    "bbox": [555, 80, 825, 330],
                    "kind": "narration",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "その夜、二人の運命は大きく動き出した——",
                },
                {
                    "id": "r02",
                    "bbox": [495, 420, 810, 815],
                    "kind": "dialogue",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "バカね…一人で行かせるわけないでしょ。",
                },
                {
                    "id": "r03",
                    "bbox": [95, 430, 385, 790],
                    "kind": "dialogue",
                    "orientation": "vertical",
                    "is_dark_bubble": False,
                    "source_text": "ありがとう、ミサキ。行くぞ！",
                },
                {
                    "id": "r04",
                    "bbox": [270, 980, 630, 1130],
                    "kind": "sfx",
                    "orientation": "horizontal",
                    "is_dark_bubble": False,
                    "source_text": "ドン！！",
                },
            ],
        },
    ]

    created_paths: list[Path] = []
    for p_idx, spec in enumerate(pages_spec, start=1):
        img = Image.new("RGB", (W, H), (246, 245, 241))
        draw = ImageDraw.Draw(img)

        # 绘制漫画分镜框、网点与速度线
        for i, pbox in enumerate(spec["panels"]):
            bg = (232, 232, 236) if i % 2 == 1 else (242, 241, 238)
            draw.rectangle(pbox, fill=bg, outline=(18, 18, 22), width=5)
            _draw_screentone(draw, pbox, step=11 if i % 2 == 0 else 9)
            if i == spec["speedline_panel"]:
                _draw_speedlines(draw, pbox)

            # 在分镜底部画极简动漫剪影元素增强画面代入感
            px1, py1, px2, py2 = pbox
            draw.polygon(
                [(px1 + 30, py2 - 4), (px1 + 110, py2 - 90), (px1 + 195, py2 - 4)],
                fill=(210, 210, 216),
            )

        # 页眉与页码（模拟真实单行本扫描页）
        header_font = _find_jp_font(15)
        draw.text((W // 2, 24), f"星影の夜明け  第1話  - {p_idx} -", font=header_font, fill=(120, 120, 125), anchor="mm")

        for reg in spec["regions"]:
            _draw_bubble(draw, reg)

        img_path = output_dir / spec["filename"]
        img.save(img_path)
        meta_path = img_path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps({"page": p_idx, "regions": spec["regions"]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        created_paths.append(img_path)

    return created_paths


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "demo_manga"
    paths = generate_demo_chapter(root)
    print(f"Generated {len(paths)} demo manga pages in {root}")
