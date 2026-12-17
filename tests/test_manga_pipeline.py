"""日本漫画专业领域引擎单元测试（阅读顺序、检测、涂白、竖排嵌字、SFX词典）。"""

from __future__ import annotations

from pathlib import Path

from config.settings import build_settings
from manga.detector import MangaBubbleDetector, sort_manga_reading_order
from manga.inpainter import MangaInpainter
from manga.models import BBox, Orientation, RegionKind, TextRegion
from manga.sfx_dict import lookup_sfx
from manga.typesetter import MangaTypesetter, tokenize_vertical_units
from scripts.generate_demo_manga import generate_demo_chapter


def test_manga_reading_order_rtl_ttb() -> None:
    """日漫阅读顺序必须按分镜行带自上而下，行带内自右向左！"""
    regions = [
        TextRegion(id="top_left", bbox=BBox(x1=80, y1=80, x2=300, y2=340)),
        TextRegion(id="top_right", bbox=BBox(x1=580, y1=90, x2=820, y2=350)),
        TextRegion(id="bot_left", bbox=BBox(x1=100, y1=620, x2=320, y2=900)),
        TextRegion(id="bot_right", bbox=BBox(x1=560, y1=600, x2=810, y2=880)),
    ]
    ordered = sort_manga_reading_order(regions, page_width=900, page_height=1280)
    assert [r.id for r in ordered] == ["top_right", "top_left", "bot_right", "bot_left"]
    assert [r.order for r in ordered] == [1, 2, 3, 4]


def test_sfx_dict_handles_scene_trap_and_hiragana() -> None:
    scene = lookup_sfx("シーン")
    assert scene is not None and "鸦雀无声" in scene["zh"]
    doki = lookup_sfx("どきどき")  # 平假名自动转片假名匹配
    assert doki is not None and "扑通" in doki["zh"]


def test_vertical_punctuation_and_tate_chu_yoko() -> None:
    tokens = tokenize_vertical_units("「真的吗！？」……太好了——")
    assert tokens[0] == "﹁"
    assert "！？" in tokens  # 纵中横合并为单个双字符单元
    assert "︙" in tokens
    assert "︱" in tokens
    assert "﹂" in tokens


def test_opencv_detector_inpaint_and_typeset_on_demo_page(tmp_path: Path) -> None:
    demo_pages = generate_demo_chapter(tmp_path / "demo")
    settings = build_settings(mock=True)
    settings.vision.detector_backend = "opencv"

    # 验证本地 OpenCV 检测器能识别白底气泡与第2页的黑底呐喊气泡
    detector = MangaBubbleDetector(settings)
    regions_p2, w, h = detector.detect(demo_pages[1])
    assert w == 900 and h == 1280
    assert len(regions_p2) >= 2
    assert any(r.is_dark_bubble for r in regions_p2), "应检测到第2页的黑底白字呐喊气泡"

    # 验证涂白与专业竖排嵌字
    for idx, reg in enumerate(regions_p2, start=1):
        reg.translated_text = "休想逃走啊啊！！" if reg.is_dark_bubble else f"这是第{idx}个测试中文漫画气泡……"

    inpainter = MangaInpainter(settings)
    cleaned = inpainter.clean_page(demo_pages[1], regions_p2, tmp_path / "p2_cleaned.png")
    assert cleaned.exists()

    typesetter = MangaTypesetter(settings)
    rendered, metrics = typesetter.render_page(cleaned, regions_p2, tmp_path / "p2_zh.png")
    assert rendered.exists()
    assert len(metrics) == len(regions_p2)
    assert all(m.font_size >= settings.manga.min_font_size for m in metrics)
