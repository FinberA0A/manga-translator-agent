"""
日文漫画竖排 OCR 引擎（支持 VLM 精准读图 + 可选本地 GPU manga-ocr + 振假名清洗）。

设计要点：
- 如果检测阶段（VLM / Sidecar）已经返回了高质量 `source_text`，默认跳过重复 OCR，省去二次调用成本；
- 如果是由本地 OpenCV 仅检测出几何边界框（`source_text` 为空），则按后端优先级执行逐气泡裁剪 OCR：
  1. `manga_ocr`（如用户在本机 RTX 5060 安装了 `manga-ocr`，免费、极速、专为日漫竖排+振假名优化！）
  2. `vlm`（裁剪气泡+适当边距发送给多模态模型，要求自动去除振假名注音）
  3. `rapidocr`（可选轻量 ONNX OCR）
  4. `mock`（测试/降级兜底）
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image

from config.settings import Settings
from core.llm_client import ModelClient
from core.types import ContentBlock, Message
from manga.models import TextRegion


def clean_japanese_ocr(text: str) -> str:
    """规范化日漫 OCR 输出：去除振假名括号注音、多余换行与异常空白。"""
    if not text:
        return ""
    # 去除常见振假名标注形式，如 漢字《ふりがな》 或 漢字(ふりがな)
    cleaned = re.sub(r"《[^》]{1,12}》", "", text)
    cleaned = re.sub(r"（[ぁ-んァ-ヶー]{1,10}）", "", cleaned)
    # 统一省略号与波浪号
    cleaned = cleaned.replace("...", "…").replace("・・・", "…")
    cleaned = re.sub(r"[ \t\r\n]+", "", cleaned)
    return cleaned.strip()


class MangaOCR:
    """多后端日文漫画 OCR。"""

    def __init__(self, settings: Settings, vision_llm: ModelClient | None = None):
        self.settings = settings
        self.vision_llm = vision_llm
        self._manga_ocr_model = None

    def recognize_regions(
        self,
        image_path: Path,
        regions: list[TextRegion],
        *,
        force_reocr: bool = False,
    ) -> list[TextRegion]:
        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        backend = self._resolve_backend()

        for reg in regions:
            if reg.source_text and not force_reocr:
                reg.source_text = clean_japanese_ocr(reg.source_text)
                continue

            padded = reg.bbox.expanded(8, 8, w, h)
            crop = img.crop((padded.x1, padded.y1, padded.x2, padded.y2))

            if backend == "manga_ocr":
                raw = self._ocr_with_manga_ocr(crop)
            elif backend == "vlm":
                raw = self._ocr_with_vlm(crop, reg.id)
            elif backend == "rapidocr":
                raw = self._ocr_with_rapidocr(crop)
            else:
                raw = reg.raw_ocr_text or ""

            reg.raw_ocr_text = raw
            reg.source_text = clean_japanese_ocr(raw)

        return regions

    def _resolve_backend(self) -> str:
        pref = self.settings.vision.ocr_backend
        if pref != "auto":
            return pref
        if self._is_manga_ocr_available():
            return "manga_ocr"
        if self.vision_llm and self.vision_llm.config.is_configured and self.vision_llm.config.provider != "mock":
            return "vlm"
        if self._is_rapidocr_available():
            return "rapidocr"
        return "mock"

    @staticmethod
    def _is_manga_ocr_available() -> bool:
        try:
            import manga_ocr  # type: ignore[import-not-found]  # noqa: F401
            return True
        except ImportError:
            return False

    @staticmethod
    def _is_rapidocr_available() -> bool:
        try:
            import rapidocr_onnxruntime  # type: ignore[import-not-found]  # noqa: F401
            return True
        except ImportError:
            return False

    def _ocr_with_manga_ocr(self, crop: Image.Image) -> str:
        if self._manga_ocr_model is None:
            from manga_ocr import MangaOcr  # type: ignore[import-not-found]
            self._manga_ocr_model = MangaOcr()
        return str(self._manga_ocr_model(crop))

    def _ocr_with_rapidocr(self, crop: Image.Image) -> str:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        engine = RapidOCR()
        res, _ = engine(np.array(crop))
        if not res:
            return ""
        return "".join(item[1] for item in res)

    def _ocr_with_vlm(self, crop: Image.Image, region_id: str) -> str:
        if not self.vision_llm:
            return ""
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        img_block = ContentBlock.from_image_bytes(buf.getvalue(), media_type="image/png", label=f"crop_{region_id}")
        resp = self.vision_llm.chat(
            [
                Message.user(
                    "请准确抄录这张日漫气泡切片中的日文文字。注意日漫多为从右到左竖排；"
                    "忽略汉字旁极小的振假名（注音），只输出纯日文台词本身，不要任何解释或翻译。",
                    images=[img_block],
                )
            ],
            temperature=0.0,
            max_tokens=256,
            tag=f"vision.ocr.{region_id}",
        )
        return resp.message.text.strip()
