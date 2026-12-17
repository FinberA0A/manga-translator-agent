"""
漫画文本气泡检测与「日漫右到左阅读顺序排序器」（Detector）。

核心工程亮点：
1. **日漫专业阅读顺序（RTL-TTB 分镜段排序）**：
   普通 OCR 工具常按从左到右、从上到下排序，结果把日漫对话顺序完全颠倒（A 问 B 答变成 B 答 A 问），
   直接导致翻译上下文错乱！
   我们实现了基于垂直重叠聚类的「分镜行带（Panel Strip）聚类 -> 行带内右到左、同列上到下」排序算法。
2. **多后端可插拔架构**：
   - `vlm`: 视觉大模型一次或两步完成气泡坐标定位（0~1000 归一化）+ 类型判断 + 原文读取
   - `opencv`: 本地零模型 OpenCV 气泡分割（识别白底气泡与黑底反色呐喊气泡内部的文字笔画密度）
   - `hybrid`: OpenCV 精确定位 + VLM 精准读图（兼顾几何精度与日文识别率）
   - `mock`: 优先读取测试样张的 `.meta.json` 标注（无标注时自动回退 OpenCV 本地检测）
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config.settings import Settings
from core.llm_client import ModelClient
from core.types import ContentBlock, Message
from manga.models import BBox, Orientation, RegionKind, TextRegion


def sort_manga_reading_order(regions: list[TextRegion], page_width: int, page_height: int) -> list[TextRegion]:
    """
    日本漫画专业阅读顺序排序：
    1. 先将垂直坐标存在明显重叠的气泡聚入同一个「分镜行带（Horizontal Band）」；
    2. 行带之间按自上而下（y_top 递增）排序；
    3. 同一行带内部，按右到左（x_center 递减）排序；若两个气泡水平位置接近（同一列上下排列），则自上而下排序。
    """
    if len(regions) <= 1:
        for idx, r in enumerate(regions, start=1):
            r.order = idx
        return regions

    # 按顶边 y1 从上到下初步扫描，聚类为行带
    by_top = sorted(regions, key=lambda r: (r.bbox.y1, -r.bbox.x2))
    bands: list[list[TextRegion]] = []
    band_bounds: list[tuple[int, int]] = []

    for reg in by_top:
        placed = False
        for i, (by1, by2) in enumerate(band_bounds):
            overlap = min(reg.bbox.y2, by2) - max(reg.bbox.y1, by1)
            min_h = max(1, min(reg.bbox.height, by2 - by1))
            # 若垂直重叠超过较小高度的 28%，归为同一分镜行带
            if overlap / min_h >= 0.28:
                bands[i].append(reg)
                band_bounds[i] = (min(by1, reg.bbox.y1), max(by2, reg.bbox.y2))
                placed = True
                break
        if not placed:
            bands.append([reg])
            band_bounds.append((reg.bbox.y1, reg.bbox.y2))

    # 行带内按右到左、同列上到下排序
    col_threshold = max(35, int(page_width * 0.08))
    ordered: list[TextRegion] = []
    for band in bands:
        # 将同一行带内 x 中心接近的聚成垂直列，列与列之间按右到左
        band_sorted_x = sorted(band, key=lambda r: -r.bbox.center[0])
        columns: list[list[TextRegion]] = []
        for reg in band_sorted_x:
            cx = reg.bbox.center[0]
            if columns and abs(columns[-1][0].bbox.center[0] - cx) < col_threshold:
                columns[-1].append(reg)
            else:
                columns.append([reg])
        for col in columns:
            col.sort(key=lambda r: r.bbox.y1)
            ordered.extend(col)

    for idx, r in enumerate(ordered, start=1):
        r.order = idx
    return ordered


class MangaBubbleDetector:
    """支持 VLM / OpenCV / Hybrid / Mock 的漫画气泡检测器。"""

    def __init__(self, settings: Settings, vision_llm: ModelClient | None = None):
        self.settings = settings
        self.vision_llm = vision_llm

    def detect(self, image_path: Path) -> tuple[list[TextRegion], int, int]:
        img = Image.open(image_path).convert("RGB")
        width, height = img.size

        # 检查是否带有演示/基准测试侧车标注文件（<stem>.meta.json）
        sidecar = image_path.with_suffix(".meta.json")
        backend = self.settings.vision.detector_backend

        if backend == "mock":
            if sidecar.exists():
                regions = self._load_sidecar_regions(sidecar, width, height)
            else:
                regions = self._detect_opencv(img)
            return sort_manga_reading_order(regions, width, height), width, height

        if backend == "auto":
            if sidecar.exists() and not (self.vision_llm and self.vision_llm.config.is_configured):
                regions = self._load_sidecar_regions(sidecar, width, height)
            elif self.vision_llm and self.vision_llm.config.is_configured and self.vision_llm.config.provider != "mock":
                regions = self._detect_vlm(img, image_path.name)
            else:
                regions = self._detect_opencv(img)
            return sort_manga_reading_order(regions, width, height), width, height

        if backend == "vlm":
            regions = self._detect_vlm(img, image_path.name)
            return sort_manga_reading_order(regions, width, height), width, height

        if backend == "hybrid":
            cv_regions = self._detect_opencv(img)
            if self.vision_llm and self.vision_llm.config.is_configured and self.vision_llm.config.provider != "mock":
                vlm_regions = self._detect_vlm(img, image_path.name)
                regions = self._merge_regions(cv_regions, vlm_regions)
            else:
                regions = cv_regions
            return sort_manga_reading_order(regions, width, height), width, height

        # backend == "opencv"
        regions = self._detect_opencv(img)
        return sort_manga_reading_order(regions, width, height), width, height

    # ------------------------------------------------------------------
    # 后端 A：Vision LLM 端到端检测 + 初步识别
    # ------------------------------------------------------------------
    def _detect_vlm(self, img: Image.Image, label: str) -> list[TextRegion]:
        if not self.vision_llm:
            raise RuntimeError("VLM 检测后端未初始化 vision_llm 客户端。")

        w, h = img.size
        resized = _resize_for_vlm(img, self.settings.vision.vlm_max_image_dim)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=90)
        image_block = ContentBlock.from_image_bytes(buf.getvalue(), media_type="image/jpeg", label=label)

        system = (
            "你是日本漫画文字检测与 OCR 专家。请精准定位页面中所有包含日文文字的气泡、旁白框、拟声词和招牌。"
            "严格只输出 JSON，不要输出 Markdown 代码块以外的解释。"
        )
        prompt = (
            "请检测这张日漫页面中所有文字区域，返回 JSON 格式：\n"
            "{\n"
            '  "regions": [\n'
            "    {\n"
            '      "box_2d": [ymin, xmin, ymax, xmax],\n'
            '      "kind": "dialogue|thought|narration|shout|whisper|sfx|sign",\n'
            '      "orientation": "vertical|horizontal",\n'
            '      "is_dark_bubble": false,\n'
            '      "source_text": "该区域内的完整日文原文（去掉振假名注音，保留标点）"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "要求：\n"
            "1. box_2d 使用 0~1000 的归一化整数坐标（[ymin, xmin, ymax, xmax]），精准框住气泡内部可嵌字区域。\n"
            "2. 严格区分黑底白字气泡（is_dark_bubble=true）与白底黑字气泡（false）。\n"
            "3. 不要漏掉小气泡和明显拟声词，也不要把人物头发或网点误判为文字。"
        )

        resp = self.vision_llm.chat(
            [Message.user(prompt, images=[image_block])],
            system=system,
            temperature=0.1,
            tag="vision.detect",
        )
        parsed = _extract_json_object(resp.message.text)
        raw_regions = parsed.get("regions") or []
        results: list[TextRegion] = []

        for idx, item in enumerate(raw_regions, start=1):
            box = item.get("box_2d")
            if not isinstance(box, list) or len(box) != 4:
                continue
            ymin, xmin, ymax, xmax = [int(float(v)) for v in box]
            bbox = BBox(
                x1=int(xmin / 1000 * w),
                y1=int(ymin / 1000 * h),
                x2=int(xmax / 1000 * w),
                y2=int(ymax / 1000 * h),
            ).clamped(w, h)
            if bbox.width < 16 or bbox.height < 16:
                continue

            kind_str = str(item.get("kind", "dialogue")).lower()
            kind = _safe_region_kind(kind_str)
            orient_str = str(item.get("orientation", "vertical")).lower()
            orientation = Orientation.HORIZONTAL if orient_str == "horizontal" else Orientation.VERTICAL
            src_text = str(item.get("source_text", "") or "").strip()

            results.append(
                TextRegion(
                    id=f"r{idx:02d}",
                    bbox=bbox,
                    kind=kind,
                    orientation=orientation,
                    is_dark_bubble=bool(item.get("is_dark_bubble", False)),
                    source_text=src_text,
                    raw_ocr_text=src_text,
                )
            )
        return results

    # ------------------------------------------------------------------
    # 后端 B：本地 OpenCV 气泡几何与文字笔画检测（零模型、离线秒级）
    # ------------------------------------------------------------------
    def _detect_opencv(self, img: Image.Image) -> list[TextRegion]:
        rgb = np.array(img)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        page_area = w * h

        candidates: list[TextRegion] = []
        candidates.extend(self._find_bright_bubbles(gray, w, h, page_area))
        candidates.extend(self._find_dark_bubbles(gray, w, h, page_area))

        # 非极大值抑制（NMS）：去除高度重叠的重复候选框
        deduped = _nms_regions(candidates, iou_threshold=0.45)
        for idx, reg in enumerate(deduped, start=1):
            reg.id = f"r{idx:02d}"
        return deduped

    def _find_bright_bubbles(self, gray: np.ndarray, w: int, h: int, page_area: int) -> list[TextRegion]:
        """
        检测标准白底黑字对话气泡与矩形旁白框。
        关键技巧：使用 `cv2.RETR_CCOMP` 双层轮廓拓扑结构（外轮廓=高亮度气泡内部，子孔洞=黑色文字笔画），
        绝不做会抹平 3~5px 气泡黑线的粗暴闭运算，从而在真实日漫扫描页上也能稳定把气泡与网点背景分离！
        """
        # 气泡内部通常为纯白/高亮（>= 243），高于多数网点或灰色背景
        bright = (gray >= 243).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(bright, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return []

        results: list[TextRegion] = []
        hier = hierarchy[0]

        for idx, cnt in enumerate(contours):
            # 仅检查外层白色连通域（parent == -1）
            if hier[idx][3] != -1:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 40 or bh < 40:
                continue
            bbox_area = bw * bh
            if bbox_area < page_area * 0.003 or bbox_area > page_area * 0.30:
                continue
            # 排除页面最外圈白边
            if x <= 3 or y <= 3 or (x + bw) >= w - 3 or (y + bh) >= h - 3:
                continue

            aspect = bw / max(1, bh)
            if aspect > 5.5 or aspect < 0.16:
                continue

            contour_area = cv2.contourArea(cnt)
            fill_ratio = contour_area / max(1, bbox_area)
            # 椭圆面积比约为 pi/4 ≈ 0.785，矩形约为 1.0；过滤支离破碎的非气泡白块
            if fill_ratio < 0.48:
                continue

            # 统计该白色区域内部的黑色文字孔洞（子轮廓）与墨水笔画占比
            child_idx = hier[idx][2]
            hole_count = 0
            while child_idx != -1:
                ch_area = cv2.contourArea(contours[child_idx])
                if 6 <= ch_area <= bbox_area * 0.18:
                    hole_count += 1
                child_idx = hier[child_idx][0]

            mask = np.zeros((bh, bw), dtype=np.uint8)
            shifted = cnt - np.array([[[x, y]]])
            cv2.drawContours(mask, [shifted], -1, 255, -1)
            eroded = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1) > 0
            if eroded.sum() < 200:
                continue

            roi = gray[y : y + bh, x : x + bw]
            ink_ratio = float((roi[eroded] < 135).mean())
            if hole_count < 2 or ink_ratio < 0.012 or ink_ratio > 0.55:
                continue

            kind = RegionKind.NARRATION if fill_ratio > 0.88 else RegionKind.DIALOGUE
            orientation = Orientation.VERTICAL if bh >= bw * 0.95 else Orientation.HORIZONTAL

            results.append(
                TextRegion(
                    id="tmp",
                    bbox=BBox(x1=x, y1=y, x2=x + bw, y2=y + bh),
                    kind=kind,
                    orientation=orientation,
                    is_dark_bubble=False,
                )
            )
        return results

    def _find_dark_bubbles(self, gray: np.ndarray, w: int, h: int, page_area: int) -> list[TextRegion]:
        """检测黑底白字反转呐喊/震惊气泡（同样基于 RETR_CCOMP 拓扑：黑底外轮廓 + 白色文字子孔洞）。"""
        dark = (gray <= 48).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return []

        results: list[TextRegion] = []
        hier = hierarchy[0]

        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 45 or bh < 45:
                continue
            bbox_area = bw * bh
            if bbox_area < page_area * 0.003 or bbox_area > page_area * 0.25:
                continue
            if x <= 3 or y <= 3 or (x + bw) >= w - 3 or (y + bh) >= h - 3:
                continue

            contour_area = cv2.contourArea(cnt)
            if contour_area / max(1, bbox_area) < 0.45:
                continue

            mask = np.zeros((bh, bw), dtype=np.uint8)
            shifted = cnt - np.array([[[x, y]]])
            cv2.drawContours(mask, [shifted], -1, 255, -1)
            eroded = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1) > 0
            if eroded.sum() < 200:
                continue

            roi = gray[y : y + bh, x : x + bw]
            white_text_ratio = float((roi[eroded] > 180).mean())
            if white_text_ratio < 0.005 or white_text_ratio > 0.50:
                continue

            orientation = Orientation.VERTICAL if bh >= bw * 0.95 else Orientation.HORIZONTAL
            results.append(
                TextRegion(
                    id="tmp",
                    bbox=BBox(x1=x, y1=y, x2=x + bw, y2=y + bh),
                    kind=RegionKind.SHOUT,
                    orientation=orientation,
                    is_dark_bubble=True,
                )
            )
        return results

    def _merge_regions(self, cv_regions: list[TextRegion], vlm_regions: list[TextRegion]) -> list[TextRegion]:
        """Hybrid 合并策略：优先采用 VLM 识别出的文字内容与语义类型，若与 OpenCV 框高度重叠则用更紧致的边界框。"""
        merged: list[TextRegion] = []
        for vr in vlm_regions:
            best_cv = None
            best_iou = 0.0
            for cr in cv_regions:
                score = vr.bbox.iou(cr.bbox)
                if score > best_iou:
                    best_iou = score
                    best_cv = cr
            if best_cv and best_iou >= 0.45:
                vr.bbox = best_cv.bbox
                vr.is_dark_bubble = best_cv.is_dark_bubble
            merged.append(vr)
        return merged

    def _load_sidecar_regions(self, sidecar_path: Path, width: int, height: int) -> list[TextRegion]:
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))
        regions: list[TextRegion] = []
        for idx, item in enumerate(data.get("regions", []), start=1):
            b = item["bbox"]
            regions.append(
                TextRegion(
                    id=item.get("id", f"r{idx:02d}"),
                    bbox=BBox(x1=b[0], y1=b[1], x2=b[2], y2=b[3]).clamped(width, height),
                    kind=_safe_region_kind(item.get("kind", "dialogue")),
                    orientation=(
                        Orientation.HORIZONTAL
                        if item.get("orientation") == "horizontal"
                        else Orientation.VERTICAL
                    ),
                    is_dark_bubble=bool(item.get("is_dark_bubble", False)),
                    source_text=str(item.get("source_text", "")),
                    raw_ocr_text=str(item.get("source_text", "")),
                )
            )
        return regions


def _resize_for_vlm(img: Image.Image, max_dim: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)


def _safe_region_kind(raw: str) -> RegionKind:
    try:
        return RegionKind(raw)
    except ValueError:
        return RegionKind.DIALOGUE


def _nms_regions(regions: list[TextRegion], iou_threshold: float = 0.45) -> list[TextRegion]:
    sorted_regs = sorted(regions, key=lambda r: r.bbox.area, reverse=True)
    kept: list[TextRegion] = []
    for reg in sorted_regs:
        if all(reg.bbox.iou(k.bbox) < iou_threshold for k in kept):
            kept.append(reg)
    return kept


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}
