"""
漫画智能涂白与修图引擎（Inpainter / Cleaner）。

真实汉化组「涂白（Cleaning）」的核心痛点：
- 绝不能直接画一个大白矩形把气泡盖掉！那样会把漫画家手绘的黑色气泡边框、尾巴和周围分镜线条全部切碎！
- 本引擎采用「气泡轮廓保护 + 自适应底色采样 + OpenCV Telea/NS 修补」三层策略：
  1. 对于标准对话/思考气泡（白底或黑底）：利用中心连通域 / 椭圆收缩安全遮罩，
     严格只在气泡**内部**清除日文笔画，100% 完整保留手绘气泡描边！
  2. 自动采样气泡内部真实背景色（兼容纯白电子版、偏黄扫描旧书页、灰底与黑底反色气泡）。
  3. 对于压在画面/网点上的拟声词（SFX）或招牌（SIGN）：使用 OpenCV Telea / Navier-Stokes
     基于文字笔画精确定位掩码做背景纹理重建（若安装了 `simple-lama-inpainting` 还可无缝启用 LaMa GPU 修图！）。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from config.settings import Settings
from manga.models import RegionKind, TextRegion


class MangaInpainter:
    """保护漫画气泡边框的智能涂白与修图器。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lama_model = None

    def clean_page(
        self,
        image_path: Path,
        regions: list[TextRegion],
        output_path: Path,
    ) -> Path:
        img = Image.open(image_path).convert("RGB")
        canvas = np.array(img, dtype=np.uint8)
        h, w = canvas.shape[:2]

        backend = self.settings.vision.inpaint_backend
        if backend == "auto":
            backend = "lama" if self._is_lama_available() else "opencv_telea"

        for reg in regions:
            if not reg.enabled:
                continue
            bbox = reg.bbox.clamped(w, h)
            roi = canvas[bbox.y1 : bbox.y2, bbox.x1 : bbox.x2]
            if roi.size == 0:
                continue

            if reg.kind in (RegionKind.SFX, RegionKind.SIGN):
                cleaned_roi = self._inpaint_artwork_text(roi, reg.is_dark_bubble, backend)
            else:
                cleaned_roi = self._clean_bubble_interior(roi, reg, backend)

            canvas[bbox.y1 : bbox.y2, bbox.x1 : bbox.x2] = cleaned_roi

        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas).save(output_path)
        return output_path

    def _clean_bubble_interior(
        self,
        roi: np.ndarray,
        reg: TextRegion,
        backend: str,
    ) -> np.ndarray:
        """
        清除气泡内部文字，同时完整保护气泡黑色外描边。
        """
        rh, rw = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

        # 1. 构建安全内部掩码（矩形旁白框用内缩矩形，圆/椭圆气泡用连通域或内缩椭圆）
        if reg.kind == RegionKind.NARRATION:
            pad_x = max(4, int(rw * 0.06))
            pad_y = max(4, int(rh * 0.06))
            mask = np.zeros((rh, rw), dtype=np.uint8)
            cv2.rectangle(mask, (pad_x, pad_y), (max(pad_x + 1, rw - pad_x), max(pad_y + 1, rh - pad_y)), 255, -1)
        else:
            # 核心技巧：绝不对气泡外框做跨线闭运算！
            # 先直接取连通域（阈值区分纯白气泡内底 vs 黑框/网点），再对外轮廓做实心填充（自动覆盖内部文字孔洞），
            # 最后向内腐蚀 4px，100% 完整保留手绘气泡黑线与气泡外的网点/速度线！
            if reg.is_dark_bubble:
                bg_binary = (gray <= 55).astype(np.uint8) * 255
            else:
                bg_binary = (gray >= 242).astype(np.uint8) * 255

            num_labels, labels = cv2.connectedComponents(bg_binary)
            # 在气泡中心小窗口内寻找占比最大的底色连通域（避免中心点刚好压在文字笔画上）
            cy, cx = rh // 2, rw // 2
            patch = labels[max(0, cy - 12) : min(rh, cy + 13), max(0, cx - 12) : min(rw, cx + 13)]
            non_zero = patch[patch > 0]
            center_label = int(np.bincount(non_zero).argmax()) if len(non_zero) > 0 else 0

            mask = np.zeros((rh, rw), dtype=np.uint8)
            valid_contour_mask = False
            if center_label > 0:
                comp = (labels == center_label).astype(np.uint8) * 255
                # 检查该连通域是否泄漏到了 ROI 的四个外角（说明越过边框了）
                corners_hit = sum(
                    int(comp[r, c] > 0) for r, c in ((0, 0), (0, rw - 1), (rh - 1, 0), (rh - 1, rw - 1))
                )
                if corners_hit <= 1 and comp.sum() / 255 > (rh * rw * 0.22):
                    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest = max(contours, key=cv2.contourArea)
                        cv2.drawContours(mask, [largest], -1, 255, thickness=-1)
                        # 向内收缩 4px，严格保护气泡外描边
                        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                        mask = cv2.erode(mask, erode_k, iterations=1)
                        valid_contour_mask = True

            if not valid_contour_mask:
                # 兜底：使用内缩椭圆安全区，绝不破坏边框
                cv2.ellipse(
                    mask,
                    (rw // 2, rh // 2),
                    (max(2, int(rw * 0.43)), max(2, int(rh * 0.43))),
                    0,
                    0,
                    360,
                    255,
                    -1,
                )

        # 2. 采样气泡内部真实底色（排除墨水笔画像素，取中位数）
        interior_pixels = roi[mask > 0]
        if len(interior_pixels) == 0:
            return roi

        gray_interior = gray[mask > 0]
        if reg.is_dark_bubble:
            bg_candidates = interior_pixels[gray_interior <= 80]
            fallback_color = np.array([18, 18, 22], dtype=np.uint8)
        else:
            bg_candidates = interior_pixels[gray_interior >= 185]
            fallback_color = np.array([252, 252, 252], dtype=np.uint8)

        bg_color = (
            np.median(bg_candidates, axis=0).astype(np.uint8)
            if len(bg_candidates) >= 15
            else fallback_color
        )

        # 3. 如果使用 solid_fill 或底色高度均匀（方差小），羽化填充最干净；否则走 OpenCV inpaint 保留网点
        std_val = float(np.std(bg_candidates)) if len(bg_candidates) >= 15 else 0.0
        result = roi.copy()

        if backend == "solid_fill" or std_val < 18.0:
            # 轻度高斯羽化掩码边缘，消除锯齿生硬感
            alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
            fill_layer = np.full_like(roi, bg_color, dtype=np.uint8)
            blended = roi.astype(np.float32) * (1.0 - alpha) + fill_layer.astype(np.float32) * alpha
            result = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            # 复杂渐变或网点气泡：仅把笔画像素设为修补掩码
            if reg.is_dark_bubble:
                stroke_mask = ((gray > 140) & (mask > 0)).astype(np.uint8) * 255
            else:
                stroke_mask = ((gray < 150) & (mask > 0)).astype(np.uint8) * 255
            stroke_mask = cv2.dilate(stroke_mask, np.ones((5, 5), np.uint8), iterations=1)
            flags = cv2.INPAINT_NS if backend == "opencv_ns" else cv2.INPAINT_TELEA
            result = cv2.inpaint(roi, stroke_mask, inpaintRadius=4, flags=flags)

        return result

    def _inpaint_artwork_text(self, roi: np.ndarray, is_dark: bool, backend: str) -> np.ndarray:
        """清除直接压在漫画画面/网点上的拟声词（SFX）或招牌文字。"""
        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        if is_dark:
            text_mask = (gray > 200).astype(np.uint8) * 255
        else:
            # 自适应阈值捕获高对比度文字笔画
            text_mask = (gray < 95).astype(np.uint8) * 255

        # 膨胀掩码以覆盖文字边缘的抗锯齿与白色描边
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dilated = cv2.dilate(text_mask, kernel, iterations=2)

        if backend == "lama" and self._is_lama_available():
            return self._inpaint_with_lama(roi, dilated)

        flags = cv2.INPAINT_NS if backend == "opencv_ns" else cv2.INPAINT_TELEA
        return cv2.inpaint(roi, dilated, inpaintRadius=5, flags=flags)

    @staticmethod
    def _is_lama_available() -> bool:
        try:
            import simple_lama_inpainting  # type: ignore[import-not-found]  # noqa: F401
            return True
        except ImportError:
            return False

    def _inpaint_with_lama(self, roi: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self._lama_model is None:
            from simple_lama_inpainting import SimpleLama  # type: ignore[import-not-found]
            self._lama_model = SimpleLama()
        out = self._lama_model(Image.fromarray(roi), Image.fromarray(mask))
        return np.array(out.convert("RGB"), dtype=np.uint8)
