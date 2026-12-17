"""
输入/输出管理模块（单图、章节目录自然排序、CBZ/ZIP/PDF 解包与打包、双语台本导出）。
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

from manga.models import ChapterProject, PageProject

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def natural_sort_key(path: Path) -> list[int | str]:
    """自然数字排序（保证 page_2.png 排在 page_10.png 前面）。"""
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def collect_input_images(input_path: Path, extract_dir: Path) -> list[Path]:
    """
    收集待汉化的漫画页面列表：
    - 单个图片文件
    - 包含多页图片的章节目录
    - `.cbz` / `.zip` 漫画压缩包
    - `.pdf` 漫画文档（如果环境安装了 PyMuPDF `fitz`）
    """
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"输入路径不存在: {p}")

    if p.is_dir():
        imgs = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTS]
        return sorted(imgs, key=natural_sort_key)

    suffix = p.suffix.lower()
    if suffix in SUPPORTED_IMAGE_EXTS:
        return [p]

    if suffix in (".cbz", ".zip"):
        target = extract_dir / f"extracted_{p.stem}"
        target.mkdir(parents=True, exist_ok=True)
        extracted: list[Path] = []
        with zipfile.ZipFile(p, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                mpath = Path(member.filename)
                if mpath.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                    continue
                # 防止 ZipSlip 路径穿越攻击
                safe_name = f"{len(extracted) + 1:04d}_{mpath.name}"
                dest = target / safe_name
                with zf.open(member) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(dest)
        return sorted(extracted, key=natural_sort_key)

    if suffix == ".pdf":
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("解析 PDF 需要安装 pymupdf（`pip install pymupdf`）。") from exc
        target = extract_dir / f"pdf_{p.stem}"
        target.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(p)
        images: list[Path] = []
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=200)
            out_path = target / f"page_{idx:03d}.png"
            pix.save(str(out_path))
            images.append(out_path)
        return images

    raise ValueError(f"不支持的输入格式: {p.suffix}")


def export_cbz(chapter: ChapterProject, output_cbz: Path) -> Path:
    """将整话汉化成品图片打包为标准 `.cbz` 漫画阅读包。"""
    output_cbz.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_cbz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for page in sorted(chapter.pages, key=lambda pg: pg.page_index):
            img_path = Path(page.translated_image_path)
            if img_path.exists():
                arcname = f"{page.page_index:03d}_{img_path.name}"
                zf.write(img_path, arcname=arcname)
    return output_cbz


def export_bilingual_script_markdown(chapter: ChapterProject, output_md: Path) -> Path:
    """导出汉化组标准双语校对台本（Markdown），方便人工复核或字幕导出。"""
    lines: list[str] = [
        f"# {chapter.series_name} - {chapter.chapter_name} 双语校对台本",
        "",
        f"- Job ID: `{chapter.job_id}`",
        f"- 总页数: {len(chapter.pages)}",
        "",
    ]
    for page in sorted(chapter.pages, key=lambda pg: pg.page_index):
        lines.append(f"## 第 {page.page_index} 页（`{page.page_name}`）")
        if page.page_summary:
            lines.append(f"> 剧情摘要：{page.page_summary}")
        lines.append("")
        lines.append("| 顺序 | ID | 类型 | 说话人 | 日文原文 | 中文译文 | 备注 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for reg in sorted(page.regions, key=lambda r: r.order):
            jp = reg.source_text.replace("\n", " ").replace("|", "\\|")
            zh = reg.translated_text.replace("\n", " ").replace("|", "\\|")
            note = reg.translator_notes.replace("\n", " ").replace("|", "\\|")
            lines.append(
                f"| {reg.order} | `{reg.id}` | {reg.kind.value} | {reg.speaker or '-'} | {jp} | {zh} | {note} |"
            )
        lines.append("")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return output_md


def save_page_project(page: PageProject, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(page.model_dump_json(indent=2), encoding="utf-8")
    return dest_path
