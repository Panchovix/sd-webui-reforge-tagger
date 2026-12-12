"""Batch directory tagging with skip/overwrite/append/prepend and frequency stats."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif"}


@dataclass
class BatchSummary:
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    errors: List[str] = field(default_factory=list)
    tag_counts: Dict[str, int] = field(default_factory=dict)


def collect_images(input_dir: Path, recursive: bool = False) -> List[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {input_dir}")
    it = input_dir.rglob("*") if recursive else input_dir.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _merge_caption_text(existing: str, new_text: str, mode: str) -> str:
    ex = existing.strip()
    nw = new_text.strip()
    if mode == "Overwrite" or not ex:
        return nw
    if mode == "Append":
        # Deduplicate comma-separated tags cleanly while preserving order
        parts = [p.strip() for p in ex.split(",") if p.strip()]
        seen = {p.lower() for p in parts}
        for p in [x.strip() for x in nw.split(",") if x.strip()]:
            if p.lower() not in seen:
                parts.append(p)
                seen.add(p.lower())
        return ", ".join(parts)
    if mode == "Prepend":
        parts = [p.strip() for p in nw.split(",") if p.strip()]
        seen = {p.lower() for p in parts}
        for p in [x.strip() for x in ex.split(",") if x.strip()]:
            if p.lower() not in seen:
                parts.append(p)
                seen.add(p.lower())
        return ", ".join(parts)
    return nw


def run_batch(
    input_dir: str,
    output_dir: str,
    output_ext: str,
    recursive: bool,
    existing_mode: str,  # 'Skip' | 'Overwrite' | 'Append' | 'Prepend'
    tag_fn: Callable[[Image.Image], Tuple[str, List[str]]],
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> BatchSummary:
    in_path = Path(input_dir.strip()).expanduser()
    out_root = Path(output_dir.strip()).expanduser() if (output_dir or "").strip() else in_path
    ext = (output_ext or ".txt").strip()
    if not ext.startswith("."):
        ext = "." + ext

    images = collect_images(in_path, recursive=recursive)
    summary = BatchSummary()
    counter: Counter[str] = Counter()
    total = len(images)

    for idx, img_path in enumerate(images, 1):
        rel = img_path.relative_to(in_path)
        caption_path = (out_root / rel).with_suffix(ext)
        if progress_cb is not None:
            progress_cb(idx, total, str(rel))

        if caption_path.is_file() and existing_mode == "Skip":
            summary.skipped += 1
            continue

        try:
            with Image.open(img_path) as im:
                im.load()
                text, tags_list = tag_fn(im)
        except (UnidentifiedImageError, OSError) as exc:
            summary.failed += 1
            summary.errors.append(f"{rel}: {exc}")
            continue
        except Exception as exc:
            summary.failed += 1
            summary.errors.append(f"{rel}: {exc}")
            continue

        existing_text = caption_path.read_text(encoding="utf-8", errors="replace") if caption_path.is_file() else ""
        final_text = _merge_caption_text(existing_text, text, existing_mode)
        caption_path.parent.mkdir(parents=True, exist_ok=True)
        caption_path.write_text(final_text, encoding="utf-8")
        summary.processed += 1
        for t in tags_list:
            counter[t] += 1

    summary.tag_counts = dict(counter.most_common(200))
    return summary
