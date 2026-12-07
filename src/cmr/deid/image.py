"""Strips and verifies metadata of raster images (PNG, JPEG, TIFF)."""
from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import secrets
from typing import Any, Iterator
import warnings

from cmr.deid.rules import IMAGE_REVIEW_PIXEL_TEXT

# TIFF tags that carry descriptive text or embedded metadata blocks.
_TIFF_METADATA_TAGS: frozenset[int] = frozenset({
    269,    # DocumentName
    270,    # ImageDescription
    271,    # Make
    272,    # Model
    285,    # PageName
    305,    # Software
    306,    # DateTime
    315,    # Artist
    316,    # HostComputer
    700,    # XMP
    33432,  # Copyright
    34665,  # ExifIFD
    34675,  # ICCProfile
    37510,  # UserComment
    33723,  # IPTC
    34377,  # Photoshop (holds IPTC)
    34853,  # GPSInfo
    40091,  # XPTitle
    40092,  # XPComment
    40093,  # XPAuthor
    40094,  # XPKeywords
    40095,  # XPSubject
})

_EXT_TO_FORMAT: dict[str, str] = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


@contextmanager
def _quiet_pil() -> Iterator[None]:
    """Silences Pillow logs and warnings. They can print metadata values such as EXIF text."""
    # A parent logger flag does not stop child loggers such as PIL.TiffImagePlugin.
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            yield
    finally:
        logging.disable(previous)


class MultiFrameImageError(ValueError):
    """Signals an image with more than one page or frame. The tool supports single images only."""


def _require_pil() -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for image de-identification. Install with: uv sync --extra deid"
        ) from exc
    return Image


def _inspect_image_metadata(img: Any) -> dict[str, int]:
    """Counts EXIF, XMP, ICC, PNG text chunks, comments, and TIFF text tags."""
    counts: dict[str, int] = {}
    info = getattr(img, "info", {}) or {}

    # A TIFF file keeps its base tags in the EXIF object. Tag checks cover TIFF.
    is_tiff = getattr(img, "format", None) == "TIFF"
    try:
        exif = None if is_tiff else img.getexif()
    except Exception:
        exif = None
    if (exif and len(exif) > 0) or ("exif" in info and info["exif"]):
        counts["image_exif"] = 1

    if info.get("icc_profile"):
        counts["image_icc_profile"] = 1

    if info.get("xmp") or info.get("XML:com.adobe.xmp"):
        counts["image_xmp"] = 1

    if info.get("comment"):
        counts["image_comment"] = 1

    if info.get("photoshop") or info.get("iptc"):
        counts["image_iptc"] = 1

    if int(getattr(img, "n_frames", 1) or 1) > 1:
        counts["image_extra_frames"] = int(img.n_frames) - 1

    png_text = getattr(img, "text", None)
    if isinstance(png_text, dict) and len(png_text) > 0:
        counts["png_text_chunk"] = len(png_text)

    tag_v2 = getattr(img, "tag_v2", None)
    if tag_v2 is not None:
        tiff_hits = 0
        # Scans the tags of every page, not only the first page.
        for frame in range(int(getattr(img, "n_frames", 1) or 1)):
            img.seek(frame)
            tiff_hits += sum(1 for tag_id in _TIFF_METADATA_TAGS if tag_id in img.tag_v2)
        img.seek(0)
        if tiff_hits > 0:
            counts["tiff_metadata_tag"] = tiff_hits

    return counts


def _deid_image_file(
    src_path: Path,
    dst_path: Path | None,
    *,
    dry_run: bool = False,
) -> tuple[dict[str, int], list[str]]:
    """Re-encodes pixels into a fresh image file without metadata."""
    Image = _require_pil()
    target_format = _EXT_TO_FORMAT.get(src_path.suffix.lower())
    if target_format is None:
        raise ValueError("Unsupported image format.")

    with Image.open(src_path) as img:
        if int(getattr(img, "n_frames", 1) or 1) > 1:
            # Pages after the first would be lost without notice: fail closed.
            raise MultiFrameImageError("multi_frame_image")
        img.load()
        counts = _inspect_image_metadata(img)
        work = img
        if work.mode == "P":
            work = work.convert("RGBA" if "transparency" in work.info else "RGB")
        if target_format == "JPEG" and work.mode not in ("L", "RGB", "CMYK"):
            work = work.convert("RGB")
        clean = Image.frombytes(work.mode, work.size, work.tobytes())

    if not dry_run and dst_path is not None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dst_path.parent / f".tmp-{secrets.token_hex(6)}{dst_path.suffix.lower()}"
        try:
            save_kwargs: dict[str, Any] = {"format": target_format}
            if target_format == "JPEG":
                save_kwargs["quality"] = 95
            clean.save(tmp_path, **save_kwargs)
            os.replace(tmp_path, dst_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return counts, [IMAGE_REVIEW_PIXEL_TEXT]


def _check_image_file(path: Path) -> dict[str, int]:
    """Scans an image file for remaining EXIF, XMP, ICC, text chunks, or TIFF tags."""
    Image = _require_pil()
    with Image.open(path) as img:
        img.load()
        return _inspect_image_metadata(img)


def deid_image_file(
    src_path: Path,
    dst_path: Path | None,
    *,
    dry_run: bool = False,
) -> tuple[dict[str, int], list[str]]:
    """Re-encodes pixels into a fresh image file without metadata."""
    with _quiet_pil():
        return _deid_image_file(src_path, dst_path, dry_run=dry_run)


def check_image_file(path: Path) -> dict[str, int]:
    """Scans an image file for remaining EXIF, XMP, ICC, text chunks, or TIFF tags."""
    with _quiet_pil():
        return _check_image_file(path)
