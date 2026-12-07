"""Tests PNG, JPEG, and TIFF metadata stripping."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmr.deid.image import check_image_file, deid_image_file
from cmr.deid.rules import IMAGE_REVIEW_PIXEL_TEXT


def test_png_and_jpeg_strip_exif_and_text_chunks(tmp_path: Path) -> None:
    """Drops fake EXIF, PNG text chunks, and TIFF text tags on re-encode."""
    Image = pytest.importorskip("PIL.Image")
    PngInfo = pytest.importorskip("PIL.PngImagePlugin").PngInfo

    marker = "IMG_MARKER_4421"

    # Creates a synthetic PNG with a text chunk.
    png_src = tmp_path / "raw_img.png"
    png_dst = tmp_path / "clean_img.png"
    png_meta = PngInfo()
    png_meta.add_text("Author", f"Patient {marker}")
    png_meta.add_text("Comment", f"Hospital {marker}")
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(png_src, format="PNG", pnginfo=png_meta)

    assert check_image_file(png_src).get("png_text_chunk", 0) == 2
    counts, reasons = deid_image_file(png_src, png_dst)
    assert counts["png_text_chunk"] == 2
    assert reasons == [IMAGE_REVIEW_PIXEL_TEXT]
    assert check_image_file(png_dst) == {}
    assert marker.encode("utf-8") not in png_dst.read_bytes()

    # Creates a synthetic JPEG with EXIF.
    jpg_src = tmp_path / "raw_img.jpg"
    jpg_dst = tmp_path / "clean_img.jpg"
    img = Image.new("RGB", (16, 16), color=(40, 50, 60))
    exif = img.getexif()
    exif[270] = f"Description {marker}"
    exif[315] = f"Artist {marker}"
    img.save(jpg_src, format="JPEG", exif=exif.tobytes())

    assert check_image_file(jpg_src).get("image_exif", 0) == 1
    jpg_counts, jpg_reasons = deid_image_file(jpg_src, jpg_dst)
    assert jpg_counts["image_exif"] == 1
    assert jpg_reasons == [IMAGE_REVIEW_PIXEL_TEXT]
    assert check_image_file(jpg_dst) == {}
    assert marker.encode("utf-8") not in jpg_dst.read_bytes()

    # Creates a synthetic TIFF with an ImageDescription tag.
    tif_src = tmp_path / "raw_img.tiff"
    tif_dst = tmp_path / "clean_img.tiff"
    Image.new("L", (16, 16), color=128).save(tif_src, format="TIFF", tiffinfo={270: f"TIFF {marker}"})
    assert check_image_file(tif_src).get("tiff_metadata_tag", 0) >= 1
    deid_image_file(tif_src, tif_dst)
    assert check_image_file(tif_dst) == {}
    assert marker.encode("utf-8") not in tif_dst.read_bytes()


def test_tiff_iptc_gps_and_xp_tags_are_found_and_removed(tmp_path: Path) -> None:
    """Checks that IPTC, Photoshop, and XP tags in a TIFF are hits and do not stay."""
    Image = pytest.importorskip("PIL.Image")
    TiffImagePlugin = pytest.importorskip("PIL.TiffImagePlugin")
    marker = "XPMARKER2207"
    info = TiffImagePlugin.ImageFileDirectory_v2()
    from PIL.TiffTags import TYPES

    byte_type = next(key for key, name in TYPES.items() if name == "byte")
    undefined_type = next(key for key, name in TYPES.items() if name == "undefined")
    info[40092] = f"{marker}".encode("utf-16-le")
    info.tagtype[40092] = byte_type
    info[33723] = marker.encode("ascii")
    info.tagtype[33723] = undefined_type
    src = tmp_path / "xp.tiff"
    dst = tmp_path / "clean.tiff"
    Image.new("L", (8, 8), color=5).save(src, format="TIFF", tiffinfo=info)

    assert check_image_file(src).get("tiff_metadata_tag", 0) >= 2
    deid_image_file(src, dst)
    assert check_image_file(dst) == {}
    assert marker.encode("ascii") not in dst.read_bytes()


def test_jpeg_photoshop_iptc_block_is_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that a JPEG Photoshop (IPTC) block is a hit."""
    Image = pytest.importorskip("PIL.Image")
    from cmr.deid import image as image_mod

    src = tmp_path / "in.jpg"
    Image.new("RGB", (8, 8)).save(src, format="JPEG")
    real_inspect = image_mod._inspect_image_metadata

    def _with_photoshop(img):
        img.info["photoshop"] = {0x0404: b"IPTC payload"}
        return real_inspect(img)

    monkeypatch.setattr(image_mod, "_inspect_image_metadata", _with_photoshop)
    assert check_image_file(src).get("image_iptc") == 1


def test_multi_page_tiff_fails_closed(tmp_path: Path) -> None:
    """Checks that pages after the first are not dropped without notice."""
    Image = pytest.importorskip("PIL.Image")
    from cmr.deid.image import MultiFrameImageError

    src = tmp_path / "pages.tiff"
    first = Image.new("L", (8, 8), color=1)
    second = Image.new("L", (8, 8), color=2)
    first.save(src, format="TIFF", save_all=True, append_images=[second])
    assert check_image_file(src).get("image_extra_frames") == 1
    with pytest.raises(MultiFrameImageError):
        deid_image_file(src, tmp_path / "out.tiff")
    assert not (tmp_path / "out.tiff").exists()


def test_image_warnings_are_not_printed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Checks that a Pillow warning with metadata text does not reach stderr."""
    import warnings

    Image = pytest.importorskip("PIL.Image")
    from cmr.deid import image as image_mod

    marker = "WARNMARKER6060"
    src = tmp_path / "in.png"
    Image.new("RGB", (8, 8)).save(src, format="PNG")
    real_inspect = image_mod._inspect_image_metadata

    def _warning_inspect(img):
        warnings.warn(f"Corrupt EXIF {marker}", UserWarning)
        return real_inspect(img)

    monkeypatch.setattr(image_mod, "_inspect_image_metadata", _warning_inspect)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        deid_image_file(src, tmp_path / "out.png")
        check_image_file(src)
    cap = capsys.readouterr()
    assert marker not in cap.out + cap.err
