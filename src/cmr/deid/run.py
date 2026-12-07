"""Runs the batch and the second-scan verification for cmr deid."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Sequence

from cmr.deid.dicom import check_dicom_file, deid_dicom_file, dicom_name_parts
from cmr.deid.image import MultiFrameImageError, check_image_file, deid_image_file
from cmr.deid.nifti import check_nifti_file, deid_nifti_file
from cmr.deid.report import DeidReport, FileResult
from cmr.deid.rules import (
    DICOM_EXTENSIONS,
    IMAGE_EXTENSIONS,
    JSON_EXTENSIONS,
    SECOND_SCAN_HIT_REASON,
    TABLE_EXTENSIONS,
    TEXT_EXTENSIONS,
)
from cmr.deid.text import (
    check_json_file,
    check_table_file,
    check_text_file,
    deid_json_file,
    deid_table_file,
    deid_text_file,
    load_name_dict,
    names_from_json_file,
    names_from_table_file,
    names_from_text_file,
)
from cmr.deid.tokens import DEFAULT_PRIVATE_RELDIR, TokenCollisionError, TokenStore
from cmr.paths import PROJECT_ROOT

_IGNORED_FILENAMES = frozenset({".DS_Store", "Thumbs.db"})


def detect_format(path: Path) -> str:
    """Classifies a file path into a supported de-identification format."""
    lower_name = path.name.lower()
    if lower_name.endswith(".nii.gz") or lower_name.endswith(".nii"):
        return "nifti"
    suffix = path.suffix.lower()
    if suffix in DICOM_EXTENSIONS:
        return "dicom"
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in TEXT_EXTENSIONS:
        return "text"
    if suffix in TABLE_EXTENSIONS:
        return "csv" if suffix == ".csv" else "tsv"
    if suffix in JSON_EXTENSIONS:
        return "json"
    if suffix == "" and _has_dicom_preamble(path):
        return "dicom"
    return "unknown"


def _has_dicom_preamble(path: Path) -> bool:
    """Returns True if path begins with a standard 128-byte preamble and DICM."""
    try:
        with path.open("rb") as handle:
            head = handle.read(132)
        return len(head) >= 132 and head[128:132] == b"DICM"
    except OSError:
        return False


def _output_extension(path: Path) -> str:
    """Returns the normalized output file extension, preserving .nii.gz."""
    lower_name = path.name.lower()
    if lower_name.endswith(".nii.gz"):
        return ".nii.gz"
    return path.suffix.lower()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


class DeidUsageError(ValueError):
    """Signals unsafe command line arguments. The CLI exits with code 2."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class InputEntry:
    """Holds one input file. A set error means: do not read the file; report it as failed."""

    path: Path
    source_key: str
    dir_key: str | None
    error: str | None = None


def collect_input_files(
    input_paths: Sequence[Path],
    *,
    exclude_dir: Path | None = None,
) -> list[InputEntry]:
    """Expands files and folder trees into input entries.

    Inside a folder tree, symbolic links are not followed. A link to a file gives a
    failed entry ("symlink_skipped"), so that the report shows it.
    """
    results: list[InputEntry] = []
    seen: set[Path] = set()
    excluded = exclude_dir.resolve() if exclude_dir is not None else None

    for idx, raw_input in enumerate(input_paths):
        raw_path = Path(raw_input)
        if raw_path.is_symlink():
            # Refuses a link given on the command line too.
            results.append(InputEntry(raw_path, f"arg:{idx}", None, "symlink_skipped"))
            continue
        target = raw_path.resolve()
        if target.is_file():
            if target.name in _IGNORED_FILENAMES or target in seen:
                continue
            if excluded is not None and _is_relative_to(target, excluded):
                continue
            seen.add(target)
            results.append(InputEntry(target, f"file:{idx}:{target.name}", None))
        elif target.is_dir():
            walked: list[Path] = []
            for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
                base = Path(dirpath)
                dirnames.sort()
                for name in dirnames:
                    if (base / name).is_symlink():
                        walked.append(base / name)
                walked.extend(base / name for name in filenames)
            for item in sorted(walked):
                rel = item.relative_to(target)
                source_key = f"dir:{idx}:{rel.as_posix()}"
                dir_key = f"dir:{idx}:{rel.parent.as_posix()}" if rel.parent != Path(".") else None
                if item.is_symlink():
                    results.append(InputEntry(item, source_key, dir_key, "symlink_skipped"))
                    continue
                if item.name in _IGNORED_FILENAMES or not item.is_file():
                    continue
                resolved = item.resolve()
                if not _is_relative_to(resolved, target):
                    results.append(InputEntry(item, source_key, dir_key, "outside_input_root"))
                    continue
                if resolved in seen:
                    continue
                if excluded is not None and _is_relative_to(resolved, excluded):
                    continue
                seen.add(resolved)
                results.append(InputEntry(resolved, source_key, dir_key))
        else:
            raise FileNotFoundError("Input path does not exist.")
    return results


def validate_paths(
    input_paths: Sequence[Path],
    out_dir: Path,
    private_dir: Path | None,
    *,
    dict_path: Path | None = None,
    require_empty_out: bool = False,
) -> None:
    """Refuses folders that overlap in an unsafe way.

    The output, the private folder, and each input must not contain one another.
    The dictionary must not be in the output. Raises DeidUsageError with a fixed
    code. The message holds no path.
    """

    def _overlap(a: Path, b: Path) -> bool:
        return a == b or _is_relative_to(a, b) or _is_relative_to(b, a)

    out = Path(out_dir).resolve()
    inputs = [Path(p).resolve() for p in input_paths]
    for inp in inputs:
        if _overlap(out, inp):
            raise DeidUsageError("out_overlaps_input")
    if private_dir is not None:
        priv = Path(private_dir).resolve()
        if _overlap(priv, out):
            raise DeidUsageError("private_dir_overlaps_out")
        for inp in inputs:
            if _overlap(priv, inp):
                raise DeidUsageError("private_dir_overlaps_input")
    if dict_path is not None and _is_relative_to(Path(dict_path).resolve(), out):
        raise DeidUsageError("dict_inside_out")
    if require_empty_out and out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise DeidUsageError("out_not_empty")


def _allocate_token_path(
    out_dir: Path,
    file_token: str,
    ext: str,
    dir_token: str | None,
    *,
    dry_run: bool,
) -> Path:
    """Builds a collision-free output path using tokens only."""
    parent = out_dir / dir_token if dir_token else out_dir
    candidate = parent / f"{file_token}{ext}"
    if dry_run:
        return candidate
    counter = 1
    while candidate.exists():
        candidate = parent / f"{file_token}_{counter}{ext}"
        counter += 1
    return candidate


def _quarantine_file(out_dir: Path, file_path: Path) -> Path:
    """Moves a file that failed the second scan into out_dir/needs_review/."""
    review_dir = out_dir / "needs_review"
    review_dir.mkdir(parents=True, exist_ok=True)
    target = review_dir / file_path.name
    counter = 1
    while target.exists():
        ext = _output_extension(file_path)
        stem = file_path.name[: -len(ext)] if ext else file_path.name
        target = review_dir / f"{stem}_{counter}{ext}"
        counter += 1
    shutil.move(str(file_path), str(target))
    return target


NAME_CHECK_WITH_DICT = "dictionary_and_batch_labels"
NAME_CHECK_WITHOUT_DICT = "batch_labels_only"
NAME_CHECK_NOTE = (
    "Name detection is limited to names after labels, name columns and keys, DICOM "
    "PatientName, and the --dict file. Zero hits do not prove that all names are gone."
)


def collect_batch_names(entries: Sequence[InputEntry], name_dict: Sequence[str]) -> list[str]:
    """Collects names to replace in every file (first pass over the whole batch).

    Sources: the dictionary, values after name labels, name columns and keys, and
    the parts of DICOM PatientName. The list stays in memory only.
    """
    names: set[str] = {n.strip() for n in name_dict if n.strip()}
    for entry in entries:
        if entry.error is not None:
            continue
        fmt = detect_format(entry.path)
        try:
            if fmt == "text":
                names |= names_from_text_file(entry.path)
            elif fmt in ("csv", "tsv"):
                names |= names_from_table_file(entry.path, delimiter="," if fmt == "csv" else "\t")
            elif fmt == "json":
                names |= names_from_json_file(entry.path)
            elif fmt == "dicom":
                names |= dicom_name_parts(entry.path)
        except Exception:
            # The main pass reports the file as failed with a fixed code.
            continue
    return sorted(names, key=len, reverse=True)


def check_file(
    path: Path,
    *,
    name_dict: Sequence[str] = (),
    keep_age_bucket: bool = False,
) -> tuple[str, dict[str, int]]:
    """Scans one file and returns (format, hit_counts)."""
    fmt = detect_format(path)
    try:
        if fmt == "dicom":
            return fmt, check_dicom_file(
                path,
                name_dict=name_dict,
                keep_age_bucket=keep_age_bucket,
            )
        if fmt == "nifti":
            return fmt, check_nifti_file(path)
        if fmt == "image":
            return fmt, check_image_file(path)
        if fmt == "text":
            return fmt, check_text_file(path, name_dict=name_dict)
        if fmt == "csv":
            return fmt, check_table_file(path, delimiter=",", name_dict=name_dict)
        if fmt == "tsv":
            return fmt, check_table_file(path, delimiter="\t", name_dict=name_dict)
        if fmt == "json":
            return fmt, check_json_file(path, name_dict=name_dict)
    except json.JSONDecodeError:
        return fmt, {"invalid_json": 1}
    except Exception:
        return fmt, {"unreadable_file": 1}
    return fmt, {"unsupported_format": 1}


def _ephemeral_file_id(source_key: str) -> str:
    """Returns a non-reversible short hash for log-safe scan summaries."""
    return "SCAN_" + hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:12]


def check_paths(
    input_paths: Sequence[Path],
    *,
    dict_path: Path | None = None,
    keep_age_bucket: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Scans input files or folders and returns (exit_code, safe_summary)."""
    dict_names = load_name_dict(dict_path)
    entries = collect_input_files(input_paths)
    name_dict = collect_batch_names(entries, dict_names)
    counts_by_type: dict[str, int] = {}
    files_with_hits: list[dict[str, Any]] = []

    for entry in entries:
        file_path, source_key = entry.path, entry.source_key
        if entry.error is not None:
            fmt, hits = "unknown", {entry.error: 1}
            counts_by_type[entry.error] = counts_by_type.get(entry.error, 0) + 1
            files_with_hits.append(
                {"scan_id": _ephemeral_file_id(source_key), "format": fmt, "hits": hits}
            )
            continue
        fmt, hits = check_file(
            file_path,
            name_dict=name_dict,
            keep_age_bucket=keep_age_bucket,
        )
        if hits:
            for key, count in hits.items():
                counts_by_type[key] = counts_by_type.get(key, 0) + count
            files_with_hits.append(
                {
                    "scan_id": _ephemeral_file_id(source_key),
                    "format": fmt,
                    "hits": dict(sorted(hits.items())),
                }
            )

    exit_code = 1 if files_with_hits else 0
    summary = {
        "status": "hits_found" if exit_code else "clean",
        "names_checked_by": NAME_CHECK_WITH_DICT if dict_names else NAME_CHECK_WITHOUT_DICT,
        "names_checked_note": NAME_CHECK_NOTE,
        "files_scanned": len(entries),
        "files_with_hits": len(files_with_hits),
        "counts_by_type": dict(sorted(counts_by_type.items())),
        "flagged_files": files_with_hits,
    }
    return exit_code, summary


def _error_code_for(fmt: str, exc: Exception) -> str:
    """Maps an exception and file format to a safe fixed error code."""
    if isinstance(exc, json.JSONDecodeError):
        return "invalid_json"
    if isinstance(exc, TokenCollisionError):
        return "token_collision"
    if isinstance(exc, MultiFrameImageError):
        return "multi_frame_image"
    if fmt == "dicom":
        if exc.args and exc.args[0] == "pixel_data_text_segment":
            return "pixel_data_text_segment"
        return "corrupt_dicom"
    if fmt == "image":
        return "unreadable_image"
    if fmt == "nifti":
        return "corrupt_nifti"
    if fmt == "unknown":
        return "unsupported_format"
    return "read_error"


def run_deid(
    input_paths: Sequence[Path],
    out_dir: Path,
    *,
    dict_path: Path | None = None,
    dry_run: bool = False,
    keep_age_bucket: bool = False,
    assume_clean_pixels: bool = False,
    private_dir: Path | None = None,
) -> tuple[int, DeidReport]:
    """De-identifies all files in input_paths, runs the second scan, and writes report.json.

    Returns exit code 0 when all files are clean. Returns 1 when a file failed or needs
    review after the second scan. Raises DeidUsageError for unsafe folder arguments.
    """
    resolved_out = Path(out_dir).resolve()
    if private_dir is None:
        private_dir = PROJECT_ROOT / DEFAULT_PRIVATE_RELDIR
    validate_paths(
        input_paths,
        resolved_out,
        private_dir,
        dict_path=dict_path,
        require_empty_out=not dry_run,
    )
    dict_names = load_name_dict(dict_path)
    entries = collect_input_files(input_paths, exclude_dir=resolved_out)
    # Names found anywhere in the batch are replaced and checked in every file.
    name_dict = collect_batch_names(entries, dict_names)
    tokens = TokenStore(private_dir=private_dir, dry_run=dry_run)
    report = DeidReport(
        dry_run=dry_run,
        assume_clean_pixels=assume_clean_pixels,
        name_check=NAME_CHECK_WITH_DICT if dict_names else NAME_CHECK_WITHOUT_DICT,
    )
    exit_code = 0

    for entry in entries:
        src_path, source_key, dir_key = entry.path, entry.source_key, entry.dir_key
        file_tok = tokens.file_token(source_key)
        if entry.error is not None:
            report.add(
                FileResult(file_token=file_tok, format="unknown", status="failed", error=entry.error)
            )
            exit_code = 1
            continue
        fmt = detect_format(src_path)
        dir_tok = tokens.dir_token(dir_key) if dir_key is not None else None
        out_path: Path | None = None

        if fmt == "unknown":
            report.add(
                FileResult(
                    file_token=file_tok,
                    format=fmt,
                    status="failed",
                    error="unsupported_format",
                )
            )
            exit_code = 1
            continue

        try:
            review_reasons: list[str] = []
            if fmt == "dicom":
                out_path, counts, review_reasons = deid_dicom_file(
                    src_path,
                    resolved_out,
                    tokens,
                    source_key=source_key,
                    keep_age_bucket=keep_age_bucket,
                    dry_run=dry_run,
                )
            else:
                ext = _output_extension(src_path)
                out_path = _allocate_token_path(
                    resolved_out,
                    file_tok,
                    ext,
                    dir_tok,
                    dry_run=dry_run,
                )
                if fmt == "nifti":
                    counts = deid_nifti_file(src_path, out_path, dry_run=dry_run)
                elif fmt == "image":
                    counts, review_reasons = deid_image_file(src_path, out_path, dry_run=dry_run)
                elif fmt == "text":
                    counts = deid_text_file(
                        src_path,
                        out_path,
                        tokens,
                        name_dict=name_dict,
                        dry_run=dry_run,
                    )
                elif fmt == "csv":
                    counts = deid_table_file(
                        src_path,
                        out_path,
                        tokens,
                        delimiter=",",
                        name_dict=name_dict,
                        dry_run=dry_run,
                    )
                elif fmt == "tsv":
                    counts = deid_table_file(
                        src_path,
                        out_path,
                        tokens,
                        delimiter="\t",
                        name_dict=name_dict,
                        dry_run=dry_run,
                    )
                elif fmt == "json":
                    counts = deid_json_file(
                        src_path,
                        out_path,
                        tokens,
                        name_dict=name_dict,
                        dry_run=dry_run,
                    )
                else:
                    raise ValueError("Unsupported format.")
        except Exception as exc:
            if not dry_run and out_path is not None and out_path.exists():
                out_path.unlink(missing_ok=True)
            report.add(
                FileResult(
                    file_token=file_tok,
                    format=fmt,
                    status="failed",
                    error=_error_code_for(fmt, exc),
                )
            )
            exit_code = 1
            continue

        second_scan_counts: dict[str, int] = {}
        status = "dry_run" if dry_run else "ok"
        rel_out = str(out_path.relative_to(resolved_out)) if (out_path is not None and not dry_run) else None

        if not dry_run and out_path is not None and out_path.is_file():
            _, hits = check_file(
                out_path,
                name_dict=name_dict,
                keep_age_bucket=keep_age_bucket,
            )
            if hits:
                quarantined = _quarantine_file(resolved_out, out_path)
                rel_out = str(quarantined.relative_to(resolved_out))
                second_scan_counts = hits
                review_reasons.append(SECOND_SCAN_HIT_REASON)
                status = "needs_review"
                exit_code = 1
            elif review_reasons:
                status = "needs_review"

        report.add(
            FileResult(
                file_token=file_tok,
                format=fmt,
                status=status,
                output_relpath=rel_out,
                counts=counts,
                review_reasons=review_reasons,
                second_scan_counts=second_scan_counts,
            )
        )

    if not dry_run:
        tokens.save()
        report.write(resolved_out)

    return exit_code, report
