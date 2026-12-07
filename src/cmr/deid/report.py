"""Defines the report models and writes the JSON report of de-identification runs."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from cmr.deid.rules import IMAGE_REVIEW_PIXEL_TEXT


def _count_keys(counts: dict[str, int]) -> dict[str, int]:
    """Prefixes count keys so the scanner never reads them as personal field names."""
    return {f"n_{key}": int(value) for key, value in sorted(counts.items())}


@dataclass
class FileResult:
    """Holds the de-identification result of one file: tokens and counts only."""

    file_token: str
    format: str
    status: str
    output_relpath: str | None = None
    counts: dict[str, int] = field(default_factory=dict)
    review_reasons: list[str] = field(default_factory=list)
    second_scan_counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializes this file record without any original values."""
        return {
            "file_token": self.file_token,
            "format": self.format,
            "status": self.status,
            "output_relpath": self.output_relpath,
            "counts": _count_keys(self.counts),
            "review_reasons": list(self.review_reasons),
            "second_scan_counts": _count_keys(self.second_scan_counts),
            "error": self.error,
        }


@dataclass
class DeidReport:
    """Holds the aggregate report of a de-identification run."""

    dry_run: bool = False
    assume_clean_pixels: bool = False
    name_check: str = "batch_labels_only"
    files: list[FileResult] = field(default_factory=list)

    def add(self, item: FileResult) -> None:
        """Appends one file result to the report."""
        self.files.append(item)

    def to_dict(self) -> dict[str, Any]:
        """Builds a JSON-ready report dictionary with counts, reviews, and failures."""
        counts_by_type: dict[str, int] = {}
        needs_review: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        quarantined = 0
        processed = 0

        for item in self.files:
            for key, count in item.counts.items():
                counts_by_type[key] = counts_by_type.get(key, 0) + int(count)
            if item.status == "failed":
                failed.append(
                    {
                        "file_token": item.file_token,
                        "format": item.format,
                        "error": item.error or "processing_failed",
                    }
                )
                continue
            processed += 1
            if item.second_scan_counts:
                quarantined += 1
            visible_reasons = [
                reason
                for reason in item.review_reasons
                if not (self.assume_clean_pixels and reason == IMAGE_REVIEW_PIXEL_TEXT)
            ]
            if visible_reasons:
                needs_review.append(
                    {
                        "file_token": item.file_token,
                        "output_relpath": item.output_relpath,
                        "reasons": visible_reasons,
                    }
                )

        return {
            "dry_run": self.dry_run,
            "assume_clean_pixels": self.assume_clean_pixels,
            "names_checked_by": self.name_check,
            "summary": {
                "total_files": len(self.files),
                "processed": processed,
                "needs_review": len(needs_review),
                "failed": len(failed),
                "quarantined": quarantined,
                "counts_by_type": _count_keys(counts_by_type),
            },
            "files": [item.to_dict() for item in self.files],
            "needs_review": needs_review,
            "failed": failed,
        }

    def write(self, out_dir: Path) -> Path:
        """Writes report.json into out_dir."""
        report_path = out_dir / "report.json"
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        report_path.write_text(payload, encoding="utf-8")
        return report_path
