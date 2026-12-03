"""Corpus ingestion and chunking for local clinical guideline PDFs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Sequence

import yaml

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:section\s+\d+[:.\s-]*|\d+(?:\.\d+){0,3}[.)]?\s+)[A-Za-z].{1,110}$",
    re.IGNORECASE,
)
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
_TOKEN_RE = re.compile(r"\S+")

_REFERENCE_HEADING_RE = re.compile(
    r"^\W*(?:\d+(?:\.\d+)*[.)]?\s*)?(?:references?|bibliography|works\s+cited|literature\s+cited)\b",
    re.IGNORECASE,
)
_CITE_VOLUME_RE = re.compile(r"\b(?:19|20)\d{2};\s?\d+[:(]\s?\d")
_CITE_DOI_RE = re.compile(r"doi\.org|\bdoi:", re.IGNORECASE)
_CITE_ETAL_RE = re.compile(r"\bet al\.")
_CITE_JOURNAL_RE = re.compile(
    r"J Am Coll Cardiol|Eur Heart J|N Engl J Med|Circulation\.|Lancet|JAMA|Am J Cardiol"
)
# Numbered list start followed by an author name and initials, for example "12. Smith JA,".
_CITE_NUMBERED_RE = re.compile(r"(?:^|\s)\d{1,3}\.\s+[A-Z][A-Za-z'\-]+\s+[A-Z]{1,3}\b[,.]")
_CITE_PATTERNS = (_CITE_VOLUME_RE, _CITE_DOI_RE, _CITE_ETAL_RE, _CITE_JOURNAL_RE, _CITE_NUMBERED_RE)

# A passage is a reference list only when it has at least this many citation hits
# and the hits cover at least this share of the characters.
REFERENCE_MIN_HITS = 3
REFERENCE_MIN_CHAR_SHARE = 0.18
# Short tail fragments of a bibliography (one or two citations) have fewer hits but a very high share.
REFERENCE_SHORT_MIN_HITS = 2
REFERENCE_SHORT_MIN_CHAR_SHARE = 0.4


def is_reference_passage(text: str, heading: str | None) -> bool:
    """Return True when a passage is a bibliography, by heading or by citation density."""
    if heading and _REFERENCE_HEADING_RE.match(heading.strip()):
        return True
    if not text:
        return False
    hits = 0
    covered = [False] * len(text)
    for pattern in _CITE_PATTERNS:
        for match in pattern.finditer(text):
            hits += 1
            # Count the whole citation token run around the match (up to 25 characters each side).
            lo = max(0, match.start() - 25)
            hi = min(len(text), match.end() + 25)
            for i in range(lo, hi):
                covered[i] = True
    share = sum(covered) / len(text)
    if hits >= REFERENCE_MIN_HITS and share >= REFERENCE_MIN_CHAR_SHARE:
        return True
    return hits >= REFERENCE_SHORT_MIN_HITS and share >= REFERENCE_SHORT_MIN_CHAR_SHARE


@dataclass(frozen=True)
class PageText:
    """Extracted text for one page of a corpus document."""

    doc_id: str
    source_file: str
    page: int
    text: str


@dataclass(frozen=True)
class Passage:
    """One chunked guideline passage with provenance metadata."""

    passage_id: str
    doc_id: str
    source_file: str
    page: int
    heading: str
    chunk_index: int
    token_count: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Convert this passage to a JSON-serializable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Passage:
        """Build a Passage from a dict."""
        return cls(
            passage_id=str(data["passage_id"]),
            doc_id=str(data["doc_id"]),
            source_file=str(data["source_file"]),
            page=int(data["page"]),
            heading=str(data.get("heading", "")),
            chunk_index=int(data.get("chunk_index", 0)),
            token_count=int(data.get("token_count", len(tokenize(str(data.get("text", "")))))),
            text=str(data["text"]),
        )


def slugify_doc_id(path: Path | str) -> str:
    """Build a stable ASCII identifier from a file stem."""
    stem = Path(path).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug or "document"


def tokenize(text: str) -> list[str]:
    """Split text into whitespace-delimited tokens."""
    return _TOKEN_RE.findall(text)


def _normalize_line(line: str) -> str:
    return re.sub(r"[ \t]+", " ", line).strip()


def detect_heading(line: str) -> str | None:
    """Detect whether a single line is a section heading and return its clean text."""
    clean = _normalize_line(line)
    if not clean or len(clean) < 3 or len(clean) > 120:
        return None

    md_match = _MARKDOWN_HEADING_RE.match(clean)
    if md_match:
        return md_match.group(1).strip()

    if clean.endswith((".", ";", ",")):
        return None

    if _NUMBERED_HEADING_RE.match(clean):
        return clean

    letters = [ch for ch in clean if ch.isalpha()]
    if len(letters) >= 4:
        upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
        words = clean.split()
        if upper_ratio >= 0.85 and 1 <= len(words) <= 14:
            return clean

    # Short standalone title-case line without trailing punctuation.
    words = clean.split()
    if 2 <= len(words) <= 10 and not any(ch in clean for ch in ("=", "%", "<", ">")):
        title_words = sum(
            1
            for w in words
            if w[0].isupper()
            or w.lower() in {"of", "and", "in", "for", "the", "with", "to", "a", "an", "on", "vs", "or"}
        )
        if title_words == len(words) and words[0][0].isupper():
            return clean

    return None


def _resolve_corpus_entry(base: Path, resolved_base: Path, item: Path | str, ext_set: set[str], *, source_label: str) -> Path:
    """Resolve one relative corpus entry and verify that it stays inside corpus_dir."""
    candidate = Path(item)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{source_label} path must stay relative inside corpus_dir: {item}")
    raw_path = base / candidate
    resolved = raw_path.resolve()
    if not resolved.is_relative_to(resolved_base):
        raise ValueError(f"{source_label} path escapes corpus_dir: {item}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Corpus file not found ({source_label}): {item}")
    if resolved.suffix.lower() not in ext_set:
        raise ValueError(f"Unsupported corpus file type ({source_label}): {resolved.name}")
    return resolved


def discover_corpus_files(
    corpus_dir: Path | str,
    *,
    file_list: Sequence[Path | str] | None = None,
    manifest_path: Path | str | None = None,
    extensions: tuple[str, ...] = SUPPORTED_EXTENSIONS,
) -> list[Path]:
    """Resolve an ordered list of local corpus files inside corpus_dir."""
    base = Path(corpus_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {base}")
    resolved_base = base.resolve()
    ext_set = {e.lower() for e in extensions}

    if file_list is not None:
        return [
            _resolve_corpus_entry(base, resolved_base, item, ext_set, source_label="file_list")
            for item in file_list
        ]

    if manifest_path is not None:
        mpath = Path(manifest_path)
        if not mpath.is_file():
            raise FileNotFoundError(f"Corpus manifest not found: {mpath}")
        raw_items: list[str] = []
        if mpath.suffix.lower() in (".yaml", ".yml"):
            parsed = yaml.safe_load(mpath.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                parsed = parsed.get("files", [])
            if not isinstance(parsed, list):
                raise ValueError(f"Expected a file list in {mpath}")
            raw_items = [str(x).strip() for x in parsed if str(x).strip()]
        elif mpath.suffix.lower() == ".json":
            parsed = json.loads(mpath.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                parsed = parsed.get("files", [])
            if not isinstance(parsed, list):
                raise ValueError(f"Expected a file list in {mpath}")
            raw_items = [str(x).strip() for x in parsed if str(x).strip()]
        else:
            for line in mpath.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    raw_items.append(stripped)

        return [
            _resolve_corpus_entry(base, resolved_base, item, ext_set, source_label=f"manifest {mpath.name}")
            for item in raw_items
        ]

    files: list[Path] = []
    for entry in sorted(base.iterdir()):
        if entry.name.startswith("."):
            continue
        resolved = entry.resolve()
        if not resolved.is_relative_to(resolved_base):
            raise ValueError(f"Corpus entry escapes corpus_dir: {entry}")
        if resolved.is_file() and resolved.suffix.lower() in ext_set:
            files.append(resolved)
    return files


def _dehyphenate_line_breaks(text: str) -> str:
    """Join words split across line breaks by a trailing hyphen."""
    return re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)


def extract_pdf_pages(pdf_path: Path | str, *, doc_id: str | None = None) -> list[PageText]:
    """Extract text page by page from a local PDF file using pypdf."""
    from pypdf import PdfReader

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    resolved_doc_id = doc_id or slugify_doc_id(path)
    reader = PdfReader(str(path))
    pages: list[PageText] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        text = _dehyphenate_line_breaks(raw_text.replace("\r\n", "\n").replace("\r", "\n")).strip()
        if text:
            pages.append(
                PageText(
                    doc_id=resolved_doc_id,
                    source_file=path.name,
                    page=idx,
                    text=text,
                )
            )
    return pages


def extract_document_pages(path: Path | str, *, doc_id: str | None = None) -> list[PageText]:
    """Extract pages from a PDF, plain text, or Markdown file."""
    doc_path = Path(path)
    suffix = doc_path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_pages(doc_path, doc_id=doc_id)
    if suffix in (".txt", ".md"):
        resolved_doc_id = doc_id or slugify_doc_id(doc_path)
        raw = _dehyphenate_line_breaks(doc_path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n"))
        parts = raw.split("\f")
        pages: list[PageText] = []
        for idx, part in enumerate(parts, start=1):
            clean = part.strip()
            if clean:
                pages.append(
                    PageText(
                        doc_id=resolved_doc_id,
                        source_file=doc_path.name,
                        page=idx,
                        text=clean,
                    )
                )
        return pages
    raise ValueError(f"Unsupported corpus file type: {doc_path.name}")


@dataclass
class _SectionBlock:
    doc_id: str
    source_file: str
    page: int
    heading: str
    tokens: list[str]


def _split_pages_into_sections(pages: Sequence[PageText]) -> list[_SectionBlock]:
    """Group page lines into contiguous heading-labeled blocks while keeping page provenance."""
    blocks: list[_SectionBlock] = []
    current_heading = "Document"

    for page in pages:
        lines = page.text.splitlines()
        buf_tokens: list[str] = []
        block_heading = current_heading

        for line in lines:
            norm = _normalize_line(line)
            if not norm:
                continue
            heading = detect_heading(norm)
            if heading is not None:
                if buf_tokens:
                    blocks.append(
                        _SectionBlock(
                            doc_id=page.doc_id,
                            source_file=page.source_file,
                            page=page.page,
                            heading=block_heading,
                            tokens=buf_tokens,
                        )
                    )
                    buf_tokens = []
                current_heading = heading
                block_heading = heading
            else:
                buf_tokens.extend(tokenize(norm))

        if buf_tokens:
            blocks.append(
                _SectionBlock(
                    doc_id=page.doc_id,
                    source_file=page.source_file,
                    page=page.page,
                    heading=block_heading,
                    tokens=buf_tokens,
                )
            )

    return blocks


def chunk_pages(
    pages: Sequence[PageText],
    *,
    min_tokens: int = 400,
    max_tokens: int = 600,
    overlap_tokens: int = 80,
    drop_references: bool = True,
    dropped_counts: dict[str, int] | None = None,
) -> list[Passage]:
    """Split extracted pages into passages of 400-600 tokens with overlap, keeping page and heading.

    With drop_references, bibliography passages are removed after id assignment, so the ids of
    kept passages do not change. dropped_counts (doc_id -> count) receives the dropped totals.
    """
    if min_tokens <= 0 or max_tokens < min_tokens:
        raise ValueError(f"Invalid chunk token bounds: min={min_tokens}, max={max_tokens}")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError(f"overlap_tokens must be in [0, {max_tokens}), got {overlap_tokens}")

    target_tokens = (min_tokens + max_tokens) // 2
    blocks = _split_pages_into_sections(pages)
    if not blocks:
        return []

    # Merge consecutive blocks that share the same doc_id and heading when still under max_tokens,
    # keeping the starting page of the merged chunk.
    merged: list[_SectionBlock] = []
    for block in blocks:
        if (
            merged
            and merged[-1].doc_id == block.doc_id
            and merged[-1].heading == block.heading
            and len(merged[-1].tokens) + len(block.tokens) <= max_tokens
        ):
            merged[-1].tokens.extend(block.tokens)
        else:
            merged.append(
                _SectionBlock(
                    doc_id=block.doc_id,
                    source_file=block.source_file,
                    page=block.page,
                    heading=block.heading,
                    tokens=list(block.tokens),
                )
            )

    passages: list[Passage] = []
    per_page_counter: dict[tuple[str, int], int] = {}

    def emit(doc_id: str, source_file: str, page: int, heading: str, tokens: list[str]) -> None:
        key = (doc_id, page)
        chunk_idx = per_page_counter.get(key, 0)
        per_page_counter[key] = chunk_idx + 1
        pid = f"{doc_id}_p{page:03d}_c{chunk_idx:02d}"
        if drop_references and is_reference_passage(" ".join(tokens), heading):
            if dropped_counts is not None:
                dropped_counts[doc_id] = dropped_counts.get(doc_id, 0) + 1
            return
        passages.append(
            Passage(
                passage_id=pid,
                doc_id=doc_id,
                source_file=source_file,
                page=page,
                heading=heading,
                chunk_index=chunk_idx,
                token_count=len(tokens),
                text=" ".join(tokens),
            )
        )

    for block in merged:
        toks = block.tokens
        if len(toks) <= max_tokens:
            emit(block.doc_id, block.source_file, block.page, block.heading, toks)
            continue

        start = 0
        n = len(toks)
        while start < n:
            end = min(start + target_tokens, n)
            # Extend slightly up to max_tokens to finish the current sentence or tail cleanly.
            if n - end < min_tokens // 2 and n - start <= max_tokens:
                end = n
            elif end < n:
                search_hi = min(start + max_tokens, n)
                for probe in range(end, search_hi):
                    if toks[probe - 1].endswith((".", "?", "!")):
                        end = probe
                        break
            chunk_toks = toks[start:end]
            emit(block.doc_id, block.source_file, block.page, block.heading, chunk_toks)
            if end >= n:
                break
            next_start = max(start + 1, end - overlap_tokens)
            start = next_start

    return passages


def build_corpus(
    corpus_dir: Path | str,
    *,
    file_list: Sequence[Path | str] | None = None,
    manifest_path: Path | str | None = None,
    min_tokens: int = 400,
    max_tokens: int = 600,
    overlap_tokens: int = 80,
    drop_references: bool = True,
    dropped_counts: dict[str, int] | None = None,
) -> tuple[list[Passage], list[Path]]:
    """Load corpus files, extract pages, and chunk into passages."""
    files = discover_corpus_files(corpus_dir, file_list=file_list, manifest_path=manifest_path)
    all_passages: list[Passage] = []
    seen_doc_ids: dict[str, int] = {}

    for path in files:
        base_id = slugify_doc_id(path)
        count = seen_doc_ids.get(base_id, 0)
        seen_doc_ids[base_id] = count + 1
        doc_id = base_id if count == 0 else f"{base_id}_{count}"
        pages = extract_document_pages(path, doc_id=doc_id)
        passages = chunk_pages(
            pages,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            drop_references=drop_references,
            dropped_counts=dropped_counts,
        )
        all_passages.extend(passages)

    return all_passages, files


def save_passages_jsonl(passages: Sequence[Passage], path: Path | str) -> Path:
    """Write passages atomically to a UTF-8 JSONL file."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for passage in passages:
                handle.write(json.dumps(passage.to_dict(), ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def load_passages_jsonl(path: Path | str) -> list[Passage]:
    """Read passages from a UTF-8 JSONL file."""
    src = Path(path)
    passages: list[Passage] = []
    with src.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                passages.append(Passage.from_dict(json.loads(stripped)))
    return passages
