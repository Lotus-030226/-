"""Provides embedding backends, a numpy cosine vector store and a measurement-only query builder."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Protocol, Sequence
import uuid

import numpy as np

from cmr.rag.corpus import Passage, build_corpus, load_passages_jsonl, save_passages_jsonl

logger = logging.getLogger("cmr.rag")

DEFAULT_COLLECTION_NAME = "cmr_guidelines"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_EMBEDDING_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
_WORD_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Defines the protocol for dense text embedders."""

    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeds a sequence of corpus passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embeds a single query string."""
        ...


@dataclass(frozen=True)
class RetrievedPassage:
    """Holds a passage that vector search returns, with its cosine similarity score."""

    passage_id: str
    doc_id: str
    source_file: str
    page: int
    heading: str
    text: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        """Converts this retrieved passage to a JSON-serializable dict."""
        return asdict(self)


class HashingEmbedder:
    """Embeds text offline with a deterministic bag-of-words and n-gram model. Tests use it (no model download)."""

    def __init__(self, dim: int = 256, model_name: str = "hashing-offline") -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive")
        self.dim = int(dim)
        self.model_name = model_name

    def _encode_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        words = _WORD_RE.findall(text.lower())
        features: list[tuple[str, float]] = []
        for w in words:
            features.append((f"w:{w}", 1.0))
            if len(w) >= 4:
                for i in range(len(w) - 3):
                    features.append((f"c:{w[i:i+4]}", 0.35))
        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i+1]}", 1.25))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return [float(x) for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)


class BgeM3Embedder:
    """Embeds text with sentence-transformers BAAI/bge-m3 for local Mac runs. It loads the model lazily."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        revision: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self.batch_size = int(batch_size)
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            resolved_device = self.device
            if resolved_device is None:
                try:
                    import torch

                    if torch.backends.mps.is_available():
                        resolved_device = "mps"
                    else:
                        resolved_device = "cpu"
                except Exception:
                    resolved_device = "cpu"
            kwargs: dict[str, Any] = {"device": resolved_device}
            if self.revision:
                kwargs["revision"] = self.revision
            self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        arr = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in arr]

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        arr = model.encode(
            [text],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [float(x) for x in arr[0]]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalizes each row of a float32 matrix to unit L2 norm."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape((0, 0)).astype(np.float32)
    if arr.ndim == 1:
        arr = arr.reshape((1, -1))
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    out = arr / safe_norms
    out = np.where(np.isfinite(out), out, 0.0).astype(np.float32)
    return out


def _atomic_write_text(path: Path, text: str) -> None:
    """Writes text atomically to path using a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_save_npz(path: Path, *, embeddings: np.ndarray, passage_ids: Sequence[str]) -> None:
    """Writes float32 vectors and passage IDs atomically to an .npz file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez(
                handle,
                embeddings=np.asarray(embeddings, dtype=np.float32),
                passage_ids=np.asarray(list(passage_ids), dtype=str),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class VectorIndex:
    """Stores clinical guideline passages and searches them by exact cosine similarity (numpy)."""

    def __init__(
        self,
        index_dir: Path | str | None,
        *,
        embedder: Embedder,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.index_dir = Path(index_dir) if index_dir is not None else None
        self.embedder = embedder
        self.collection_name = collection_name
        self._passages: list[Passage] = []
        self._id_to_pos: dict[str, int] = {}
        self._vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)

        if self.index_dir is not None:
            self._load_from_disk()

    def _npz_path(self) -> Path:
        assert self.index_dir is not None
        return self.index_dir / "index.npz"

    def _passages_path(self) -> Path:
        assert self.index_dir is not None
        return self.index_dir / "passages.jsonl"

    def _load_from_disk(self) -> None:
        assert self.index_dir is not None
        npz_path = self._npz_path()
        passages_path = self._passages_path()
        if not npz_path.is_file() and not passages_path.is_file():
            return
        if not npz_path.is_file() or not passages_path.is_file():
            raise ValueError(
                f"Incomplete vector index in {self.index_dir}: expected both index.npz and passages.jsonl"
            )
        passages = load_passages_jsonl(passages_path)
        with np.load(npz_path, allow_pickle=False) as archive:
            if "embeddings" not in archive or "passage_ids" not in archive:
                raise ValueError(f"Invalid index.npz in {self.index_dir}: missing required arrays")
            vectors = np.asarray(archive["embeddings"], dtype=np.float32)
            stored_ids = [str(x) for x in archive["passage_ids"].tolist()]

        if len(passages) != len(stored_ids):
            raise ValueError(
                f"Index mismatch in {self.index_dir}: {len(passages)} passages vs {len(stored_ids)} ids"
            )
        if len(passages) > 0:
            if vectors.ndim != 2 or vectors.shape[0] != len(passages):
                raise ValueError(f"Index shape mismatch in {self.index_dir}: {vectors.shape}")
            if [p.passage_id for p in passages] != stored_ids:
                raise ValueError(f"Passage ID order mismatch between index.npz and passages.jsonl in {self.index_dir}")
            vectors = _normalize_rows(vectors)
        else:
            vectors = np.zeros((0, 0), dtype=np.float32)

        self._passages = passages
        self._id_to_pos = {p.passage_id: idx for idx, p in enumerate(passages)}
        self._vectors = vectors

    def _persist(self) -> None:
        if self.index_dir is None:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        save_passages_jsonl(self._passages, self._passages_path())
        _atomic_save_npz(
            self._npz_path(),
            embeddings=self._vectors,
            passage_ids=[p.passage_id for p in self._passages],
        )

    def reset(self) -> None:
        """Clears stored vectors and passages."""
        self._passages = []
        self._id_to_pos = {}
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        if self.index_dir is not None:
            self._npz_path().unlink(missing_ok=True)
            self._passages_path().unlink(missing_ok=True)

    def count(self) -> int:
        """Returns the number of indexed passages."""
        return len(self._passages)

    def upsert_passages(self, passages: Sequence[Passage], *, batch_size: int = 64) -> int:
        """Embeds passages, normalizes float32 vectors and persists them to disk."""
        if not passages:
            return 0

        new_vectors_list: list[np.ndarray] = []
        step = max(1, int(batch_size))
        for start in range(0, len(passages), step):
            batch = passages[start : start + step]
            texts = [p.text for p in batch]
            embs = self.embedder.embed_documents(texts)
            if len(embs) != len(batch):
                raise ValueError("Embedder returned mismatched vector count")
            normed = _normalize_rows(np.asarray(embs, dtype=np.float32))
            new_vectors_list.append(normed)

        new_matrix = np.vstack(new_vectors_list).astype(np.float32)
        dim = int(new_matrix.shape[1])

        if self._vectors.shape[0] > 0 and self._vectors.shape[1] != dim:
            raise ValueError(
                f"Embedding dimension mismatch: store has {self._vectors.shape[1]}, got {dim}"
            )

        rows: list[np.ndarray] = (
            [self._vectors[i] for i in range(self._vectors.shape[0])]
            if self._vectors.shape[0] > 0
            else []
        )
        for idx, passage in enumerate(passages):
            vec = new_matrix[idx]
            existing_pos = self._id_to_pos.get(passage.passage_id)
            if existing_pos is not None:
                self._passages[existing_pos] = passage
                rows[existing_pos] = vec
            else:
                self._id_to_pos[passage.passage_id] = len(self._passages)
                self._passages.append(passage)
                rows.append(vec)

        self._vectors = np.vstack(rows).astype(np.float32) if rows else np.zeros((0, 0), dtype=np.float32)
        self._persist()
        return len(passages)

    def query(self, query_text: str, *, top_k: int = 4) -> list[RetrievedPassage]:
        """Retrieves top_k passages by exact cosine similarity."""
        n_stored = self.count()
        if n_stored == 0 or top_k <= 0:
            return []
        q_raw = np.asarray(self.embedder.embed_query(query_text), dtype=np.float32).reshape(-1)
        if q_raw.shape[0] != self._vectors.shape[1]:
            raise ValueError(
                f"Query embedding dimension {q_raw.shape[0]} does not match index dimension {self._vectors.shape[1]}"
            )
        q_norm = float(np.linalg.norm(q_raw))
        if q_norm > 0.0 and math.isfinite(q_norm):
            q_vec = q_raw / q_norm
        else:
            q_vec = np.zeros_like(q_raw, dtype=np.float32)

        scores = self._vectors @ q_vec
        k = min(int(top_k), n_stored)

        scored_items: list[RetrievedPassage] = []
        for idx, passage in enumerate(self._passages):
            sim = float(scores[idx])
            if not math.isfinite(sim):
                sim = 0.0
            scored_items.append(
                RetrievedPassage(
                    passage_id=passage.passage_id,
                    doc_id=passage.doc_id,
                    source_file=passage.source_file,
                    page=passage.page,
                    heading=passage.heading,
                    text=passage.text,
                    score=sim,
                )
            )
        scored_items.sort(key=lambda item: (-item.score, item.passage_id))
        return scored_items[:k]

    def get_passage(self, passage_id: str) -> Passage | None:
        """Fetches one passage by ID, or returns None if absent."""
        pos = self._id_to_pos.get(passage_id)
        if pos is None:
            return None
        return self._passages[pos]

    def get_all_passages(self) -> list[Passage]:
        """Returns all passages stored in the index."""
        return list(self._passages)


def _metric_value(case: dict[str, Any], name: str) -> float | None:
    metrics = case.get("clinical_metrics") or {}
    entry = metrics.get(name)
    raw = entry.get("value") if isinstance(entry, dict) else entry
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _dominant_aha_level(case: dict[str, Any], key: str, *, pick_max: bool = True) -> str | None:
    rows = case.get("aha17") or []
    valid: list[tuple[float, str]] = []
    for row in rows:
        seg_id = row.get("segment_id")
        if seg_id is None or not (1 <= int(seg_id) <= 16):
            continue
        if row.get("status") not in ("pass", "warn"):
            continue
        raw = row.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            level = str(row.get("level") or "").strip()
            if level in ("basal", "mid", "apical"):
                valid.append((val, level))
    if not valid:
        return None
    chosen = max(valid, key=lambda x: x[0]) if pick_max else min(valid, key=lambda x: x[0])
    return chosen[1]


def build_query_from_case(case: dict[str, Any]) -> str:
    """Builds a deterministic retrieval query from imaging measurements without disease names."""
    findings: list[str] = []

    lv_ef = _metric_value(case, "lv_ef_pct")
    lv_edvi = _metric_value(case, "lv_edvi_ml_m2")
    lv_edv = _metric_value(case, "lv_edv_ml")
    lv_mass_i = _metric_value(case, "lv_mass_index_g_m2")
    ed_max = _metric_value(case, "ed_local_max_mm")
    ed_iqr = _metric_value(case, "ed_segment_iqr_mm")
    wt_min = _metric_value(case, "wt_segment_min_pct")
    wt_iqr = _metric_value(case, "wt_segment_iqr_pp")
    rv_ef = _metric_value(case, "rv_ef_pct")
    rv_edvi = _metric_value(case, "rv_edvi_ml_m2")
    rv_lv_ed = _metric_value(case, "rv_lv_ed_ratio")

    lv_dilated = (lv_edvi is not None and lv_edvi > 105.0) or (lv_edvi is None and lv_edv is not None and lv_edv > 200.0)
    if lv_ef is not None and lv_ef < 40.0:
        if lv_dilated:
            findings.append("severely reduced LV ejection fraction with dilated left ventricle")
        else:
            findings.append("severely reduced LV ejection fraction")
    elif lv_ef is not None and lv_ef < 50.0:
        if lv_dilated:
            findings.append("mildly reduced LV ejection fraction with dilated left ventricle")
        else:
            findings.append("mildly reduced LV ejection fraction")
    elif lv_dilated:
        findings.append("dilated left ventricle with preserved LV ejection fraction")

    thick_level = _dominant_aha_level(case, "thickness_ED_median_mm", pick_max=True)
    if (ed_max is not None and ed_max >= 15.0) or (lv_mass_i is not None and lv_mass_i > 85.0):
        if ed_iqr is not None and ed_iqr >= 3.0:
            loc = f" {thick_level}" if thick_level else ""
            findings.append(f"asymmetric{loc} wall thickening")
        else:
            loc = f" {thick_level}" if thick_level else ""
            findings.append(f"increased left ventricular wall thickness{loc}")

    if (wt_min is not None and wt_min < 20.0) or (wt_iqr is not None and wt_iqr >= 25.0):
        hypo_level = _dominant_aha_level(case, "wall_thickening_pct", pick_max=False)
        loc = f" {hypo_level}" if hypo_level else ""
        findings.append(f"regional reduced wall thickening{loc}")

    rv_dilated = (rv_edvi is not None and rv_edvi > 110.0) or (rv_lv_ed is not None and rv_lv_ed > 1.2)
    if rv_ef is not None and rv_ef < 45.0:
        if rv_dilated:
            findings.append("reduced RV ejection fraction with dilated right ventricle")
        else:
            findings.append("reduced RV ejection fraction")
    elif rv_dilated:
        findings.append("dilated right ventricle")

    if not findings:
        findings.append("normal biventricular volumes LV ejection fraction RV ejection fraction reference values")

    return "CMR guideline assessment: " + "; ".join(findings)


def resolve_embedder(
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    *,
    revision: str | None = None,
    device: str | None = None,
) -> Embedder:
    """Resolves an embedder by name ('hashing'/'hashing-offline' or a SentenceTransformer model id)."""
    norm = (embedding_model or DEFAULT_EMBEDDING_MODEL).strip()
    if norm.lower() in ("hashing", "hashing-offline"):
        return HashingEmbedder(model_name="hashing-offline")
    resolved_rev = revision if revision is not None else (
        DEFAULT_EMBEDDING_REVISION if norm == DEFAULT_EMBEDDING_MODEL else None
    )
    return BgeM3Embedder(model_name=norm, revision=resolved_rev, device=device)


def _swap_directory_atomic(tmp_dir: Path, dest: Path) -> None:
    """Replaces dest with tmp_dir using a sibling backup to preserve old data on failure."""
    if not dest.exists():
        os.replace(tmp_dir, dest)
        return
    backup = dest.parent / f".{dest.name}.old-{uuid.uuid4().hex[:8]}"
    os.replace(dest, backup)
    try:
        os.replace(tmp_dir, dest)
    except BaseException:
        if not dest.exists() and backup.exists():
            os.replace(backup, dest)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def build_index(
    corpus_dir: Path | str,
    index_dir: Path | str,
    *,
    file_list: Sequence[Path | str] | None = None,
    manifest_path: Path | str | None = None,
    embedder: Embedder | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_revision: str | None = None,
    min_tokens: int = 400,
    max_tokens: int = 600,
    overlap_tokens: int = 80,
    overwrite: bool = False,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    drop_references: bool = True,
    embedding_device: str | None = None,
) -> dict[str, Any]:
    """Builds and atomically persists the local numpy vector index from guideline files."""
    dropped_counts: dict[str, int] = {}
    passages, files = build_corpus(
        corpus_dir,
        file_list=file_list,
        manifest_path=manifest_path,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        drop_references=drop_references,
        dropped_counts=dropped_counts,
    )
    resolved_embedder = embedder or resolve_embedder(
        embedding_model, revision=embedding_revision, device=embedding_device
    )
    dest = Path(index_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=dest.parent))

    try:
        if not overwrite and dest.is_dir():
            src_npz = dest / "index.npz"
            src_jsonl = dest / "passages.jsonl"
            if src_npz.is_file() and src_jsonl.is_file():
                shutil.copy2(src_npz, tmp_dir / "index.npz")
                shutil.copy2(src_jsonl, tmp_dir / "passages.jsonl")

        index = VectorIndex(tmp_dir, embedder=resolved_embedder, collection_name=collection_name)
        index.upsert_passages(passages)
        all_passages = index.get_all_passages()
        save_passages_jsonl(all_passages, tmp_dir / "passages.jsonl")

        from cmr.rag.clients import get_registered_salts, get_registered_secrets
        from cmr.rag.prompt import scan_passage_text

        salts = get_registered_salts()
        secrets = get_registered_secrets()
        scan_hits: list[dict[str, Any]] = []
        for passage in all_passages:
            counts = scan_passage_text(passage, salts=salts, secrets=secrets)
            matched = {k: v for k, v in counts.items() if v > 0}
            if matched:
                scan_hits.append(
                    {
                        "passage_id": passage.passage_id,
                        "counts": matched,
                    }
                )
        if scan_hits:
            logger.warning(
                "Index build scan found %d passage(s) with prompt-scan hits: %s",
                len(scan_hits),
                ", ".join(item["passage_id"] for item in scan_hits),
            )

        summary = {
            "index_dir": str(dest.resolve()),
            "store_format": "numpy_cosine_v1",
            "collection_name": collection_name,
            "embedding_model": resolved_embedder.model_name,
            "embedding_revision": getattr(resolved_embedder, "revision", embedding_revision),
            "n_documents": len(files),
            "n_passages": len(all_passages),
            "source_files": [f.name for f in files],
            "chunk_params": {
                "min_tokens": min_tokens,
                "max_tokens": max_tokens,
                "overlap_tokens": overlap_tokens,
            },
            "drop_references": drop_references,
            "n_reference_passages_dropped": {
                "total": sum(dropped_counts.values()),
                "per_doc": dict(sorted(dropped_counts.items())),
            },
            "n_scan_hits": len(scan_hits),
            "scan_hits": scan_hits,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _atomic_write_text(
            tmp_dir / "index_manifest.json",
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        )
        _swap_directory_atomic(tmp_dir, dest)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return summary
