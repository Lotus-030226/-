"""Retrieves candidate-aware passages: multi-query, BM25 hybrid, filters and an optional reranker.

The module adds a second path next to the ``VectorIndex.query`` path. It fuses several ranked lists by reciprocal rank fusion (RRF).
All query text comes from fixed templates in ``configs/rag_queries.yaml`` plus the measurement query.
No case value or id enters a template query.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence
import weakref

import yaml

from cmr.rag.index import RetrievedPassage, VectorIndex, _metric_value, build_query_from_case

logger = logging.getLogger("cmr.rag")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_QUERIES_CONFIG = PROJECT_ROOT / "configs" / "rag_queries.yaml"
DEFAULT_EXCLUDE_DOCS = ["acs_2023_esc", "ph_2022_esc_ers", "udmi4_mi_2018"]
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATE_CODES = ("NOR", "MINF", "DCM", "HCM", "RV")
FINDING_KEYS = ("lv_ef_low", "lv_dilated", "lv_mass_high", "rv_dilated", "rv_ef_low")

DEFAULT_WEIGHTS = {"baseline": 1.0, "cand1": 1.0, "cand2": 0.6, "finding": 0.6, "pair": 0.8}
DEFAULT_THRESHOLDS = {
    "small_margin": 0.2,
    "lvef_low_pct": 50.0,
    "rvef_low_pct": 42.0,
    "lv_edvi_upper_male": 107.0,
    "lv_edvi_upper_female": 99.0,
    "lv_mass_index_high_g_m2": 85.0,
    "rv_edvi_high_ml_m2": 110.0,
    "rv_lv_ed_ratio_high": 1.2,
}
_CODE_ALIASES = {
    "NOR": "NOR", "NORMAL": "NOR",
    "MINF": "MINF", "MI": "MINF",
    "DCM": "DCM",
    "HCM": "HCM",
    "RV": "RV", "ARV": "RV", "ARVC": "RV", "RVA": "RV",
}

Reranker = Callable[[str, Sequence[str]], Sequence[float]]


@dataclass
class RetrievalConfig:
    """Holds retrieval strategy flags, limits and query templates."""

    multi_query: bool = True
    hybrid_bm25: bool = True
    rerank: bool = False
    exclude_docs: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE_DOCS))
    drop_abbreviation_passages: bool = True
    top_k: int = 4
    per_query_k: int = 8
    rrf_k: int = 60
    rerank_model: str = DEFAULT_RERANK_MODEL
    rerank_device: str = "cpu"
    rerank_pool: int = 20
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    thresholds: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    # None means the code reads the templates from the default yaml file when needed.
    candidate_queries: dict[str, list[str]] | None = None
    finding_queries: dict[str, list[str]] | None = None
    pair_queries: dict[str, list[str]] | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RetrievalConfig":
        """Builds a config from a parsed yaml mapping. Raises ValueError for unknown keys."""
        allowed = {f.name for f in fields(cls)}
        flat: dict[str, Any] = {}
        strategy = data.get("strategy") or {}
        if not isinstance(strategy, Mapping):
            raise ValueError("'strategy' must be a mapping")
        flat.update(strategy)
        for key in ("weights", "thresholds", "candidate_queries", "finding_queries", "pair_queries"):
            if key in data and data[key] is not None:
                flat[key] = data[key]
        unknown = sorted(set(flat) - allowed)
        if unknown:
            raise ValueError(f"Unknown retrieval config keys: {unknown}")
        cfg = cls(**flat)
        cfg.weights = {**DEFAULT_WEIGHTS, **{str(k): float(v) for k, v in cfg.weights.items()}}
        cfg.thresholds = {**DEFAULT_THRESHOLDS, **{str(k): float(v) for k, v in cfg.thresholds.items()}}
        cfg.exclude_docs = [str(x) for x in (cfg.exclude_docs or [])]
        cfg.top_k, cfg.per_query_k = int(cfg.top_k), int(cfg.per_query_k)
        cfg.rrf_k, cfg.rerank_pool = int(cfg.rrf_k), int(cfg.rerank_pool)
        if cfg.top_k <= 0 or cfg.per_query_k <= 0 or cfg.rrf_k < 0 or cfg.rerank_pool <= 0:
            raise ValueError("top_k, per_query_k and rerank_pool must be positive; rrf_k must not be negative")
        return cfg

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "RetrievalConfig":
        """Loads a config from configs/rag_queries.yaml (or a given path)."""
        cfg_path = Path(path) if path is not None else DEFAULT_QUERIES_CONFIG
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Invalid retrieval config in {cfg_path}: expected a mapping")
        return cls.from_dict(data)

    def with_changes(self, **changes: Any) -> "RetrievalConfig":
        """Returns a copy with some fields replaced."""
        from dataclasses import replace

        return replace(self, **changes)


def load_retrieval_config(path: Path | str | None = None) -> RetrievalConfig:
    """Loads the retrieval config. Same as RetrievalConfig.from_yaml."""
    return RetrievalConfig.from_yaml(path)


_DEFAULT_TEMPLATES: dict[str, dict[str, list[str]]] | None = None


def _templates(cfg: RetrievalConfig) -> dict[str, dict[str, list[str]]]:
    """Returns candidate, finding and pair templates, falling back to the default yaml."""
    global _DEFAULT_TEMPLATES
    if cfg.candidate_queries is not None and cfg.finding_queries is not None and cfg.pair_queries is not None:
        return {
            "candidate": cfg.candidate_queries,
            "finding": cfg.finding_queries,
            "pair": cfg.pair_queries,
        }
    if _DEFAULT_TEMPLATES is None:
        base = RetrievalConfig.from_yaml()
        _DEFAULT_TEMPLATES = {
            "candidate": base.candidate_queries or {},
            "finding": base.finding_queries or {},
            "pair": base.pair_queries or {},
        }
    return {
        "candidate": cfg.candidate_queries if cfg.candidate_queries is not None else _DEFAULT_TEMPLATES["candidate"],
        "finding": cfg.finding_queries if cfg.finding_queries is not None else _DEFAULT_TEMPLATES["finding"],
        "pair": cfg.pair_queries if cfg.pair_queries is not None else _DEFAULT_TEMPLATES["pair"],
    }


# ---------------------------------------------------------------------------
# Tokenizer, BM25, RRF
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*|[≥≤<>±%]")
_BM25_STOP = frozenset(
    "a an and are as at be by for from in is it of on or that the this to was were with".split()
)


def tokenize(text: str) -> list[str]:
    """Returns lower-case word tokens. Numbers and symbols such as lvef, >=, % stay as tokens."""
    return [t for t in _TOKEN_RE.findall(str(text).lower()) if t not in _BM25_STOP]


class BM25:
    """Scores documents with Okapi BM25 over a fixed list of documents."""

    def __init__(self, documents: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._tf: list[dict[str, int]] = []
        self._len: list[int] = []
        df: dict[str, int] = {}
        for doc in documents:
            tokens = tokenize(doc)
            counts: dict[str, int] = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            self._tf.append(counts)
            self._len.append(len(tokens))
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1
        self.n_docs = len(self._tf)
        self.avg_len = (sum(self._len) / self.n_docs) if self.n_docs else 0.0
        self._idf = {
            tok: math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5)) for tok, n in df.items()
        }

    def scores(self, query: str) -> list[float]:
        """Returns one BM25 score per document, in document order."""
        out = [0.0] * self.n_docs
        q_tokens = set(tokenize(query))
        for tok in q_tokens:
            idf = self._idf.get(tok)
            if idf is None:
                continue
            for i, counts in enumerate(self._tf):
                tf = counts.get(tok)
                if not tf:
                    continue
                norm = 1.0 - self.b + self.b * (self._len[i] / self.avg_len if self.avg_len else 0.0)
                out[i] += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)
        return out


def rrf_fuse(
    ranked_lists: Sequence[Sequence[str]],
    *,
    weights: Sequence[float] | None = None,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuses ranked id lists by reciprocal rank fusion.

    Score = sum of weight / (rrf_k + rank), rank starting at 1. An id appears once per list.
    Ties break by id, so the order is deterministic.
    """
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights and ranked_lists must have the same length")
    scores: dict[str, float] = {}
    for idx, ranked in enumerate(ranked_lists):
        w = 1.0 if weights is None else float(weights[idx])
        seen: set[str] = set()
        rank = 0
        for pid in ranked:
            if pid in seen:
                continue
            seen.add(pid)
            rank += 1
            scores[pid] = scores.get(pid, 0.0) + w / (rrf_k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# ---------------------------------------------------------------------------
# Abbreviation and glossary passages
# ---------------------------------------------------------------------------

_ACRONYM_RE = re.compile(r"^[A-Z][A-Z0-9]{1,7}s?$|^[A-Z][A-Za-z]*[A-Z][A-Za-z0-9]*$")
_SENTENCE_END_RE = re.compile(r"[a-z\)\]0-9]\.(?:\s|$)")
_FUNCTION_WORDS = frozenset(
    "is are was were be been has have had will would should may might can could shall must "
    "we our patients patient recommended recommend".split()
)


def is_abbreviation_passage(text: str) -> bool:
    """Returns True when a passage is mostly 'ACRONYM expansion' pairs (a glossary).

    The rule is conservative. All of these must hold:
    - at least 20 tokens;
    - acronyms are at least 12 percent of the tokens;
    - at most 2 percent of the tokens are verbs or function words such as 'is', 'should', 'patients';
    - at most 4 percent of the tokens end a sentence.
    """
    tokens = re.findall(r"\S+", str(text))
    n = len(tokens)
    if n < 20:
        return False
    stripped = [t.strip(".,;:()[]") for t in tokens]
    acronyms = sum(1 for t in stripped if len(t) >= 2 and _ACRONYM_RE.match(t) and not t.isdigit())
    if acronyms / n < 0.12:
        return False
    function = sum(1 for t in stripped if t.lower() in _FUNCTION_WORDS)
    if function / n > 0.02:
        return False
    sentence_ends = len(_SENTENCE_END_RE.findall(str(text)))
    return sentence_ends / n <= 0.04


# ---------------------------------------------------------------------------
# Per-index cache
# ---------------------------------------------------------------------------


class _IndexView:
    """Holds the cached BM25 model and abbreviation flags for one index."""

    def __init__(self, index: VectorIndex) -> None:
        self.passages = index.get_all_passages()
        self.ids = [p.passage_id for p in self.passages]
        self.bm25 = BM25([p.text for p in self.passages])
        self.abbreviation_ids = {p.passage_id for p in self.passages if is_abbreviation_passage(p.text)}
        self.signature = _signature(index)


def _signature(index: VectorIndex) -> tuple[int, str, str]:
    passages = index.get_all_passages()
    return (
        len(passages),
        passages[0].passage_id if passages else "",
        passages[-1].passage_id if passages else "",
    )


_VIEW_CACHE: "weakref.WeakKeyDictionary[Any, _IndexView]" = weakref.WeakKeyDictionary()


def _view(index: VectorIndex) -> _IndexView:
    cached = _VIEW_CACHE.get(index)
    if cached is not None and cached.signature == _signature(index):
        return cached
    fresh = _IndexView(index)
    _VIEW_CACHE[index] = fresh
    return fresh


def clear_retrieval_cache() -> None:
    """Drops all cached BM25 models."""
    _VIEW_CACHE.clear()


# ---------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------


def _norm_code(value: Any) -> str | None:
    if isinstance(value, Mapping):
        for key in ("code", "class", "label", "candidate", "name"):
            if value.get(key) is not None:
                return _norm_code(value[key])
        return None
    if value is None or isinstance(value, bool):
        return None
    return _CODE_ALIASES.get(str(value).strip().upper())


def top_candidates(case: Mapping[str, Any]) -> tuple[list[str], float | None]:
    """Returns up to two candidate codes and the top margin from the classifier block."""
    dc = case.get("disease_candidates")
    if not isinstance(dc, Mapping):
        return [], None
    reasons = dc.get("review_reasons") or []
    if isinstance(reasons, list) and "CLASSIFIER_NOT_PROVIDED" in reasons:
        return [], None
    codes: list[str] = []

    def _add(value: Any) -> None:
        code = _norm_code(value)
        if code and code not in codes:
            codes.append(code)

    _add(dc.get("top_candidate"))
    ranking = dc.get("candidate_ranking")
    if isinstance(ranking, (list, tuple)):
        for item in ranking:
            _add(item)
    scores = dc.get("class_scores")
    if isinstance(scores, Mapping):
        ordered = sorted(
            ((k, v) for k, v in scores.items() if isinstance(v, (int, float)) and not isinstance(v, bool)),
            key=lambda kv: -float(kv[1]),
        )
        for key, _ in ordered:
            _add(key)
    margin = dc.get("top_margin")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(float(margin)):
        margin = None
    return codes[:2], (float(margin) if margin is not None else None)


def _sex_of(case: Mapping[str, Any]) -> str | None:
    raw = case.get("sex")
    if raw is None and isinstance(case.get("demographics"), Mapping):
        raw = case["demographics"].get("sex")
    text = str(raw or "").strip().lower()
    if text in ("m", "male", "man"):
        return "male"
    if text in ("f", "female", "woman"):
        return "female"
    return None


def abnormal_findings(case: Mapping[str, Any], cfg: RetrievalConfig) -> list[str]:
    """Returns finding keys (see FINDING_KEYS) for abnormal measurements. No values are returned."""
    th = {**DEFAULT_THRESHOLDS, **cfg.thresholds}
    keys: list[str] = []
    case_d = dict(case)
    lv_ef = _metric_value(case_d, "lv_ef_pct")
    lv_edvi = _metric_value(case_d, "lv_edvi_ml_m2")
    mass_i = _metric_value(case_d, "lv_mass_index_g_m2")
    rv_ef = _metric_value(case_d, "rv_ef_pct")
    rv_edvi = _metric_value(case_d, "rv_edvi_ml_m2")
    rv_lv = _metric_value(case_d, "rv_lv_ed_ratio")
    sex = _sex_of(case)
    edvi_upper = th["lv_edvi_upper_female"] if sex == "female" else th["lv_edvi_upper_male"]
    if lv_ef is not None and lv_ef < th["lvef_low_pct"]:
        keys.append("lv_ef_low")
    if lv_edvi is not None and lv_edvi > edvi_upper:
        keys.append("lv_dilated")
    if mass_i is not None and mass_i > th["lv_mass_index_high_g_m2"]:
        keys.append("lv_mass_high")
    if (rv_edvi is not None and rv_edvi > th["rv_edvi_high_ml_m2"]) or (
        rv_lv is not None and rv_lv > th["rv_lv_ed_ratio_high"]
    ):
        keys.append("rv_dilated")
    if rv_ef is not None and rv_ef < th["rvef_low_pct"]:
        keys.append("rv_ef_low")
    return keys


def build_queries(case: Mapping[str, Any], cfg: RetrievalConfig | None = None) -> list[tuple[str, str]]:
    """Returns (query_text, tag) pairs. The first is the baseline measurement query.

    Tags: 'baseline', 'cand1:<CODE>', 'cand2:<CODE>', 'finding:<key>', 'pair:<A>|<B>'.
    Template queries are fixed text. The case only picks which templates run.
    """
    cfg = cfg or RetrievalConfig()
    queries: list[tuple[str, str]] = [(build_query_from_case(dict(case)), "baseline")]
    if not cfg.multi_query:
        return queries
    tpl = _templates(cfg)
    seen = {queries[0][0]}

    def _add(text: str, tag: str) -> None:
        if text not in seen:
            seen.add(text)
            queries.append((text, tag))

    codes, margin = top_candidates(case)
    for pos, code in enumerate(codes):
        for text in tpl["candidate"].get(code, []):
            _add(str(text), f"cand{pos + 1}:{code}")
    for key in abnormal_findings(case, cfg):
        for text in tpl["finding"].get(key, []):
            _add(str(text), f"finding:{key}")
    small = cfg.thresholds.get("small_margin", DEFAULT_THRESHOLDS["small_margin"])
    if len(codes) == 2 and margin is not None and margin < small:
        a, b = codes
        pair = tpl["pair"].get(f"{a}|{b}") or tpl["pair"].get(f"{b}|{a}") or []
        for text in pair:
            _add(str(text), f"pair:{a}|{b}")
    return queries


def query_weight(tag: str, cfg: RetrievalConfig) -> float:
    """Returns the RRF weight for a query tag."""
    kind = tag.split(":", 1)[0]
    return float(cfg.weights.get(kind, 1.0))


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------

_RERANKER_CACHE: dict[tuple[str, str], Reranker | None] = {}


def load_reranker(model_name: str, device: str = "cpu") -> Reranker | None:
    """Loads a cross-encoder lazily. Returns None (with a warning) when it is unavailable."""
    key = (model_name, device)
    if key in _RERANKER_CACHE:
        return _RERANKER_CACHE[key]
    scorer: Reranker | None
    try:
        from sentence_transformers import CrossEncoder  # lazy import

        model = CrossEncoder(model_name, device=device)

        def scorer(query: str, texts: Sequence[str]) -> list[float]:
            return [float(x) for x in model.predict([(query, t) for t in texts])]

    except Exception as exc:  # noqa: BLE001 - any load failure falls back silently
        logger.warning("Reranker %s unavailable (%s); continuing without reranking", model_name, type(exc).__name__)
        scorer = None
    _RERANKER_CACHE[key] = scorer
    return scorer


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def _excluded_ids(view: _IndexView, cfg: RetrievalConfig) -> set[str]:
    drop: set[str] = set()
    excl = set(cfg.exclude_docs)
    if excl:
        drop.update(p.passage_id for p in view.passages if p.doc_id in excl)
    if cfg.drop_abbreviation_passages:
        drop.update(view.abbreviation_ids)
    return drop


def _dense_ranking(index: VectorIndex, query: str, drop: set[str]) -> list[RetrievedPassage]:
    n = index.count()
    if n == 0:
        return []
    return [p for p in index.query(query, top_k=n) if p.passage_id not in drop]


def _bm25_ranking(view: _IndexView, query: str, drop: set[str]) -> list[tuple[str, float]]:
    scores = view.bm25.scores(query)
    pairs = [(pid, s) for pid, s in zip(view.ids, scores) if s > 0.0 and pid not in drop]
    pairs.sort(key=lambda kv: (-kv[1], kv[0]))
    return pairs


def _as_retrieved(p: Any, score: float) -> RetrievedPassage:
    return RetrievedPassage(
        passage_id=p.passage_id,
        doc_id=p.doc_id,
        source_file=p.source_file,
        page=p.page,
        heading=p.heading,
        text=p.text,
        score=float(score),
    )


def _rank_lists(
    index: VectorIndex,
    view: _IndexView,
    query: str,
    cfg: RetrievalConfig,
    drop: set[str],
    mode: str,
) -> tuple[list[list[str]], dict[str, RetrievedPassage]]:
    """Returns the ranked id lists for one query and a lookup of dense passages."""
    lookup: dict[str, RetrievedPassage] = {}
    lists: list[list[str]] = []
    if mode in ("dense", "hybrid"):
        dense = _dense_ranking(index, query, drop)[: cfg.per_query_k]
        lookup.update({p.passage_id: p for p in dense})
        lists.append([p.passage_id for p in dense])
    if mode in ("bm25", "hybrid"):
        bm = _bm25_ranking(view, query, drop)[: cfg.per_query_k]
        lists.append([pid for pid, _ in bm])
    return lists, lookup


def retrieve_query(
    query: str,
    index: VectorIndex,
    cfg: RetrievalConfig | None = None,
    *,
    mode: str | None = None,
    top_k: int | None = None,
    reranker: Reranker | None = None,
) -> list[RetrievedPassage]:
    """Retrieves for one free-text query (used for gold questions).

    mode is 'dense', 'bm25' or 'hybrid'; default follows cfg.hybrid_bm25. Filters from cfg apply.
    """
    cfg = cfg or RetrievalConfig()
    chosen = mode or ("hybrid" if cfg.hybrid_bm25 else "dense")
    if chosen not in ("dense", "bm25", "hybrid"):
        raise ValueError(f"Unknown mode {chosen!r}")
    k = int(top_k if top_k is not None else cfg.top_k)
    result, _ = _retrieve([(query, "baseline")], query, index, cfg, chosen, k, reranker)
    return result


def _retrieve(
    queries: Sequence[tuple[str, str]],
    rerank_query: str,
    index: VectorIndex,
    cfg: RetrievalConfig,
    mode: str,
    top_k: int,
    reranker: Reranker | None,
) -> tuple[list[RetrievedPassage], bool]:
    if index.count() == 0 or top_k <= 0:
        return [], False
    view = _view(index)
    drop = _excluded_ids(view, cfg)
    by_id = {p.passage_id: p for p in view.passages}
    all_lists: list[list[str]] = []
    weights: list[float] = []
    dense_scores: dict[str, float] = {}
    for text, tag in queries:
        lists, lookup = _rank_lists(index, view, text, cfg, drop, mode)
        for p in lookup.values():
            dense_scores[p.passage_id] = max(dense_scores.get(p.passage_id, -1.0), p.score)
        for lst in lists:
            all_lists.append(lst)
            weights.append(query_weight(tag, cfg))

    single_dense = mode == "dense" and len(queries) == 1
    if single_dense:
        fused = [(pid, dense_scores.get(pid, 0.0)) for pid in all_lists[0]]
    else:
        fused = rrf_fuse(all_lists, weights=weights, rrf_k=cfg.rrf_k)

    reranked = False
    if cfg.rerank:
        pool = fused[: max(cfg.rerank_pool, top_k)]
        scorer = reranker if reranker is not None else load_reranker(cfg.rerank_model, cfg.rerank_device)
        if scorer is not None and pool:
            try:
                scores = list(scorer(rerank_query, [by_id[pid].text for pid, _ in pool]))
                if len(scores) != len(pool):
                    raise ValueError("reranker returned a wrong number of scores")
                order = sorted(range(len(pool)), key=lambda i: (-float(scores[i]), pool[i][0]))
                fused = [(pool[i][0], float(scores[i])) for i in order]
                reranked = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Reranking failed (%s); using fused order", type(exc).__name__)
    return [_as_retrieved(by_id[pid], score) for pid, score in fused[:top_k]], reranked


def retrieve_multi(
    queries: Sequence[tuple[str, str, str]],
    index: VectorIndex,
    cfg: RetrievalConfig | None = None,
    *,
    top_k: int | None = None,
) -> tuple[list[RetrievedPassage], dict[str, Any]]:
    """Fuses ready-made queries by RRF. Each query is (text, tag, mode). mode is 'dense' or 'hybrid'.

    Filters and weights come from cfg (the tag prefix picks the weight). The trace holds tags and passage ids only, no query text.
    """
    cfg = cfg or RetrievalConfig()
    k = int(top_k if top_k is not None else cfg.top_k)
    if index.count() == 0 or k <= 0 or not queries:
        return [], {"tags": [t for _, t, _ in queries], "passage_ids": []}
    view = _view(index)
    drop = _excluded_ids(view, cfg)
    by_id = {p.passage_id: p for p in view.passages}
    all_lists: list[list[str]] = []
    weights: list[float] = []
    for text, tag, mode in queries:
        if mode not in ("dense", "hybrid"):
            raise ValueError(f"Unknown mode {mode!r}")
        lists, _ = _rank_lists(index, view, text, cfg, drop, mode)
        for lst in lists:
            all_lists.append(lst)
            weights.append(query_weight(tag, cfg))
    fused = rrf_fuse(all_lists, weights=weights, rrf_k=cfg.rrf_k)
    passages = [_as_retrieved(by_id[pid], score) for pid, score in fused[:k]]
    return passages, {"tags": [t for _, t, _ in queries], "passage_ids": [p.passage_id for p in passages]}


def retrieve_for_case(
    case: Mapping[str, Any],
    index: VectorIndex,
    cfg: RetrievalConfig | None = None,
    *,
    reranker: Reranker | None = None,
) -> tuple[list[RetrievedPassage], dict[str, Any]]:
    """Retrieves guideline passages for one case. Returns (passages, trace).

    The trace holds the queries (fixed text), tags, strategy flags and whether reranking ran.
    It holds no case value and no case id.
    """
    cfg = cfg or RetrievalConfig()
    queries = build_queries(case, cfg)
    mode = "hybrid" if cfg.hybrid_bm25 else "dense"
    passages, reranked = _retrieve(queries, queries[0][0], index, cfg, mode, cfg.top_k, reranker)
    trace = {
        "queries": [{"text": text, "tag": tag} for text, tag in queries],
        "strategy": {
            "multi_query": cfg.multi_query,
            "hybrid_bm25": cfg.hybrid_bm25,
            "rerank": cfg.rerank,
            "drop_abbreviation_passages": cfg.drop_abbreviation_passages,
            "exclude_docs": list(cfg.exclude_docs),
            "top_k": cfg.top_k,
            "per_query_k": cfg.per_query_k,
            "rrf_k": cfg.rrf_k,
        },
        "reranked": reranked,
        "passage_ids": [p.passage_id for p in passages],
    }
    return passages, trace
