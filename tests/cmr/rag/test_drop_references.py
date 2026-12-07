"""Tests bibliography passage filtering in the RAG corpus and index build."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmr.rag.corpus import build_corpus, is_reference_passage
from cmr.rag.index import HashingEmbedder, build_index

REFERENCE_TEXTS = [
    "left ventricular ejection fractions and congestive heart failure. N Engl J Med. 1991;325:293-302. "
    "12. Smith JA, Jones B, Lee C, et al. Prognostic value of late gadolinium enhancement. "
    "J Am Coll Cardiol. 2015;65:1234-1245. doi:10.1016/j.jacc.2015.01.001",
    "13. Kramer CM, Barkhausen J, Bucciarelli-Ducci C, et al. Standardized CMR protocols. "
    "J Cardiovasc Magn Reson. 2020;22:17. 14. McDonagh TA, Metra M, Adamo M, et al. 2021 ESC Guidelines. "
    "Eur Heart J. 2021;42:3599-3726. https://doi.org/10.1093/eurheartj/ehab368",
    "15. Ponikowski P, Voors AA, Anker SD, et al. Heart failure guidelines. Eur Heart J. 2016;37:2129-2200. "
    "16. Yancy CW, Jessup M, Bozkurt B, et al. ACC/AHA guideline. Circulation. 2013;128:e240-e327. "
    "17. Ommen SR, Mital S, Burke MA, et al. HCM guideline. JAMA. 2020;324:1234-1246.",
    "Marcus FI, McKenna WJ, Sherrill D, et al. Diagnosis of arrhythmogenic right ventricular cardiomyopathy. "
    "Circulation. 2010;121:1533-1541. Lancet. 2018;391:1234-1245. Am J Cardiol. 2012;109:55-61.",
]

DEFINITION_TEXTS = [
    "LV ejection fraction (LVEF): defined as the fraction or percentage (%) of blood that leaves the LV "
    "during systole (LVSV/LVEDV).",
    "In an adult, HCM is defined by an LV wall thickness >=15 mm in any myocardial segment.",
    "The 17-segment model provides a standard comparison: 35% of the myocardium comes from the base, "
    "30% from the mid-cavity, and 40% from the apex.",
]


@pytest.mark.parametrize("text", REFERENCE_TEXTS)
def test_reference_passages_detected(text: str) -> None:
    assert is_reference_passage(text, "Some Section")


@pytest.mark.parametrize("text", DEFINITION_TEXTS)
def test_definition_sentences_kept(text: str) -> None:
    assert not is_reference_passage(text, "Definitions")
    assert not is_reference_passage(text, None)


def test_long_definition_text_with_two_citations_kept() -> None:
    text = (
        "Normal values for LV mass index in adults were reported in 2015;12:3 by a registry. "
        "Ejection fraction below 40 percent is reduced (Circulation. 2013). "
    ) + ("The left ventricle is measured at end diastole in short axis slices covering the whole ventricle. " * 8)
    assert not is_reference_passage(text, "Normal values")


@pytest.mark.parametrize("heading", ["References", "REFERENCES", "bibliography", "7. References", "Reference List"])
def test_reference_heading_detected(heading: str) -> None:
    assert is_reference_passage("Plain text without citations.", heading)


def _write_corpus(corpus_dir: Path) -> None:
    corpus_dir.mkdir()
    body = "\n".join(
        [
            "1. Definitions",
            "LV ejection fraction (LVEF): defined as the fraction of blood that leaves the LV during systole. " * 2,
            "2. Wall Thickness",
            "In an adult, HCM is defined by an LV wall thickness >=15 mm in any myocardial segment. " * 2,
            "3. References",
            REFERENCE_TEXTS[0],
            REFERENCE_TEXTS[2],
        ]
    )
    (corpus_dir / "doc_a.txt").write_text(body, encoding="utf-8")
    (corpus_dir / "doc_b.txt").write_text("1. Findings\nSevere dilation of the right ventricle with reduced function.", encoding="utf-8")


def test_manifest_counts_and_stable_ids(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_corpus(corpus_dir)
    kwargs = dict(embedder=HashingEmbedder(dim=64), min_tokens=5, max_tokens=60, overlap_tokens=2, overwrite=True)

    with_drop = build_index(corpus_dir, tmp_path / "idx_drop", drop_references=True, **kwargs)
    no_drop = build_index(corpus_dir, tmp_path / "idx_keep", drop_references=False, **kwargs)

    manifest = json.loads((tmp_path / "idx_drop" / "index_manifest.json").read_text(encoding="utf-8"))
    dropped = manifest["n_reference_passages_dropped"]
    assert dropped["total"] >= 1
    assert dropped["per_doc"]["doc_a"] == dropped["total"]
    assert "doc_b" not in dropped["per_doc"]
    assert with_drop["n_passages"] + dropped["total"] == no_drop["n_passages"]
    assert no_drop["n_reference_passages_dropped"]["total"] == 0

    kept_ids = [p.passage_id for p in build_corpus(corpus_dir, min_tokens=5, max_tokens=60, overlap_tokens=2, drop_references=True)[0]]
    all_ids = [p.passage_id for p in build_corpus(corpus_dir, min_tokens=5, max_tokens=60, overlap_tokens=2, drop_references=False)[0]]
    assert set(kept_ids) < set(all_ids)
    assert kept_ids == [pid for pid in all_ids if pid in set(kept_ids)]


@pytest.mark.parametrize(
    "text",
    [
        "left ventricular ejection fractions and congestive heart failure. N Engl J Med. 1991;325:293-302.",
        "meta-analysis. J Am Coll Cardiol Img. 2016;9:1392-1402.",
        "wave of myocardial infarction. Circulation. 1971;43:428-436.",
    ],
)
def test_short_bibliography_tail_fragments_are_dropped(text: str) -> None:
    """Checks that one or two citations that fill most of a short passage count as a bibliography tail."""
    assert is_reference_passage(text, None)


def test_short_body_text_with_one_citation_is_kept() -> None:
    text = (
        "Ejection fraction is the stroke volume divided by the end-diastolic volume. Normal values depend on age, sex "
        "and the method used to trace the endocardial border, and papillary muscles should be handled consistently "
        "in every report that is compared over time (Circulation. 2008;117:2279)."
    )
    assert not is_reference_passage(text, None)
