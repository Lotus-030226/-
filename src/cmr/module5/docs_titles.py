"""Lists the full titles of the 12 guideline documents in the RAG corpus."""
from __future__ import annotations

# Source: the first pages of the corpus PDFs (data/rag/corpus). The key is the doc_id of the index.
DOC_TITLES: dict[str, str] = {
    "acs_2023_esc": "2023 ESC Guidelines for the management of acute coronary syndromes",
    "aha_17_segment_2002": (
        "Standardized Myocardial Segmentation and Nomenclature for Tomographic Imaging of the Heart "
        "(AHA Scientific Statement, 2002)"
    ),
    "esc_cardiomyopathies_2023": "2023 ESC Guidelines for the management of cardiomyopathies",
    "hcm_2024_aha_acc": (
        "2024 AHA/ACC/AMSSM/HRS/PACES/SCMR Guideline for the Management of Hypertrophic Cardiomyopathy"
    ),
    "hf_2022_aha_acc_hfsa": "2022 AHA/ACC/HFSA Guideline for the Management of Heart Failure",
    "hf_universal_definition_2026": "Second Universal Definition of Heart Failure (2026)",
    "ph_2022_esc_ers": (
        "2022 ESC/ERS Guidelines for the diagnosis and treatment of pulmonary hypertension"
    ),
    "scmr_postprocessing_2020": (
        "Standardized image interpretation and post-processing in cardiovascular magnetic resonance: "
        "2020 update (SCMR)"
    ),
    "scmr_protocols_2020": "Standardized cardiovascular magnetic resonance imaging (CMR) protocols: 2020 update (SCMR)",
    "scmr_reference_values_2020": (
        "Reference ranges (normal values) for cardiovascular magnetic resonance (CMR) in adults and children: "
        "2020 update (SCMR)"
    ),
    "scmr_reporting_2022": (
        "Society for Cardiovascular Magnetic Resonance (SCMR) guidelines for reporting cardiovascular "
        "magnetic resonance examinations (2022)"
    ),
    "udmi4_mi_2018": "Fourth Universal Definition of Myocardial Infarction (2018)",
}


def full_title(doc_id: str) -> str:
    """Returns the full title of a guideline document. An unknown id returns the id itself."""
    return DOC_TITLES.get(str(doc_id), str(doc_id))
