"""Provides shared fixtures for the module 5 tests: no network, no oMLX, no real LLM, no .env."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import pytest

from cmr.rag.clients import LLMResponse
from cmr.rag.corpus import Passage
from cmr.rag.index import HashingEmbedder, VectorIndex
from cmr.rag.prompt import is_valid_deidentified_prompt, scan_prompt_text

FIXTURES = Path(__file__).parent / "fixtures"

GOOD_A = """結論
本次針對胸痛評估，系統量測的左心室射出分率 LVEF 為 60.0%（參考範圍 51–76%），在參考範圍內。左心室舒張末期容積 LVEDV 為 150.0 mL，也在參考範圍內。研究候選為正常（NOR）（非診斷）。
建議的後續檢查方向
依指引，胸痛評估可依臨床情況考慮其他檢查，並由醫師判斷 [1]。病史有高血壓，指引建議追蹤左心室質量 [2]。
說明（未評估項目與限制）
本系統只有短軸 cine 影像，沒有 LGE、T1／T2、灌流、血流資料，本系統未評估此項。本結果為研究用原型系統，非診斷，請醫師複核。"""

GOOD_B = """結論
針對胸痛評估，左心室射出分率 LVEF 為 35.0%（參考範圍 51–76%），偏低 [1]。系統標記的異常發現為左心室收縮功能下降。研究候選為擴張型心肌病變（DCM）（非診斷）。
建議的後續檢查方向
若研究候選為擴張型心肌病變（DCM），建議說明左心室容積與 LVEF [2]。纖維化需要 LGE，本系統未評估此項。
說明（未評估項目與限制）
本系統只有短軸 cine 影像，沒有 LGE、T1／T2、灌流、血流資料。本結果為研究用原型系統，非診斷，請醫師複核。"""

GOOD_C = """結論
左心室射出分率 LVEF 為 60.0%（參考範圍 51–76%），在參考範圍內。右心室指標因品質檢查未通過，本次未評估。
建議的後續檢查方向
依指引，由醫師判斷是否需要追加檢查 [1]。
說明（未評估項目與限制）
RVEF 等右心室指標未評估。本系統沒有 LGE 影像，本系統未評估此項。本結果非診斷，請醫師複核。"""


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def fixture_input():
    """Returns a deep copy of a fixture by file name."""
    return lambda name: deepcopy(load_fixture(name))


class FakeClient:
    """Stands in for the oMLX client. It checks the sealed prompt like the real client does before it sends."""

    provider = "omlx"

    def __init__(self, replies: list[str] | str, *, finish_reason: str | None = "stop", error: Exception | None = None):
        self.replies = [replies] if isinstance(replies, str) else list(replies)
        self.finish_reason = finish_reason
        self.error = error
        self.prompts: list[Any] = []
        self.closed = False

    def generate(self, prompt: Any, *, model: str, temperature: float = 0.0, max_tokens: int = 1024) -> LLMResponse:
        assert is_valid_deidentified_prompt(prompt), "the client must get a sealed DeidentifiedPrompt"
        assert sum(scan_prompt_text(prompt.system_prompt, prompt.user_prompt).values()) == 0
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        text = self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)]
        return LLMResponse(
            text=text,
            model=model,
            provider="omlx",
            latency_s=0.01,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            finish_reason=self.finish_reason,
            status_code=200,
        )

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_client_cls():
    return FakeClient


@pytest.fixture
def make_factory():
    """Returns (factory, calls). The factory hands out the given client and records each call."""

    def build(client: Any):
        calls: list[tuple[dict, dict, dict]] = []

        def factory(arm_cfg: dict, providers: dict, defaults: dict) -> Any:
            calls.append((arm_cfg, providers, defaults))
            return client

        return factory, calls

    return build


PASSAGES = [
    ("p1", "esc_cardiomyopathies_2023", 12, "Imaging in cardiomyopathies", "LVEF below 40% is a threshold for severe systolic dysfunction."),
    ("p2", "hf_2022_aha_acc_hfsa", 33, "Evaluation", "Cardiac MRI can assess ventricular volumes and mass."),
    ("p3", "scmr_reporting_2022", 5, "Report content", "The report lists volumes, ejection fraction and mass."),
    ("p4", "scmr_reference_values_2020", 20, "Reference ranges", "Reference ranges depend on age and sex."),
    ("p5", "acs_2023_esc", 40, "Chest pain", "Imaging for chest pain depends on the clinical context."),
    ("p6", "hcm_2024_aha_acc", 50, "Wall thickness", "Maximal wall thickness is one of several criteria."),
]


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    """Provides a small offline index (hashing embedder, six passages) with the manifest that generate() reads."""
    path = tmp_path / "index"
    index = VectorIndex(path, embedder=HashingEmbedder())
    index.upsert_passages(
        [
            Passage(
                passage_id=f"{doc}_{pid}",
                doc_id=doc,
                source_file=f"{doc}.pdf",
                page=page,
                heading=heading,
                chunk_index=0,
                token_count=len(text.split()),
                text=text,
            )
            for pid, doc, page, heading, text in PASSAGES
        ]
    )
    (path / "index_manifest.json").write_text(
        json.dumps({"embedding_model": "hashing-offline", "embedding_revision": None, "n_passages": len(PASSAGES)}),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def arms_config(tmp_path: Path) -> Path:
    """Provides an arms config with four arms.

    - a local arm D
    - a cloud arm G
    - a local arm without RAG (B)
    - a fake local arm on a cloud place
    """
    text = """
defaults:
  temperature: 0.0
  max_tokens: 4096
  timeout_s: 600.0
  omlx_enable_thinking: false
providers:
  gemini: {base_url: "https://generativelanguage.googleapis.com/v1beta", api_key_env: GEMINI_API_KEY}
  omlx: {base_url_env: OMLX_BASE_URL, default_base_url: "http://127.0.0.1:8000/v1", api_key_env: OMLX_API_KEY}
arms:
  D: {provider: omlx, place: local_omlx, model: test-model-d, rag: true, temperature: 0.0}
  B: {provider: omlx, place: local_omlx, model: test-model-b, rag: false, temperature: 0.0}
  C: {provider: gemini, place: gemini_api, model: test-gemini, rag: true, temperature: 0.0}
  X: {provider: omlx, place: gemini_api, model: test-x, rag: true, temperature: 0.0}
"""
    path = tmp_path / "arms.yaml"
    path.write_text(text, encoding="utf-8")
    return path
