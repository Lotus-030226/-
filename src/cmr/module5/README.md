# Module 5 adapter

`cmr.module5.generate(module5_input) -> dict` writes the conclusion and advice draft (report section 4.1).
It follows the team spec `module5_input` schema "1", revision 6 (2026-12-03).

## Use

```bash
uv run --extra rag python -m cmr.module5.cli <input.json> --arm D --index-dir data/rag/index [--retrieval dense|hybrid]
uv run --extra rag python scripts/run_module5_variants.py --arm D --index-dir data/rag/index [--retrieval dense|hybrid]
uv run --extra rag pytest -q --tb=short tests/cmr/module5
```

The real-model script needs the local oMLX server. It calls the model once or twice for each of the 17 variants (16 valid inputs, `age_17` is refused by design).

## Retrieval

- `dense`: one dense query with the team `retrieval_query`. Top 4 passages.
- `hybrid` (default): the team query (dense) plus English template queries (dense and BM25) from `queries.py`, fused by RRF.
  Top 4 passages.

Hybrid is the default since 2026-12-04. On the variants of 2026-12-04 (before the team answers, 17 valid inputs),
hybrid gave 17 of 17 valid drafts in two consecutive full runs (logs `outputs/logs/m5v6_hybrid_it2*.txt`).
The gain came from the prompt, not from looser checks: the case requirements now ask the model to describe
guideline thresholds in words, to copy the unit of each metric, and not to use generic disease words.
The checks and the team rules did not change. Use `retrieval="dense"` to get the old single-query mode.

## Deviations from the spec

1. The result has two extra keys: `prompt` (the full text sent to the model, spec section 4 suggests it) and
   `checks` (the result of each automatic check). The web page can ignore them.
2. The function never returns a text that fails a check. It retries once, then returns `failed`.
   The checks (11 rules, `check.py`) are stricter than spec section 9.
3. `patient.indication` or `patient.history` longer than 300 characters gives `failed` with a clear note.
   The text is not cut, because a cut text can change the meaning. The web page also limits these fields to 300 characters.
4. `patient.age` under 18 gives `failed`, although the web page already stops these inputs.
5. `patient.hr` and `patient.bp` must be present (spec revision 3), but a null value is still accepted.
   The prompt then writes 未提供.
6. Disease names: the new names with the code (正常（NOR）, 心肌梗塞（MINF） ...) and the old names (心肌梗塞後 ...)
   are both accepted in the input and in the checks.
7. The prompt adds rules to the spec section 6 draft: one sentence for the research candidate, fixed sentences
   for the items the system cannot measure and for blocked metrics, and no guideline threshold numbers in the text.
8. The model is a local oMLX model (spec section 8 says local only). A cloud arm or an arm with thinking on is refused. Exception (user decision 2026-12-06): the web app calls `generate(..., allow_cloud=True)` to accept a Gemini API arm, after the free-text scan and consent. The CLI default stays local only.
9. When `regional.qc_blocked` is true, the regional values do not go into the prompt.
10. The contradiction rule reads metric directions only from the metric lines of `system_conclusion`.
    The lines 系統標記之異常發現, 分割品質檢查, 疾病分類, 候選排序 and 檢查適應症 give no metric direction,
    because they name findings or states (for example 心輸出量偏低 can come from LVCI only).
    The finding rule and the metric status rule still check those facts.

## Inputs that the web page never sends

- LVEF blocked: module 4 sets `assessable` to false, so module 5 is not called. A unit test checks that
  module 5 does not crash and never quotes LVEF. The variant `blocked_lvef_only` left the real-run list.
- All metrics blocked (定量結果：無可用之定量結果。): `generate` returns `failed` before any model call.
