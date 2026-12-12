# Module 5 adapter

`cmr.module5.generate(module5_input) -> dict` writes the conclusion and advice draft (report section 4.1).
It follows the `module5_input` schema "1", revision 6 (2026-12-03). The Interface section below records the spec.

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
hybrid gave 17 of 17 valid drafts in two consecutive full runs.
The gain came from the prompt, not from looser checks: the case requirements now ask the model to describe
guideline thresholds in words, to copy the unit of each metric, and not to use generic disease words.
The checks and the team rules did not change. Use `retrieval="dense"` to get the old single-query mode.

## Interface

Report layout (SCMR 2022): 1 exam information, 2 method, 3 findings (3.1 LV, 3.2 RV, 3.3 AHA 17 segments),
4 conclusion (4.1 module 5 text, 4.2 system summary), 5 disclaimer and sign-off.
The report program makes all numbers and all high or low marks. Module 5 writes only the text of 4.1.

Caller rules:
- The caller invokes `generate` only when `module5_input["assessable"]` is true. Otherwise the report uses only 4.2.
- An exception, an unknown `status`, or a failed result gives the report with 4.2 only plus the line "diagnosis advice (module 5) not produced: {note}".
- The caller stores the result as `module5_output.json` and adds `disclaimer`, `schema_version`, `generated_at`.
- The caller treats `text` as untrusted and escapes it before it goes into HTML.

Input `module5_input` (schema_version "1"):
- `assessable` (bool), `not_assessable_reasons` (list of str).
- `blocked_keys` (list of metric keys), `blocked_reasons` (key to reason). Never quote a blocked metric. Write only "not assessed".
- `patient`: `age`, `sex`, `height_cm`, `weight_kg`, `bsa`, `indication`, `history`, `bp` ("sys/dia"), `hr`. Unfilled values are null.
- `metrics`: all metrics (max 18): `key`, `label`, `value`, `unit`, `ref_low`, `ref_high`, `status` (normal, high, low, na), `mark`, `ref_sex`, `source`.
  The only source of quoted numbers. `status` na means no reference range, so state the value only.
  Keys: `lv_edv`, `lv_edvi`, `lv_esv`, `lv_esvi`, `lv_sv`, `lv_svi`, `lvef`, `co`, `ci`, `myocardial_mass`, `mass_index`, `rv_edv`, `rv_edvi`, `rv_esv`, `rv_esvi`, `rv_sv`, `rv_svi`, `rvef`.
- `findings`: metrics with status high or low. `abnormal_findings`: list of `{code, label}` from 6 rules
  (`LV_DILATION`, `LV_SYS_DYSFUNCTION`, `RV_DILATION`, `RV_SYS_DYSFUNCTION`, `MYO_HYPERTROPHY`, `LOW_CARDIAC_OUTPUT`).
- `system_conclusion`: the text of 4.2. The text of 4.1 must not contradict it.
- `regional`: AHA 17 data or null. Wall thickness is described only; `thickness_verdict_enabled` is false.
- `research_candidate`: `label`, `decision_status`, `top_candidate`, `candidate_ranking`, `research_scores`, `score_semantics`, `note`.
  Say "research candidate" only. Never state a diagnosis.
- `limitations` (9 rules, all go into the system prompt), `retrieval_query` (empty when not assessable).
- No exam date, name, birth date or record number goes into the input.

Output: `{status: done|skipped|failed, note, text, citations, model}` (plus `prompt` here).
`text` is plain Chinese text, no Markdown, three parts: conclusion, suggested follow-up examinations, explanation (what the system did not assess).
A failure returns `text` null, empty `citations`, and a `note`.

System conclusion lines (report program, decided with the team 2026-12-04):
- LVEF is always listed. LVEDV, LVESV and LV mass are listed only when high or low. Index values are not listed.
- A line "system-flagged abnormal findings: A, B." appears only when findings exist.
- "RV metrics not assessed" never appears in the system conclusion. A blocked RV gives a line that the QC failed and the metrics are not interpreted.
- With the real model, the candidate line reads "needs doctor review (research candidate: X)", then the ranking line.
  `insufficient_data`, `out_of_scope` and a failed classification each have their own fixed wording.
- Indication and history are limited to 300 characters on the front end and the back end.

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
