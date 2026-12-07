"""Renders the diagnose report as one self-contained HTML file (Traditional Chinese, no external requests)."""
from __future__ import annotations

import base64
from html import escape
from typing import Any

STATUS_TEXT = {
    "complete": ("完成：自動檢查未發現問題（仍需醫師審閱）", "ok"),
    "no_ai_draft": ("無 AI 草稿（其餘分析完成）", "info"),
    "needs_review": ("AI 草稿自動檢查發現問題，需人工複核", "warn"),
    "error": ("AI 草稿步驟失敗，其餘分析完成", "warn"),
    "not_reliable": ("結果不可靠，未產生疾病陳述", "bad"),
}
CLASS_ZH = {"NOR": "正常（NOR）", "MINF": "心肌梗塞（MINF）", "DCM": "擴張型心肌病變（DCM）", "HCM": "肥厚型心肌病變（HCM）", "RV": "右心室異常（RV）"}
REASON_ZH = {
    "QC_MEASUREMENT_FAIL": "測量品質檢查未通過",
    "QC_AHA_FAIL": "AHA 17 節段品質檢查未通過",
    "NO_ES_PHASE": "找不到收縮末期（ES）時相",
    "SERIES_CHECK_FAILED": "找不到可靠的短軸 cine 序列",
    "VOLUME_BUILD_FAILED": "無法組成完整的影像體積",
    "ORIENTATION_NOT_FOUND": "找不到合理的影像方向",
    "PHASE_CHOICE_FAILED": "無法選出 ED/ES 時相",
    "ARM_NONE": "使用者選擇不產生 AI 草稿（--arm none）",
    "INDEX_MISSING": "找不到指引檢索索引",
    "aha_orientation_unverified": "AHA 節段位置未經驗證（影像方向無法由檔頭確認），節段資料未送入 AI",
}
METRICS = [
    ("lv_edv_ml", "左心室舒張末期容積 LVEDV"), ("lv_esv_ml", "左心室收縮末期容積 LVESV"),
    ("lv_sv_ml", "左心室每搏量 LVSV"), ("lv_ef_pct", "左心室射出分率 LVEF"),
    ("lv_edvi_ml_m2", "LVEDV 體表面積指數"), ("lv_esvi_ml_m2", "LVESV 體表面積指數"),
    ("lv_mass_ed_g", "左心室心肌質量（ED）"), ("lv_mass_index_g_m2", "左心室心肌質量指數"),
    ("rv_edv_ml", "右心室舒張末期容積 RVEDV"), ("rv_esv_ml", "右心室收縮末期容積 RVESV"),
    ("rv_ef_pct", "右心室射出分率 RVEF"), ("rv_lv_ed_ratio", "RV/LV 舒張末期容積比"),
    ("ed_local_max_mm", "ED 局部最大室壁厚度"), ("wt_segment_median_pct", "室壁增厚率（節段中位數）"),
    ("bsa_m2", "體表面積 BSA（Mosteller）"),
]
UNIT_FIX = {"m2": "m²", "mL/m2": "mL/m²", "g/m2": "g/m²", "1": ""}
LEVEL_ZH = {"basal": "基底", "mid": "中段", "apical": "心尖", "apical_cap": "心尖帽"}

CSS = """
:root{--bg:#fff;--fg:#1f2933;--mut:#5b6773;--line:#d9dee3;--soft:#f4f6f8;--ok:#1b7f4d;--warn:#b26a00;--bad:#b3261e;--info:#245fa8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 20px 60px}h1{font-size:1.5rem;margin:0 0 6px}
h2{font-size:1.15rem;margin:34px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--line)}
table{border-collapse:collapse;width:100%;margin:8px 0}th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:3px 12px;border-radius:12px;color:#fff;font-weight:600}
.ok{background:var(--ok)}.warn{background:var(--warn)}.bad{background:var(--bad)}.info{background:var(--info)}
.box{border:1px solid var(--line);border-left:5px solid var(--warn);background:var(--soft);padding:10px 14px;margin:10px 0}
.box.bad{border-left-color:var(--bad)}.box.ok{border-left-color:var(--ok)}
.n-ok{background:#d8f0e2;border-radius:3px;padding:0 2px}.n-info{background:#e4e8ee;border-radius:3px;padding:0 2px}.n-unv{background:#ffe2a8;border-radius:3px;padding:0 2px}
.mut{color:var(--mut);font-size:.9rem}img{max-width:100%;height:auto;border:1px solid var(--line)}
.draft{border:2px dashed var(--warn);padding:10px 16px;margin:10px 0}.sign td{height:44px}
code{background:var(--soft);padding:1px 5px;border-radius:3px}
@media print{main{padding:0}h2{break-after:avoid}}
"""


def _e(x: Any) -> str:
    return escape("" if x is None else str(x))


def _num(v: Any, digits: int = 1) -> str:
    return "—" if v is None else f"{float(v):.{digits}f}"


def _img(figures: dict[str, bytes], key: str, alt: str) -> str:
    data = figures.get(key)
    if not data:
        return f'<p class="mut">（{_e(alt)}：無圖）</p>'
    return f'<img alt="{_e(alt)}" src="data:image/png;base64,{base64.b64encode(data).decode()}">'


def _marked(text: Any, marks: list[list[Any]] | None) -> str:
    """Escapes text and tints each checked number: green = matches its metric, amber = not checked."""
    text = "" if text is None else str(text)
    out, last = [], 0
    for start, end, state in sorted(marks or []):
        if start < last or end > len(text):
            continue
        cls, tip = {"ok": ("n-ok", "與所指的測量值相符"), "unverifiable": ("n-info", "節段數值未送入提示詞，無法核對")}.get(
            state, ("n-unv", "未核對的數字"))
        out.append(escape(text[last:start]))
        out.append(f'<span class="{cls}" title="{tip}">{escape(text[start:end])}</span>')
        last = end
    out.append(escape(text[last:]))
    return "".join(out)


def _reason(code: str) -> str:
    base = code.split(":")[0]
    zh = REASON_ZH.get(base, "")
    return f"<code>{_e(code)}</code> {_e(zh)}"


def render_report_html(report: dict[str, Any], figures: dict[str, bytes]) -> str:
    """Returns the full HTML text of one report."""
    status = report.get("status", "not_reliable")
    label, cls = STATUS_TEXT.get(status, (status, "info"))
    v = report.get("versions") or {}
    parts: list[str] = []
    a = parts.append
    a(f"<h1>心臟 MRI 研究報告草稿</h1><p>案例代號：<code>{_e(report.get('case_id'))}</code>　"
      f"<span class=\"badge {cls}\">{_e(label)}</span></p>")
    a(f"<p class=\"mut\">軟體版本：cmr {_e(v.get('cmr'))}、Python {_e(v.get('python'))}、numpy {_e(v.get('numpy'))}、"
      f"torch {_e(v.get('torch'))}；AI 設定：{_e(report.get('arm'))}；輸入類型：{_e(report.get('input_kind'))}</p>")
    a('<div class="box"><b>研究用途，非臨床診斷。</b>' + _e(report.get("disclaimer")) + "</div>")

    # QC
    a("<h2>1. 品質檢查與警告</h2>")
    qc = report.get("qc") or {}
    meta = report.get("metadata") or {}
    if report.get("reasons"):
        a('<div class="box bad"><b>原因</b><ul>' + "".join(f"<li>{_reason(r)}</li>" for r in report["reasons"]) + "</ul></div>")
    if report.get("error_detail"):
        a(f"<p class=\"mut\">錯誤訊息：{_e(report['error_detail'])}</p>")
    if qc:
        a("<table><tr><th>項目</th><th>狀態</th></tr>"
          f"<tr><td>測量品質</td><td>{_e(qc.get('measurement_status'))}</td></tr>"
          f"<tr><td>AHA 17 品質</td><td>{_e(qc.get('aha_status'))}</td></tr>"
          f"<tr><td>AHA 方向驗證</td><td>{_e(qc.get('aha_orientation', 'header 已確認'))}</td></tr></table>")
    pc = meta.get("phase_choice")
    if pc:
        a(f"<p>ED/ES 時相：ED = 第 {_e(meta.get('ed_frame'))} 時相，ES = 第 {_e(meta.get('es_frame'))} 時相"
          f"（來源 {_e(pc.get('source'))}，可靠 {'是' if pc.get('reliable') else '否'}，"
          f"ES/ED 容積比 {_num(pc.get('es_ed_lv_volume_ratio'), 2)}，原因 {_e(pc.get('reason'))}）。</p>")
    elif meta.get("ed_frame") is not None:
        a(f"<p>ED/ES 時相：ED = 第 {_e(meta.get('ed_frame'))} 時相，ES = 第 {_e(meta.get('es_frame'))} 時相（資料集提供）。</p>")
    warns = meta.get("warnings") or []
    if warns:
        a("<p>警告：</p><ul>" + "".join(f"<li><code>{_e(w)}</code></li>" for w in warns) + "</ul>")

    if status == "not_reliable" and not report.get("clinical_metrics"):
        a("<p>因無法取得可靠的影像序列，本報告不含測量值。</p>")
    else:
        cm = report.get("clinical_metrics") or {}
        a("<h2>2. 主要指標</h2><table><tr><th>指標</th><th>數值</th><th>單位</th><th>狀態</th></tr>")
        for key, zh in METRICS:
            m = cm.get(key) or {}
            unit = UNIT_FIX.get(m.get("unit"), m.get("unit"))
            note = _e(m.get("status")) + (f"（{_e(m.get('reason'))}）" if m.get("reason") else "")
            a(f"<tr><td>{_e(zh)}</td><td class=\"num\">{_num(m.get('value'))}</td><td>{_e(unit)}</td><td>{note}</td></tr>")
        a("</table><p class=\"mut\">空白（—）代表無法測量，不是 0。身高 "
          f"{_num(meta.get('height_cm'), 0)} cm、體重 {_num(meta.get('weight_kg'), 0)} kg。"
          "容積狀態 warn 通常代表短軸覆蓋不完整。</p>")

        a("<h2>3. AHA 17 節段</h2>")
        if report.get("aha_orientation_unverified"):
            a('<div class="box bad"><b>節段位置未驗證</b>：影像方向無法由檔頭確認，節段名稱（前、間隔、側壁等）可能左右或上下顛倒，'
              "請勿據此判斷冠狀動脈供血區。AI 草稿未使用節段資料。</div>")
        a(_img(figures, "aha17", "AHA 17 節段牛眼圖（ED 厚度）"))
        a("<table><tr><th>#</th><th>節段</th><th>層面</th><th>ED 厚度中位數 (mm)</th><th>ES 厚度中位數 (mm)</th>"
          "<th>增厚率 (%)</th><th>狀態</th></tr>")
        for r in report.get("aha17") or []:
            if r.get("segment_id") == 17:
                a("<tr><td>17</td><td>apical_cap</td><td>心尖帽</td><td colspan=\"3\">短軸 cine 無法取得</td><td>unavailable</td></tr>")
                continue
            a(f"<tr><td>{_e(r.get('segment_id'))}</td><td>{_e(r.get('segment_name'))}</td>"
              f"<td>{_e(LEVEL_ZH.get(r.get('level'), r.get('level')))}</td>"
              f"<td class=\"num\">{_num(r.get('thickness_ED_median_mm'))}</td>"
              f"<td class=\"num\">{_num(r.get('thickness_ES_median_mm'))}</td>"
              f"<td class=\"num\">{_num(r.get('wall_thickening_pct'))}</td><td>{_e(r.get('status'))}</td></tr>")
        a("</table>")
        a("<h2>4. ED / ES 分割疊圖</h2>" + _img(figures, "mask_overlay", "ED 與 ES 分割疊圖")
          + '<p class="mut">藍 = 右心室，橘 = 心肌，紅 = 左心室腔。</p>')
        if figures.get("volume_curve") or figures.get("montage_ed_es"):
            a("<h2>心室容積曲線與分割檢查圖</h2>")
            if status == "not_reliable":
                a('<div class="box bad"><b>品質檢查未通過，圖僅供檢查分割。</b></div>')
            a(_img(figures, "volume_curve", "左心室與右心室容積隨心動週期時相變化的曲線，標示 ED 與 ES 時相"))
            a(_img(figures, "montage_ed_es", "ED 與 ES 所有短軸切片的分割輪廓疊圖"))
            a('<p class="mut">容積曲線來自自動分割，未經驗證；輪廓疊圖供檢查分割品質。</p>')

    a("<h2>5. 疾病候選（研究用，非診斷）</h2>")
    dc = report.get("disease_candidates") or {}
    if status == "not_reliable" or dc.get("decision_status") == "withheld":
        a('<p>品質門檻未通過，不提供疾病候選。</p>')
    else:
        a(f"<p>判定狀態：<code>{_e(dc.get('decision_status'))}</code>；最高候選："
          f"<b>{_e(dc.get('top_candidate') or '—')}</b> {_e(CLASS_ZH.get(dc.get('top_candidate') or '', ''))}；"
          f"第一與第二名機率差：{_num(dc.get('top_margin'), 3)}</p>")
        scores = dc.get("class_scores") or {}
        if scores:
            a("<table><tr><th>候選</th><th>名稱</th><th>機率</th></tr>")
            for k, sc in sorted(scores.items(), key=lambda kv: -(kv[1] or 0)):
                a(f"<tr><td>{_e(k)}</td><td>{_e(CLASS_ZH.get(k, ''))}</td><td class=\"num\">{_num(None if sc is None else sc * 100, 1)}%</td></tr>")
            a("</table>")
        if dc.get("review_reasons"):
            a("<p>需複核原因：" + "、".join(f"<code>{_e(x)}</code>" for x in dc["review_reasons"]) + "</p>")

    a("<h2>6. AI 草稿（語言模型自動產生）</h2>")
    ai = report.get("ai_draft") or {}
    if ai.get("status") in ("skipped", "error", None):
        why = ai.get("reason") or ai.get("error") or ""
        a(f'<p>未產生 AI 草稿。{_reason(why) if why else ""}</p>')
    else:
        a(f'<div class="box"><b>AI 草稿：以下由語言模型自動產生（{_e(ai.get("model"))}），尚未經醫師確認。</b></div>')
        if ai.get("input_level_note") == "NO_CLASSIFIER_OUTPUT":
            a('<p class="mut">沒有分類器輸出，提示詞只含測量值（measurements_only）。</p>')
        if ai["status"] == "needs_review":
            a('<div class="box bad"><b>需人工複核</b>：此草稿未通過驗證，請見第 7 節。</div>')
        a('<div class="draft">')
        data = ai.get("parsed") or {}
        marks = ((ai.get("validation") or {}).get("numbers") or {}).get("marks") or {}
        titles = {p["passage_id"]: p.get("heading", "") for p in (report.get("retrieval") or {}).get("passages", [])}
        a('<p class="mut">數字底色：<span class="n-ok">綠 = 與所指的測量值相符</span>　'
          '<span class="n-unv">琥珀 = 未核對的數字</span></p>')
        for i, c in enumerate(data.get("candidates") or [], 1):
            if not isinstance(c, dict):
                a(f"<h3>候選 {i}（格式不符，原文）</h3><p>{_e(c)}</p>")
                continue
            w = f"candidates[{i - 1}]"
            a(f"<h3>候選 {i}：{_e(c.get('name'))} {_e(CLASS_ZH.get(c.get('name'), ''))}</h3>"
              f"<p>{_marked(c.get('rationale'), marks.get(w + '.rationale'))}</p>")
            ev = c.get("case_evidence")
            if isinstance(ev, list) and ev:
                a("<p>病例證據：</p><ul>" + "".join(
                    f"<li>{_marked(x, marks.get(f'{w}.case_evidence[{j}]'))}</li>" for j, x in enumerate(ev)) + "</ul>")
            cites = c.get("citations")
            if isinstance(cites, list) and cites:
                a("<p>參考指引段落（一般背景，未確認與本病人相關）：</p><ul>" + "".join(
                    f"<li><code>{_e(x)}</code> {_e(titles.get(x, '') if isinstance(x, str) else '')}</li>" for x in cites) + "</ul>")
        for key, title in (("suggested_followups", "建議追蹤"), ("caveats", "限制")):
            items = data.get(key)
            if isinstance(items, list) and items:
                a(f"<h3>{title}</h3><ul>" + "".join(
                    f"<li>{_marked(x, marks.get(f'{key}[{j}]'))}</li>" for j, x in enumerate(items)) + "</ul>")
        a("</div>")
    ret = report.get("retrieval") or {}
    if ret.get("passages"):
        a("<h3>檢索到的指引段落</h3><p class=\"mut\">一般指引背景，非本病人的證據。</p><table><tr><th>段落代號</th><th>文件</th><th>頁</th><th>標題</th><th>相似度</th></tr>")
        for p in ret["passages"]:
            a(f"<tr><td><code>{_e(p['passage_id'])}</code></td><td>{_e(p['doc_id'])}</td><td>{_e(p['page'])}</td>"
              f"<td>{_e(p['heading'])}</td><td class=\"num\">{_num(p['score'], 3)}</td></tr>")
        a("</table>")
    elif ret:
        why = "沒有相似度達門檻的段落，AI 草稿未使用指引依據" if ret.get("note") else (ret.get("reason") or ret.get("status"))
        a(f"<p class=\"mut\">未檢索指引段落（{_e(why)}）。</p>")

    a("<h2>7. 驗證結果</h2>")
    val = ai.get("validation")
    if not val:
        a("<p>無 AI 草稿，不需驗證。</p>")
    else:
        a(f"<p>結果：<span class=\"badge {'ok' if val['status'] == 'ok' else 'warn'}\">"
          f"{'自動檢查未發現問題（仍需醫師審閱）' if val['status'] == 'ok' else '需人工複核'}</span>；"
          f"數字 {_e((val.get('numbers') or {}).get('total_numbers'))} 個，不符 {_e((val.get('numbers') or {}).get('unsupported_numbers'))} 個；"
          f"引用 {_e((val.get('citations') or {}).get('total_citations'))} 筆，無效 {_e((val.get('citations') or {}).get('invalid_citations'))} 筆。</p>")
        if val.get("issues"):
            a("<table><tr><th>問題</th><th>等級</th><th>說明</th></tr>" + "".join(
                f"<tr><td><code>{_e(i['code'])}</code></td><td>{'提示' if i.get('severity') == 'info' else '需複核'}</td>"
                f"<td>{_e(i['detail'])}</td></tr>" for i in val["issues"]) + "</table>")
            a('<p class="mut">模型原始回覆只保存在 report.json。</p>')

    a("<h2>8. 限制與免責聲明</h2><ul>" + "".join(f"<li>{_e(x)}</li>" for x in report.get("limits") or []) + "</ul>"
      f"<p>{_e(report.get('disclaimer'))}</p>")
    a("<h2>9. 醫師簽核（手寫填寫）</h2><table class=\"sign\">"
      "<tr><th style=\"width:25%\">醫師姓名</th><td></td></tr>"
      "<tr><th>決定</th><td>☐ 同意　☐ 修改後同意　☐ 退回</td></tr>"
      "<tr><th>備註</th><td></td></tr><tr><th>簽名與日期</th><td></td></tr></table>")
    return ("<!doctype html><html lang=\"zh-Hant\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>心臟 MRI 研究報告草稿</title><style>{CSS}</style></head><body><main>"
            + "\n".join(parts) + "</main></body></html>")
