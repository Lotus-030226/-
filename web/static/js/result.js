/* Result page: progress of the job (real step names, elapsed time), then the review view of report/report.json.
   Numbers and figures come from the pipeline files; the page only shows them. Report content written by the
   pipeline and module 5 stays in its language (Traditional Chinese). */
"use strict";

const CASE_ID = new URLSearchParams(location.search).get("case") || "";
const POLL_MS = 1500;
const FIG_ORDER = ["montage_ed_es", "mask_overlay", "volume_curve"];

let job = null;
let report = null;
let pollTimer = null;
let tickTimer = null;
let reviewed = false;
let pollErrors = 0;

const api = (name) => `/api/v1/cases/${encodeURIComponent(CASE_ID)}/${name}`;

/* ---- page states ------------------------------------------------------------ */
function showPageError(key, retry) {
  const box = $("#pageError");
  box.hidden = false;
  box.innerHTML = `<div class="errbox" role="alert">${icon("alert")}<div class="stack" style="gap:10px">
    <p>${esc(t(key, { time: fmtDateTime(new Date().toISOString()) }))}</p>
    <div class="actions">${retry ? `<button type="button" class="btn small" id="retryBtn">${icon("refresh")}<span>${esc(t("common.retry"))}</span></button>` : ""}
    <a class="btn small" href="/">${icon("plus")}<span>${esc(t("progress.new"))}</span></a></div></div></div>`;
  box.dataset.key = key;
  box.dataset.retry = retry ? "1" : "";
  if (retry) $("#retryBtn").addEventListener("click", () => { box.hidden = true; pollErrors = 0; poll(); });
}

function setFlow(step) {
  const f2 = $("#flow2"), f3 = $("#flow3");
  f2.classList.toggle("done", step === 3);
  if (step === 3) { f2.removeAttribute("aria-current"); f3.setAttribute("aria-current", "step"); }
  else { f3.removeAttribute("aria-current"); f2.setAttribute("aria-current", "step"); }
}

/* ---- progress ---------------------------------------------------------------- */
function elapsedSeconds() {
  if (!job) return 0;
  if (job.seconds !== null && job.seconds !== undefined && (job.status === "done" || job.status === "failed")) return job.seconds;
  const start = Date.parse(job.started_at || job.created_at);
  return Number.isNaN(start) ? 0 : (Date.now() - start) / 1000;
}

function renderTime() {
  if (!job) return;
  const ended = job.status === "done" || job.status === "failed";
  $("#progTime").textContent = t(ended ? "progress.total" : "progress.elapsed", { t: fmtDuration(elapsedSeconds()) });
  renderSlowNote();
}

/* Module 5 waits for the language model up to the deadline of the settings (default 300 s). After 30 s a note
   says that the model is slow and how long the page waits. */
const SLOW_AFTER_S = 30;
function renderSlowNote() {
  const el = $("#progNote");
  if (!el) return;
  const m5done = (job.steps || []).some((x) => x.step === "module5");
  const start = Date.parse(job.module5_started_at || "");
  const waited = Number.isNaN(start) ? 0 : (Date.now() - start) / 1000;
  const show = job.status === "running" && !m5done && waited >= SLOW_AFTER_S && job.deadline_s;
  el.hidden = !show;
  if (show) {
    el.textContent = t("progress.slow", { t: fmtDuration(waited), max: fmtDuration(job.deadline_s) });
  }
}

function stepStatusClass(st) {
  if (st === "ok" || st === "done" || st === "skipped" || st === "no_pdf") return "ok";
  if (st === "error" || st === "failed") return "error";
  return "ok";
}

function renderProgress() {
  const panel = $("#progressPanel");
  panel.hidden = false;
  const state = { queued: "progress.queued", running: "progress.running", done: "progress.done", failed: "progress.failed" }[job.status] || "progress.running";
  $("#progState").textContent = t(state);
  const pct = Math.round((job.progress || 0) * 100);
  const bar = $("#progBar");
  bar.setAttribute("aria-valuenow", String(pct));
  $("i", bar).style.width = pct + "%";
  const doneSteps = {};
  (job.steps || []).forEach((s) => { doneSteps[s.step] = s; });
  const expected = job.expected_steps || [];
  const runningIdx = job.status === "running" ? expected.findIndex((s) => !doneSteps[s]) : -1;
  const items = expected.map((name, i) => {
    const rec = doneSteps[name];
    let cls = "pending", ico = icon("pending"), right = t("ss.pending");
    if (rec) {
      cls = stepStatusClass(rec.status);
      ico = icon(cls === "error" ? "xcircle" : "check");
      const label = hasKey("ss." + rec.status) ? t("ss." + rec.status) : rec.status;
      right = `${label} · ${fmtNum(rec.seconds, 1)} s`;
    } else if (i === runningIdx) {
      cls = "running"; ico = icon("loader"); right = t("ss.running");
    } else if (job.status === "failed" || job.status === "done") {
      right = t("common.dash");
    }
    return `<li class="${cls}">${ico}<span>${esc(t("step." + name))}</span><span class="t num">${esc(right)}</span></li>`;
  });
  $("#stepList").innerHTML = items.join("");
  const box = $("#stepsBox");
  $("#stepsSum").textContent = t("progress.steps", { n: expected.length });
  if (job.status === "done" && !box.dataset.closedOnce) { box.open = false; box.dataset.closedOnce = "1"; }
  renderTime();
  const perr = $("#progError");
  if (job.status === "failed") {
    const msg = job.error === "INTERRUPTED" ? t("progress.interrupted") : t("progress.failed_msg", { code: job.error || "?" });
    perr.hidden = false;
    perr.innerHTML = `<div class="errbox" role="alert">${icon("alert")}<div class="stack" style="gap:10px"><p>${esc(msg)}</p>
      <div class="actions"><a class="btn small primary" href="/">${icon("plus")}<span>${esc(t("progress.new"))}</span></a></div></div></div>`;
  } else {
    perr.hidden = true;
  }
}

async function poll() {
  clearTimeout(pollTimer);
  try {
    job = await fetchJson(`/api/v1/cases/${encodeURIComponent(CASE_ID)}`);
    pollErrors = 0;
  } catch (e) {
    if (e.status === 404) { $("#progressPanel").hidden = true; showPageError("result.notfound", false); return; }
    pollErrors += 1;
    if (pollErrors >= 3) { showPageError("result.loaderr", true); return; }
    pollTimer = setTimeout(poll, POLL_MS * 2);
    return;
  }
  rememberCase(CASE_ID);
  $("#caseLine").textContent = t("result.case", { id: CASE_ID });
  renderProgress();
  if (job.status === "queued" || job.status === "running") {
    setFlow(2);
    pollTimer = setTimeout(poll, POLL_MS);
    return;
  }
  clearInterval(tickTimer);
  if (job.status === "done") {
    setFlow(3);
    await loadReport();
  }
}

/* ---- report view ---------------------------------------------------------------- */
async function loadReport() {
  if (!job.files || !job.files["report.json"]) {
    showPageError("result.loaderr", true);
    return;
  }
  try {
    report = await fetchJson(job.files["report.json"]);
  } catch (_) {
    showPageError("result.loaderr", true);
    return;
  }
  renderReport();
}

const dash = () => t("common.dash");
const kv = (pairs) => `<dl class="kv">${pairs.map(([k, v]) => `<dt>${esc(t(k))}</dt><dd>${v}</dd>`).join("")}</dl>`;
const txt = (v) => (v === null || v === undefined || v === "" ? esc(dash()) : esc(v));

function sexText(sex) {
  if (sex === "男") return t("f.sex_m");
  if (sex === "女") return t("f.sex_f");
  return dash();
}

function historyText(h) {
  if (!h) return dash();
  return h.split("、").map((x) => (hasKey("hist." + x) ? t("hist." + x) : x)).join(document.documentElement.lang === "en" ? ", " : "、");
}

function caseInfo(p) {
  const age = p.age !== null && p.age !== undefined ? t("common.years", { n: p.age }) : dash();
  const src = p.height_cm_source === "info_cfg" || p.weight_kg_source === "info_cfg" ? "hwsrc.info_cfg" : "hwsrc.manual";
  const hasHw = p.height_cm !== null && p.height_cm !== undefined;
  return `<section class="panel" aria-labelledby="h_case"><div class="panel-head"><h2 id="h_case">${esc(t("sec.case"))}</h2></div>
    ${kv([
      ["k.mrn", txt(p.id)], ["k.caseid", `<span class="num">${esc(CASE_ID.slice(0, 8))}</span>`],
      ["k.name", txt(p.name)], ["k.birthdate", txt(p.birthdate)],
      ["k.sexage", `${esc(sexText(p.sex))} / ${esc(age)}`],
      ["k.height", hasHw ? `<span class="num">${esc(fmtNum(p.height_cm, 1))}</span> cm` : esc(t("common.notgiven"))],
      ["k.weight", p.weight_kg != null ? `<span class="num">${esc(fmtNum(p.weight_kg, 1))}</span> kg` : esc(t("common.notgiven"))],
      ["k.bsa", p.bsa != null ? `<span class="num">${esc(fmtNum(p.bsa, 2))}</span> m²` : esc(dash())],
      ["k.hwsrc", hasHw ? esc(t(src)) : esc(dash())],
      ["k.bp", p.bp ? `<span class="num">${esc(p.bp)}</span> mmHg` : esc(dash())],
      ["k.hr", p.hr != null ? `<span class="num">${esc(fmtNum(p.hr, 0))}</span> bpm` : esc(dash())],
      ["k.indication", txt(p.indication)], ["k.history", esc(historyText(p.history))],
      ["k.examdate", txt(p.exam_date)],
    ])}</section>`;
}

function examInfo(ex) {
  ex = ex || {};
  return `<section class="panel" aria-labelledby="h_exam"><div class="panel-head"><h2 id="h_exam">${esc(t("sec.exam"))}</h2></div>
    ${kv([
      ["k.sequence", esc(t("v.sequence"))],
      ["k.slices", ex.slices != null ? `<span class="num">${esc(fmtNum(ex.slices, 0))}</span>` : esc(dash())],
      ["k.frames", ex.ed_frame != null ? esc(t("v.frames", { ed: ex.ed_frame, es: ex.es_frame ?? dash() })
        + (ex.frame_source ? " · " + t("fsrc." + ex.frame_source) : "")
        + (ex.frame_source === "user" && ex.auto_ed != null ? " · " + t("v.frames_auto", { ed: ex.auto_ed, es: ex.auto_es ?? dash() }) : ""))
        : esc(dash())],
      ["k.method", esc(t("v.method"))],
    ])}</section>`;
}

function statusList(r) {
  const items = [];
  const add = (cls, key, vars, note) => items.push(`<li class="${cls}">${icon(cls === "ok" ? "check" : cls === "bad" ? "xcircle" : "alert")}
    <span>${esc(t(key, vars))}${note ? `<span class="note">${esc(note)}</span>` : ""}</span></li>`);
  add("ok", "st.seg", null, r.regional && r.regional.segmentation_source_text);
  const qc = r.module3_qc || {};
  if (qc.status === "FAIL") add("bad", "st.metrics_fail", null, qc.messages);
  else if (qc.status === "WARN") add("warn", "st.metrics_warn", null, qc.messages);
  else add("ok", "st.metrics");
  const reg = r.regional;
  if (!reg || !(reg.rows || []).length) add("warn", "st.aha_none");
  else if ((reg.qc || {}).case_status && reg.qc.case_status !== "PASS") add("warn", "st.aha_warn");
  else add("ok", "st.aha");
  const cls = r.classification || {};
  if (cls.top_candidate) add("warn", "st.cls", null, (cls.review_reasons || []).join("\n"));
  else add("warn", "st.cls_none", null, (cls.review_reasons || []).join("\n"));
  const nfig = (r.figures || []).length;
  add(nfig ? "ok" : "warn", "st.figs", { n: nfig });
  add(job.pdf ? "ok" : "warn", job.pdf ? "st.report" : "st.report_nopdf", null, r.pdf_message);
  const m5 = r.module5_output || {};
  const m5key = { done: "st.m5_done", skipped: "st.m5_skipped", failed: "st.m5_failed" }[m5.status] || "st.m5_failed";
  add(m5.status === "done" ? "ok" : m5.status === "skipped" ? "warn" : "bad", m5key, null, m5.status === "done" ? "" : m5.note);
  const na = r.not_assessed || [];
  const naHtml = na.length ? `<details class="na" style="margin-top:10px"><summary>${esc(t("sec.na", { n: na.length }))}</summary>
    ${na.map((x) => `<p lang="zh-TW"><b>${esc(x.item)}</b> <span class="num">SCMR ${esc(x.scmr)}</span> · ${esc(x.text)}</p>`).join("")}</details>` : "";
  return `<section class="panel" aria-labelledby="h_status"><div class="panel-head"><h2 id="h_status">${esc(t("sec.status"))}</h2></div>
    <ul class="slist">${items.join("")}</ul>${naHtml}</section>`;
}

function reviewPanel() {
  const disabled = reviewed ? "" : ' aria-disabled="true" tabindex="-1"';
  const files = job.files || {};
  const link = (name, key, ico, dl) => files[name]
    ? `<a class="btn${name === "report.html" ? " primary" : ""}" href="${esc(files[name])}${dl ? "?download=1" : ""}"${name === "report.html" ? ' target="_blank" rel="noopener"' : ""}${disabled} data-gated>${icon(ico)}<span>${esc(t(key))}</span></a>`
    : "";
  return `<section class="panel" aria-labelledby="h_review"><div class="panel-head"><h2 id="h_review">${esc(t("sec.review"))}</h2></div>
    <label class="check"><input type="checkbox" id="reviewChk"${reviewed ? " checked" : ""} aria-describedby="reviewNote"><span>${esc(t("review.check"))}</span></label>
    <p class="hint" id="reviewNote">${esc(t("review.note"))} ${esc(t("review.hint"))}</p>
    <div class="actions" style="margin-top:12px">${link("report.html", "btn.report", "file", false)}${link("report.pdf", "btn.pdf", "download", true)}
      ${link("report.md", "btn.md", "download", true)}${link("report.json", "btn.json", "download", true)}</div>
    ${files["report.pdf"] ? "" : `<p class="hint">${esc(t("pdf.none"))}</p>`}</section>`;
}

function figure(key, main) {
  const src = (job.files || {})[key + ".png"];
  if (!src) return "";
  const name = t("img." + key);
  return `<figure class="${main ? "fig-main" : ""}"><button type="button" class="zoom" data-src="${esc(src)}" data-cap="${esc(name)}"
    aria-label="${esc(t("img.zoom", { name }))}"><img src="${esc(src)}" alt="${esc(name)}" loading="lazy"></button>
    <figcaption>${esc(name)}</figcaption></figure>`;
}

function imagesPanel() {
  const figs = FIG_ORDER.map((k, i) => figure(k, i === 0)).filter(Boolean);
  return `<section class="panel" aria-labelledby="h_img"><div class="panel-head"><h2 id="h_img">${esc(t("sec.images"))}</h2>
    <span class="aside">${esc(t("img.legend"))}</span></div>
    ${figs.length ? `<div class="figs">${figs.join("")}</div>` : `<p class="empty">${esc(t("img.none"))}</p>`}
    <p class="hint">${esc(t("img.note"))}</p></section>`;
}

/* A not assessable cell stays blank instead of a dash. */
function blankDash(v) {
  return v === null || v === undefined || v === "" || v === "—" || v === "N/A" ? "" : esc(v);
}

function statusPill(row) {
  if (row.qc_blocked) return `<span class="pill bad">${esc(t("status.blocked"))}</span>`;
  const st = row.status;
  if (st === "high" || st === "low") return `<span class="pill ${st}">${esc(t("status." + st))}</span>`;
  if (st === "normal") return `<span class="pill normal">${esc(t("status.normal"))}</span>`;
  return `<span class="pill">${esc(t("status.na"))}</span>`;
}

function metricTable(section, titleKey, r) {
  const rows = (r.metric_rows || []).filter((x) => x.section === section);
  const notes = ((r.missing_notes || {})[section] || []);
  const body = rows.length ? `<div class="tbl-wrap"><table class="data"><thead><tr><th scope="col">${esc(t("th.item"))}</th>
    <th scope="col" class="num">${esc(t("th.value"))}</th><th scope="col" class="num">${esc(t("th.ref"))}</th>
    <th scope="col">${esc(t("th.status"))}</th></tr></thead><tbody>${rows.map((x) => `<tr>
      <td>${esc(hasKey("m." + x.key) ? t("m." + x.key) : x.label)}${x.note ? `<span class="note small" style="display:block">${esc(x.note)}</span>` : ""}</td>
      <td class="num">${x.value === null || x.value === undefined ? "" : esc(fmtNum(x.value, x.key === "co" || x.key === "ci" ? 2 : 1)) + `<span class="u">${esc(x.unit || "")}</span>`}</td>
      <td class="num">${blankDash(x.ref)}</td><td>${statusPill(x)}</td></tr>`).join("")}</tbody></table></div>`
    : `<p class="empty">${esc(t("metrics.none"))}</p>`;
  return `<section class="panel" aria-labelledby="h_${section}"><div class="panel-head"><h2 id="h_${section}">${esc(t(titleKey))}</h2></div>
    ${body}${notes.map((n) => `<p class="hint">${esc(n)}</p>`).join("")}</section>`;
}

function qcBanner(r) {
  const qc = r.module3_qc || {};
  if (qc.status !== "WARN" && qc.status !== "FAIL") return "";
  const key = qc.status === "FAIL" ? "metrics.qc_fail" : "metrics.qc_warn";
  return `<div class="notice" role="note"><b>${esc(t(key))}</b> ${esc(qc.messages || "")}</div>`;
}

function refNote(p) {
  const sex = p && p.sex === "女" ? "ref.sex_F" : "ref.sex_M";
  return `<p class="small">${esc(t("ref.note", { sex: t(sex) }))}</p>`;
}

function ahaPanel(r) {
  const reg = r.regional;
  const rows = (reg && reg.rows) || [];
  const fig = figure("aha17", false);
  if (!rows.length) {
    return `<section class="panel" aria-labelledby="h_aha"><div class="panel-head"><h2 id="h_aha">${esc(t("sec.aha"))}</h2></div>
      <p class="empty">${esc(t("aha.none"))}</p>${r.regional_note ? `<p class="hint">${esc(r.regional_note)}</p>` : ""}</section>`;
  }
  const n = (v) => (v === null || v === undefined ? esc(dash()) : esc(fmtNum(v, 1)));
  const sum = reg.summary || {};
  return `<section class="panel" aria-labelledby="h_aha"><div class="panel-head"><h2 id="h_aha">${esc(t("sec.aha"))}</h2>
    <span class="aside">${esc(reg.segmentation_source_text || "")}</span></div>
    <div class="aha-wrap"><div class="figs" style="grid-template-columns:1fr">${fig}</div>
      <div class="stack"><div class="calc"><span class="small">${esc(t("aha.max"))}</span><span><b class="num">${n(sum.wall_thickness_ed_max_mm)}</b> <span class="small">mm</span></span></div>
      <p class="small">${esc(t("aha.orient"))}</p></div></div>
    <div class="tbl-wrap"><table class="data"><thead><tr><th scope="col">${esc(t("th.seg"))}</th><th scope="col" class="num">${esc(t("th.ed"))}</th>
      <th scope="col" class="num">${esc(t("th.es"))}</th><th scope="col" class="num">${esc(t("th.wt"))}</th><th scope="col" class="num">${esc(t("th.segref"))}</th></tr></thead>
      <tbody>${rows.map((s) => {
        const ok = s.status === "pass";
        return `<tr><td class="segname"><span class="num muted">${esc(s.segment_id)}</span> ${esc(t("seg." + s.segment_id))}</td>
          ${ok ? `<td class="num">${n(s.thickness_ed_mean_mm)}</td><td class="num">${n(s.thickness_es_mean_mm)}</td><td class="num">${n(s.wall_thickening_pct)}</td>`
               : `<td class="center" colspan="3"><span class="pill">${esc(t("aha.unavailable"))}</span></td>`}
          <td class="num">${ok ? esc(s.thickness_ref || dash()) : blankDash(s.thickness_ref)}</td></tr>`;
      }).join("")}</tbody></table></div>
    <p class="hint">${esc(t("aha.noverdict"))}</p>${reg.qc_block_text ? `<p class="hint">${esc(reg.qc_block_text)}</p>` : ""}</section>`;
}

function classPanel(r) {
  const c = r.classification || {};
  const head = `<div class="panel-head"><h2 id="h_cls">${esc(t("sec.cls"))}</h2><span class="tag">${esc(t("cls.tag"))}</span></div>`;
  if (!c.top_candidate) {
    return `<section class="panel" aria-labelledby="h_cls">${head}<p class="empty">${esc(t("cls.none"))}</p></section>`;
  }
  const scores = c.research_scores || {};
  const ranking = c.candidate_ranking && c.candidate_ranking.length ? c.candidate_ranking : Object.keys(scores);
  const cname = (k) => (hasKey("class." + k) ? t("class." + k) : k);
  const vals = ranking.map((k) => Number(scores[k] || 0));
  const gap = vals.length > 1 ? vals[0] - vals[1] : null;
  const bars = ranking.map((k, i) => `<div class="row${i === 0 ? " top" : ""}"><span>${esc(cname(k))}</span>
    <span class="track" aria-hidden="true"><i style="width:${Math.max(0, Math.min(100, Number(scores[k] || 0) * 100)).toFixed(1)}%"></i></span>
    <span class="v">${esc(fmtNum(scores[k], 3))}</span></div>`).join("");
  return `<section class="panel" aria-labelledby="h_cls">${head}
    <p class="small">${esc(t("cls.top"))}</p><p class="cand-top">${esc(cname(c.top_candidate))}</p>
    <h3 style="margin-top:14px">${esc(t("cls.scores"))}</h3><div class="bars">${bars}</div>
    <p class="hint">${esc(t("cls.scorenote"))}${gap !== null ? " " + esc(t("cls.gap", { gap: fmtNum(gap, 3) })) : ""}</p>
    ${(c.review_reasons || []).length ? `<h3 style="margin-top:14px">${esc(t("cls.reasons"))}</h3><ul class="cites">${c.review_reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
    ${c.source ? `<p class="hint">${esc(c.source)}</p>` : ""}</section>`;
}

function citeText(c) {
  if (typeof c === "string") return c;
  if (c && c.source) return [c.source, c.section, c.page ? "p. " + c.page : ""].filter(Boolean).join(", ");
  return JSON.stringify(c);
}

function m5Panel(r) {
  const m5 = r.module5_output;
  let body;
  if (!m5) body = `<p class="empty">${esc(t("m5.none"))}</p>`;
  else if (m5.status === "done" && m5.text) {
    body = `<div class="notice" role="note">${esc(t("m5.disclaimer"))}</div>
      <div class="m5text" lang="zh-TW" style="margin-top:10px">${esc(m5.text)}</div>
      ${(m5.citations || []).length ? `<h3 style="margin-top:12px">${esc(t("m5.cites"))}</h3><ol class="cites">${m5.citations.map((c) => `<li>${esc(citeText(c))}</li>`).join("")}</ol>` : ""}
      ${m5.model ? `<p class="hint">${esc(t("m5.model"))}: <span class="num">${esc(m5.model)}</span></p>` : ""}`;
  } else {
    const box = m5.status === "skipped" ? "notice" : "errbox";
    body = `<div class="${box}">${m5.status === "skipped" ? "" : icon("alert")}<p><b>${esc(t("m5.notmade"))}</b> <span lang="zh-TW">${esc(m5.note || "")}</span></p></div>`;
  }
  const lang = document.documentElement.lang === "en" ? `<p class="hint">${esc(t("m5.lang"))}</p>` : "";
  return `<section class="panel" aria-labelledby="h_m5"><div class="panel-head"><h2 id="h_m5">${esc(t("sec.m5"))}</h2></div>${body}${lang}
    <h3 style="margin-top:16px">${esc(t("sec.summary"))}</h3><p class="summary" lang="zh-TW" style="margin-top:6px">${esc(r.conclusion || dash())}</p></section>`;
}

function renderReport() {
  const r = report;
  const p = r.patient_view || {};
  const en = document.documentElement.lang === "en";
  const body = $("#resultBody");
  body.hidden = false;
  body.innerHTML = `
    ${en ? `<p class="notice" role="note">${esc(t("common.content_lang"))}</p>` : ""}
    <div class="grid-res">
      <div class="stack">${caseInfo(p)}${examInfo(r.exam)}${statusList(r)}${reviewPanel()}</div>
      <div class="stack">${m5Panel(r)}${imagesPanel()}${qcBanner(r)}${refNote(p)}
        ${metricTable("LV", "sec.lv", r)}${metricTable("RV", "sec.rv", r)}${ahaPanel(r)}${classPanel(r)}</div>
    </div>`;
  $$("button.zoom", body).forEach((b) => b.addEventListener("click", () => openLightbox(b.dataset.src, b.dataset.cap)));
  $("#reviewChk").addEventListener("change", (e) => {
    reviewed = e.target.checked;
    $$("[data-gated]", body).forEach((a) => {
      if (reviewed) { a.removeAttribute("aria-disabled"); a.removeAttribute("tabindex"); }
      else { a.setAttribute("aria-disabled", "true"); a.setAttribute("tabindex", "-1"); }
    });
  });
  $$("[data-gated]", body).forEach((a) => a.addEventListener("click", (e) => { if (!reviewed) e.preventDefault(); }));
}

/* ---- start ------------------------------------------------------------------------ */
document.addEventListener("DOMContentLoaded", () => {
  if (!/^[A-Za-z0-9_-]{16,64}$/.test(CASE_ID)) {
    showPageError("result.missing", false);
    return;
  }
  $("#caseLine").textContent = t("result.case", { id: CASE_ID });
  poll();
  tickTimer = setInterval(() => { if (job && (job.status === "running" || job.status === "queued")) renderTime(); }, 1000);
});

document.addEventListener("cmr:lang", () => {
  if (CASE_ID) $("#caseLine").textContent = t("result.case", { id: CASE_ID });
  if (job) renderProgress();
  if (report) renderReport();
  const pe = $("#pageError");
  if (!pe.hidden && pe.dataset.key) showPageError(pe.dataset.key, pe.dataset.retry === "1");
});
