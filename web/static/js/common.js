/* Shared code of all pages: page shell (sidebar with the case list, phone top bar), JSON fetch, icons,
   snackbar, alert dialog and lightbox.
   Every visible text comes from i18n.js through t() or data-i18n. */
"use strict";

const $ = (sel, root) => (root || document).querySelector(sel);
const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function fmtSize(b) {
  if (b < 1024) return fmtNum(b, 0) + " B";
  if (b < 1048576) return fmtNum(b / 1024, 0) + " KB";
  return fmtNum(b / 1048576, 1) + " MB";
}

/* Lucide icons (ISC license, lucide-static). The stroke uses currentColor. */
const ICON_PATHS = {
  check: '<circle cx="12" cy="12" r="10"/><path d="m16 9-5.5 5.5L8 12"/>',
  alert: '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
  xcircle: '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
  x: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  settings: '<path d="M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915"/><circle cx="12" cy="12" r="3"/>',
  refresh: '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>',
  plus: '<path d="M5 12h14"/><path d="M12 5v14"/>',
  file: '<path d="M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z"/><path d="M14 2v5a1 1 0 0 0 1 1h5"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>',
  menu: '<path d="M4 5h16"/><path d="M4 12h16"/><path d="M4 19h16"/>',
  upload: '<path d="M12 3v12"/><path d="m17 8-5-5-5 5"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>',
  loader: '<path d="M21 12a9 9 0 1 1-6.219-8.56"/>',
  pending: '<path d="M10.1 2.182a10 10 0 0 1 3.8 0"/><path d="M13.9 21.818a10 10 0 0 1-3.8 0"/><path d="M17.609 3.721a10 10 0 0 1 2.69 2.7"/><path d="M2.182 13.9a10 10 0 0 1 0-3.8"/><path d="M20.279 17.609a10 10 0 0 1-2.7 2.69"/><path d="M21.818 10.1a10 10 0 0 1 0 3.8"/><path d="M3.721 6.391a10 10 0 0 1 2.7-2.69"/><path d="M6.391 20.279a10 10 0 0 1-2.69-2.7"/>',
  download: '<path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/>',
  trash: '<path d="M10 11v6"/><path d="M14 11v6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
  info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
  search: '<path d="m21 21-4.34-4.34"/><circle cx="11" cy="11" r="8"/>',
  folder: '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>',
};
function icon(name) {
  return '<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ' +
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">' + (ICON_PATHS[name] || "") + "</svg>";
}

/* Reads JSON. The thrown error has status, code, key, params and fields (all optional). */
async function fetchJson(url, opts) {
  let r;
  try {
    r = await fetch(url, opts);
  } catch (_) {
    const err = new Error(t("err.network"));
    err.code = "NETWORK";
    throw err;
  }
  const ct = r.headers.get("content-type") || "";
  let data = null;
  if (ct.includes("json")) {
    try { data = await r.json(); } catch (_) { data = null; }
  }
  if (!r.ok) {
    const e = (data && data.error) || {};
    const err = new Error(e.message || t("err.server", { status: r.status }));
    Object.assign(err, { status: r.status, code: e.code, key: e.key, params: e.params, fields: e.fields });
    throw err;
  }
  if (data === null) {
    const err = new Error(t("err.server", { status: r.status }));
    err.status = r.status;
    throw err;
  }
  return data;
}

/* Message of a server error in the current language: server key first, then a fixed code, then the plain text. */
function errText(err) {
  if (err.key && hasKey("srv." + err.key)) return t("srv." + err.key, err.params || {});
  const byCode = { QUEUE_FULL: "err.queue_full", INPUT_TOO_LARGE: "err.too_large", DEMO_MISSING: "err.demo_missing",
    UNSUPPORTED_FILE_TYPE: "err.files_type", NETWORK: "err.network" };
  if (err.code && byCode[err.code]) return t(byCode[err.code], { mb: window.cmrMaxMb || "" });
  return err.message;
}

/* ---- last case (this browser only) ---------------------------------------- */
function rememberCase(id) {
  try { localStorage.setItem("cmr.lastCase", id); } catch (_) { /* storage blocked */ }
}

/* ---- shell ------------------------------------------------------------------
   Sidebar: brand, navigation and the case list (record number, exam date and time, status). On a phone the
   sidebar opens from the menu button. The list API gives only the record number, the date and the status. */
let caseRows = null;       // last list from the server
let caseQuery = "";
let caseTimer = null;
let caseSearchTimer = null;

function currentCaseId() {
  return document.body.dataset.page === "result" ? new URLSearchParams(location.search).get("case") || "" : "";
}

function renderShell() {
  const page = document.body.dataset.page;
  const shell = $("#shell");
  const cur = (p) => (p === page ? ' aria-current="page"' : "");
  const side = `
    <a class="brand" href="/"><b data-i18n="app.name"></b><span data-i18n="app.sub"></span></a>
    <nav data-i18n-attr="aria-label:nav.label"><ul class="nav">
      <li><a href="/"${cur("intake")}>${icon("plus")}<span data-i18n="nav.new"></span></a></li>
      <li><a href="/settings"${cur("settings")}>${icon("settings")}<span data-i18n="nav.settings"></span></a></li>
    </ul></nav>
    <section class="hist" aria-labelledby="histH">
      <div class="hist-head"><h2 id="histH" data-i18n="hist.h"></h2>
        <button type="button" class="btn ghost small" id="histDelAll" data-i18n="hist.delete_all"></button></div>
      <div class="hist-search">${icon("search")}<input type="search" id="histQ" autocomplete="off" spellcheck="false"
        data-i18n-attr="placeholder:hist.search;aria-label:hist.search"></div>
      <ul class="hist-list" id="histList" aria-live="polite"></ul>
    </section>
    <div class="side-foot"><p class="safety" data-i18n="safety.short"></p></div>`;
  const bar = `
    <b data-i18n="app.name"></b>
    <button type="button" class="btn ghost icon" id="menuBtn" aria-expanded="false" aria-controls="side"
      data-i18n-attr="aria-label:nav.menu">${icon("menu")}</button>`;
  let mbar = $(".mbar", shell);
  if (!mbar) {
    mbar = document.createElement("header");
    mbar.className = "mbar";
    shell.prepend(mbar);
  }
  mbar.innerHTML = bar;
  let aside = $("#side", shell);
  if (!aside) {
    aside = document.createElement("aside");
    aside.className = "side";
    aside.id = "side";
    mbar.after(aside);
  }
  aside.innerHTML = side;
  if (!$(".msafety", shell)) {
    const note = document.createElement("p");
    note.className = "safety msafety";
    note.dataset.i18n = "safety.short";
    aside.after(note);
  }
  applyI18n(shell);
  $("#histQ").value = caseQuery;
  $("#histQ").addEventListener("input", (e) => {
    caseQuery = e.target.value.trim();
    clearTimeout(caseSearchTimer);
    caseSearchTimer = setTimeout(loadCases, 250);
  });
  $("#histDelAll").addEventListener("click", () => confirmDelete(null));
  $("#menuBtn").addEventListener("click", () => toggleMenu());
  renderCases();
}

function statusPillOf(st) {
  const key = st === "done" || st === "failed" ? st : "running";
  const cls = st === "done" ? "ok" : st === "failed" ? "bad" : "warn";
  return `<span class="pill ${cls}">${esc(t("hist.st." + key))}</span>`;
}

function renderCases() {
  const list = $("#histList");
  if (!list) return;
  const delAll = $("#histDelAll");
  if (caseRows === null) {
    list.innerHTML = `<li class="hist-empty">${esc(t("hist.loading"))}</li>`;
    delAll.hidden = true;
    return;
  }
  delAll.hidden = !caseRows.length || Boolean(caseQuery);
  if (!caseRows.length) {
    list.innerHTML = `<li class="hist-empty">${esc(t(caseQuery ? "hist.none_found" : "hist.empty"))}</li>`;
    return;
  }
  const open = currentCaseId();
  list.innerHTML = caseRows.map((r) => {
    const rec = r.record || t("hist.no_record");
    const busy = r.status === "running" || r.status === "queued";
    return `<li><a href="/result?case=${encodeURIComponent(r.case_id)}"${r.case_id === open ? ' aria-current="page"' : ""}>
      <span class="hist-rec">${esc(rec)}</span>
      <span class="hist-meta"><span class="num">${esc(fmtDateTime(r.created_at))}</span>${statusPillOf(r.status)}</span></a>
      <button type="button" class="btn ghost icon small" data-del="${esc(r.case_id)}" data-rec="${esc(rec)}"
        aria-label="${esc(t("hist.delete_one", { rec }))}"${busy ? " disabled" : ""}>${icon("trash")}</button></li>`;
  }).join("");
  $$("[data-del]", list).forEach((b) => b.addEventListener("click", () => confirmDelete({ id: b.dataset.del, rec: b.dataset.rec })));
}

async function loadCases() {
  clearTimeout(caseTimer);
  try {
    const q = caseQuery ? "?q=" + encodeURIComponent(caseQuery) : "";
    const d = await fetchJson("/api/v1/cases" + q);
    caseRows = d.cases || [];
  } catch (_) {
    caseRows = caseRows || [];
  }
  renderCases();
  if (caseRows.some((r) => r.status === "running" || r.status === "queued")) caseTimer = setTimeout(loadCases, 4000);
}

/* AlertDialog: a destructive action needs an explicit choice. Cancel has the focus first. */
function alertDialog(title, body, actionText) {
  return new Promise((resolve) => {
    let dlg = $("#alertDlg");
    if (!dlg) {
      dlg = document.createElement("dialog");
      dlg.id = "alertDlg";
      dlg.className = "alertdlg";
      dlg.setAttribute("role", "alertdialog");
      dlg.setAttribute("aria-modal", "true");
      dlg.setAttribute("aria-labelledby", "alertT");
      dlg.setAttribute("aria-describedby", "alertB");
      document.body.append(dlg);
    }
    dlg.innerHTML = `<h2 id="alertT">${esc(title)}</h2><p id="alertB">${esc(body)}</p>
      <div class="actions end"><button type="button" class="btn" id="alertNo">${esc(t("common.cancel"))}</button>
      <button type="button" class="btn danger" id="alertYes">${esc(actionText)}</button></div>`;
    const done = (v) => { dlg.close(); resolve(v); };
    $("#alertNo", dlg).addEventListener("click", () => done(false));
    $("#alertYes", dlg).addEventListener("click", () => done(true));
    dlg.oncancel = (e) => { e.preventDefault(); done(false); };
    dlg.showModal();
    $("#alertNo", dlg).focus();
  });
}

/* one = {id, rec} deletes one case; null deletes all cases. */
async function confirmDelete(one) {
  const ok = one
    ? await alertDialog(t("hist.del1_title"), t("hist.del1_body", { rec: one.rec }), t("hist.del_btn"))
    : await alertDialog(t("hist.delall_title"), t("hist.delall_body"), t("hist.delall_btn"));
  if (!ok) return;
  try {
    if (one) {
      await fetchJson("/api/v1/cases/" + encodeURIComponent(one.id), { method: "DELETE" });
    } else {
      await fetchJson("/api/v1/cases", { method: "DELETE", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: "all" }) });
    }
  } catch (err) {
    showSnack(err.code === "CASE_BUSY" ? t("hist.busy") : errText(err));
    loadCases();
    return;
  }
  const open = currentCaseId();
  if (open && (!one || one.id === open)) { location.assign("/"); return; }
  showSnack(t(one ? "hist.deleted_one" : "hist.deleted_all"));
  loadCases();
}

function toggleMenu(force) {
  const shell = $("#shell");
  const open = force === undefined ? !shell.classList.contains("menu-open") : force;
  shell.classList.toggle("menu-open", open);
  const btn = $("#menuBtn");
  btn.setAttribute("aria-expanded", String(open));
  btn.setAttribute("aria-label", t(open ? "nav.close" : "nav.menu"));
  btn.innerHTML = icon(open ? "x" : "menu");
  if (open) { const first = $("#side a"); if (first) first.focus(); }
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("#shell") && $("#shell").classList.contains("menu-open") && !$("dialog[open]")) {
    toggleMenu(false);
    $("#menuBtn").focus();
  }
});

/* ---- snackbar (reversible actions only; input errors stay next to the field) ---- */
let snackTimer = null;
function showSnack(text, undo) {
  let bar = $("#snackbar");
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "snackbar";
    bar.className = "snackbar";
    bar.setAttribute("role", "status");
    bar.setAttribute("aria-live", "polite");
    document.body.append(bar);
  }
  bar.innerHTML = `<span>${esc(text)}</span>` + (undo ? `<button type="button" class="btn">${esc(t("snack.undo"))}</button>` : "");
  bar.hidden = false;
  if (undo) {
    $("button", bar).addEventListener("click", () => { hideSnack(); undo(); });
  }
  clearTimeout(snackTimer);
  snackTimer = setTimeout(hideSnack, 8000);
}
function hideSnack() {
  const bar = $("#snackbar");
  if (bar) bar.hidden = true;
}

/* ---- lightbox for pipeline figures ------------------------------------------ */
function openLightbox(src, caption) {
  let dlg = $("#lightbox");
  if (!dlg) {
    dlg = document.createElement("dialog");
    dlg.id = "lightbox";
    dlg.className = "lightbox";
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
    document.body.append(dlg);
  }
  dlg.setAttribute("aria-label", caption);
  dlg.innerHTML = `<figure><img src="${esc(src)}" alt="${esc(caption)}"><figcaption><span>${esc(caption)}</span>
    <button type="button" class="btn small" autofocus>${icon("x")}<span>${esc(t("common.close"))}</span></button></figcaption></figure>`;
  $("button", dlg).addEventListener("click", () => dlg.close());
  dlg.showModal();
}

document.addEventListener("DOMContentLoaded", () => {
  renderShell();
  loadCases();
});
document.addEventListener("cmr:lang", () => {
  renderShell();
});
