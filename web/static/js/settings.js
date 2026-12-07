/* Settings page: AI mode (stored on the server), theme and language (stored in this browser).
   Keys are write only: the server never sends a stored key back, only key_set and key_prefix (the first
   4 characters of a long key). The key field shows "prefix…********" for a stored key. Saving with an empty
   key field removes the stored key. */
"use strict";

const KEY_PROVS = ["omlx", "gemini", "custom"];
const FMT_PROVS = ["omlx", "ollama", "custom"];
const MASK_STARS = "********";

let current = null;
let mode = "none";
let status = null;   // {kind, key, params} of the status line, kept for a language change
const formats = { omlx: "openai", ollama: "openai", custom: "openai" };
const masked = {};   // prov -> the mask text while the key field shows the stored key

/* ---- radio groups (arrow keys move the choice) ------------------------------- */
function radioGroup(group, attr, onPick) {
  const items = () => $$('[role="radio"]', group);
  group.addEventListener("click", (e) => {
    const b = e.target.closest('[role="radio"]');
    if (b) onPick(b.dataset[attr]);
  });
  group.addEventListener("keydown", (e) => {
    const list = items();
    const i = list.indexOf(document.activeElement);
    if (i < 0) return;
    let j = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % list.length;
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i - 1 + list.length) % list.length;
    if (j === null) return;
    e.preventDefault();
    onPick(list[j].dataset[attr]);
    list[j].focus();
  });
}
function markRadio(group, attr, value) {
  $$('[role="radio"]', group).forEach((b) => {
    const on = b.dataset[attr] === value;
    b.setAttribute("aria-checked", String(on));
    b.tabIndex = on ? 0 : -1;
  });
}

/* ---- status line and field errors ---------------------------------------------- */
function setStatus(kind, key, params) {
  status = kind ? { kind, key, params } : null;
  const el = $("#aiStatus");
  if (!kind) { el.className = "status-line"; el.innerHTML = ""; return; }
  el.className = "status-line " + (kind === "ok" ? "ok" : kind === "bad" ? "bad" : "");
  const text = typeof key === "string" && hasKey(key) ? t(key, params || {}) : String(key || "");
  el.innerHTML = (kind === "ok" ? icon("check") : kind === "bad" ? icon("alert") : "") + `<span>${esc(text)}</span>`;
}

const FIELD_ERRS = ["omlx_url_err", "omlx_model_err", "omlx_key_err", "ollama_url_err", "ollama_model_err",
  "gemini_model_err", "gemini_key_err", "custom_url_err", "custom_model_err", "custom_key_err", "ack_err", "deadline_err", "maxtok_err"];
function clearFieldErrors() {
  FIELD_ERRS.forEach((id) => { const el = $("#" + id); el.textContent = ""; delete el.dataset.key; });
  $$("#aiForm [aria-invalid]").forEach((el) => el.removeAttribute("aria-invalid"));
}
function fieldError(id, key, params) {
  const el = $("#" + id);
  el.dataset.key = key;
  el.dataset.params = JSON.stringify(params || {});
  el.innerHTML = icon("alert") + `<span>${esc(t(key, params || {}))}</span>`;
  const input = $("#" + id.replace(/_err$/, ""));
  if (input) input.setAttribute("aria-invalid", "true");
}

/* Puts a server error next to its field when the field is known; else in the status line. */
function showServerError(err) {
  const key = err.key, p = err.params || {};
  const label = String(p.label || "");
  let target = null;
  if (key === "url_not_local" || (key === "bad_format" && /網址|base_url/.test(label))) {
    target = /ollama/i.test(label) ? "ollama_url_err" : /custom/i.test(label) ? "custom_url_err" : "omlx_url_err";
  } else if (key === "custom_url_bad" || key === "custom_url_required") target = "custom_url_err";
  else if (key === "model_required") target = mode + "_model_err";
  else if (key === "gemini_key_required") target = "gemini_key_err";
  else if (key === "ack_required" || key === "ack_required_custom") target = "ack_err";
  else if (key === "deadline_range") target = "deadline_err";
  else if (key === "tokens_range") target = "maxtok_err";
  if (target && hasKey("srv." + key)) {
    if (target === "deadline_err" || target === "maxtok_err") $("#advBox").open = true;
    fieldError(target, "srv." + key, { ...p, label: t("set.url") });
    setStatus(null);
    const input = $("#" + target.replace(/_err$/, "")) || $("#cloudAck");
    if (input) input.focus();
    return;
  }
  setStatus("bad", key && hasKey("srv." + key) ? "srv." + key : errText(err), p);
}

/* ---- key fields: "abcd…********" for a stored key -------------------------------- */
function maskText(sec) {
  return sec.key_prefix ? sec.key_prefix + "…" + MASK_STARS : MASK_STARS;
}
function showMask(prov) {
  const el = $("#" + prov + "_key");
  const sec = current && current[prov];
  if (sec && sec.key_set) {
    masked[prov] = maskText(sec);
    el.type = "text";
    el.value = masked[prov];
    el.classList.add("masked");
  } else {
    delete masked[prov];
    el.type = "password";
    el.value = "";
    el.classList.remove("masked");
  }
}
function wireKey(prov) {
  const el = $("#" + prov + "_key");
  el.addEventListener("focus", () => { if (masked[prov]) el.select(); });
  el.addEventListener("input", () => {
    if (!masked[prov]) return;
    const mask = masked[prov];
    delete masked[prov];
    el.classList.remove("masked");
    el.type = "password";
    // Deleting part of the mask clears the field; typing over the selected mask keeps the typed text.
    if (el.value.length < mask.length && mask.startsWith(el.value)) el.value = "";
  });
}
/* The api_key value for the request body: undefined keeps the stored key, "" removes it, text sets it. */
function keyValue(prov) {
  if (masked[prov]) return undefined;
  return $("#" + prov + "_key").value.trim();
}

/* ---- form ---------------------------------------------------------------------- */
function customIsCloud() {
  const raw = $("#custom_url").value.trim();
  if (!raw) return false;
  try {
    const host = new URL(raw).hostname.replace(/^\[|\]$/g, "").toLowerCase();
    return !["127.0.0.1", "localhost", "::1"].includes(host);
  } catch (_) {
    return true;
  }
}
function isCloudMode() { return mode === "gemini" || (mode === "custom" && customIsCloud()); }

function updateAck() {
  const cloud = isCloudMode();
  $("#ackBox").hidden = !cloud;
  $("#custom_cloud").hidden = !(mode === "custom" && customIsCloud());
  const key = mode === "custom" ? "set.ack_custom" : "set.ack";
  $("#ackText").dataset.i18n = key;
  $("#ackText").textContent = t(key);
}

function selectFormat(prov, f) {
  formats[prov] = f;
  markRadio($("#" + prov + "_fmt"), "fmt", f);
  $("#" + prov + "_fmt_hint").textContent = t(f === "anthropic" ? "fmt.hint_anthropic" : "fmt.hint_openai");
}

function selectMode(m) {
  mode = m;
  markRadio($("#modes"), "mode", m);
  $$("[data-prov]").forEach((p) => { p.hidden = p.dataset.prov !== m; });
  $("#advBox").hidden = m === "none";
  clearFieldErrors();
  setStatus(null);
  updateAck();
}

function fill(s) {
  current = s;
  $("#omlx_url").value = s.omlx.base_url;
  $("#omlx_model").value = s.omlx.model;
  $("#ollama_url").value = s.ollama.base_url;
  $("#ollama_model").value = s.ollama.model;
  $("#gemini_model").value = s.gemini.model;
  $("#custom_url").value = s.custom.base_url;
  $("#custom_model").value = s.custom.model;
  $("#deadline").value = s.advanced.llm_deadline_s;
  $("#maxtok").value = s.advanced.llm_max_tokens;
  FMT_PROVS.forEach((p) => selectFormat(p, s[p].format || "openai"));
  KEY_PROVS.forEach(showMask);
  $("#cloudAck").checked = false;
  selectMode(s.mode);
}

function body() {
  const b = {
    mode,
    omlx: { base_url: $("#omlx_url").value.trim(), model: $("#omlx_model").value.trim(), format: formats.omlx },
    ollama: { base_url: $("#ollama_url").value.trim(), model: $("#ollama_model").value.trim(), format: formats.ollama },
    gemini: { model: $("#gemini_model").value.trim() },
    custom: { base_url: $("#custom_url").value.trim(), model: $("#custom_model").value.trim(), format: formats.custom },
  };
  KEY_PROVS.forEach((p) => {
    const v = keyValue(p);
    if (v !== undefined) b[p].api_key = v;   // "" removes the stored key
  });
  const dl = $("#deadline").value.trim();
  const mt = $("#maxtok").value.trim();
  if (dl || mt) b.advanced = {};
  if (dl) b.advanced.llm_deadline_s = Number(dl);
  if (mt) b.advanced.llm_max_tokens = Number(mt);
  return b;
}

/* Client checks before a save (the server checks again). */
function localErrors(b) {
  const errs = [];
  if (mode !== "none" && !b[mode].model) errs.push([mode + "_model_err", "srv.model_required"]);
  if (mode === "custom" && !b.custom.base_url) errs.push(["custom_url_err", "srv.custom_url_required"]);
  const gemKey = b.gemini.api_key;
  if (mode === "gemini" && (gemKey === "" || (gemKey === undefined && !current.gemini.key_set))) {
    errs.push(["gemini_key_err", "srv.gemini_key_required"]);
  }
  const dl = Number($("#deadline").value);
  if (mode !== "none" && !(Number.isInteger(dl) && dl >= 60 && dl <= 900)) errs.push(["deadline_err", "srv.deadline_range"]);
  const mt = Number($("#maxtok").value);
  if (mode !== "none" && !(Number.isInteger(mt) && mt >= 512 && mt <= 8192)) errs.push(["maxtok_err", "srv.tokens_range"]);
  const needAck = Boolean(gemKey) || (mode === "gemini" && current.mode !== "gemini")
    || (mode === "custom" && customIsCloud() && (current.mode !== "custom" || current.custom.base_url !== b.custom.base_url || current.custom.local !== false));
  if (needAck && !$("#cloudAck").checked) errs.push(["ack_err", mode === "custom" ? "srv.ack_required_custom" : "srv.ack_required"]);
  return errs;
}

async function save(e) {
  if (e) e.preventDefault();
  clearFieldErrors();
  const b = body();
  const errs = localErrors(b);
  if (errs.length) {
    errs.forEach(([id, key]) => fieldError(id, key, id === "maxtok_err" ? { min: 512, max: 8192 } : { min: 60, max: 900 }));
    if (errs.some(([id]) => id === "deadline_err" || id === "maxtok_err")) $("#advBox").open = true;
    const first = $("#" + errs[0][0].replace(/_err$/, "")) || $("#cloudAck");
    first.focus();
    return false;
  }
  if ($("#cloudAck").checked) b.acknowledge_cloud = true;
  const btn = $("#btnSave");
  btn.disabled = true;
  btn.textContent = t("set.saving");
  try {
    const s = await fetchJson("/api/v1/settings", {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b),
    });
    fill(s);
    setStatus("ok", "set.saved", { time: fmtDateTime(new Date().toISOString()) });
    return true;
  } catch (err) {
    showServerError(err);
    return false;
  } finally {
    btn.disabled = false;
    btn.textContent = t("set.save");
  }
}

async function test() {
  clearFieldErrors();
  const btn = $("#btnTest");
  btn.disabled = true;
  btn.textContent = t("set.testing");
  setStatus("info", "set.testing");
  try {
    const d = await fetchJson("/api/v1/settings/test", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body()),
    });
    const key = d.key && hasKey("srv." + d.key) ? "srv." + d.key : d.message;
    setStatus(d.ok ? "ok" : "bad", key, d.params);
  } catch (err) {
    showServerError(err);
  } finally {
    btn.disabled = false;
    btn.textContent = t("set.test");
  }
}

/* ---- model list modal: each row has "Apply", which fills the Model field and saves ---------- */
let modelsFor = null;
function renderModels(models) {
  const list = $("#modelsList");
  $("#modelsSub").textContent = t("set.models_found", { n: models.length });
  list.innerHTML = models.length ? models.map((m, i) => `<li><span class="num">${esc(m)}</span>
    <button type="button" class="btn small" data-apply="${i}">${esc(t("set.apply"))}</button></li>`).join("")
    : `<li class="empty">${esc(t("set.models_none"))}</li>`;
  $$("[data-apply]", list).forEach((b) => b.addEventListener("click", async () => {
    const name = models[Number(b.dataset.apply)];
    $("#" + modelsFor + "_model").value = name;
    $("#modelsDlg").close();
    await save();
  }));
}

async function listModels(btn) {
  const m = btn.dataset.list;
  clearFieldErrors();
  btn.disabled = true;
  btn.textContent = t("set.listing");
  try {
    const d = await fetchJson("/api/v1/settings/models", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body(), mode: m }),
    });
    modelsFor = m;
    setStatus(null);
    renderModels(d.models || []);
    const dlg = $("#modelsDlg");
    dlg.showModal();
    const first = $("[data-apply]", dlg) || $("#modelsClose");
    first.focus();
  } catch (err) {
    showServerError(err);
  } finally {
    btn.disabled = false;
    btn.textContent = t("set.list");
  }
}

/* ---- appearance and language ------------------------------------------------------- */
function themeChoice() { return document.documentElement.getAttribute("data-theme-choice") || "system"; }

document.addEventListener("DOMContentLoaded", () => {
  radioGroup($("#modes"), "mode", selectMode);
  FMT_PROVS.forEach((p) => radioGroup($("#" + p + "_fmt"), "fmt", (f) => selectFormat(p, f)));
  radioGroup($("#themes"), "themeChoice", (c) => { window.cmrSetTheme(c); markRadio($("#themes"), "themeChoice", c); });
  radioGroup($("#langs"), "lang", (l) => setLang(l));
  markRadio($("#themes"), "themeChoice", themeChoice());
  markRadio($("#langs"), "lang", document.documentElement.lang);
  FMT_PROVS.forEach((p) => selectFormat(p, "openai"));
  selectMode("none");
  KEY_PROVS.forEach(wireKey);
  $("#custom_url").addEventListener("input", updateAck);
  $("#modelsClose").innerHTML = icon("x");
  $("#modelsClose").addEventListener("click", () => $("#modelsDlg").close());
  $("#modelsDlg").addEventListener("click", (e) => { if (e.target === $("#modelsDlg")) $("#modelsDlg").close(); });
  $("#aiForm").addEventListener("submit", save);
  $("#btnTest").addEventListener("click", test);
  $$("[data-list]").forEach((b) => b.addEventListener("click", () => listModels(b)));
  fetchJson("/api/v1/settings").then(fill).catch((err) => setStatus("bad", errText(err)));
});

document.addEventListener("cmr:lang", () => {
  markRadio($("#langs"), "lang", document.documentElement.lang);
  FMT_PROVS.forEach((p) => selectFormat(p, formats[p]));
  updateAck();
  $("#modelsClose").innerHTML = icon("x");
  FIELD_ERRS.forEach((id) => {
    const el = $("#" + id);
    if (el.dataset.key) fieldError(id, el.dataset.key, JSON.parse(el.dataset.params || "{}"));
  });
  if (status) setStatus(status.kind, status.key, status.params);
});
