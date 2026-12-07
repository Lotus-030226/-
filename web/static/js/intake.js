/* Intake page: patient form, image upload, DICOM ED/ES frame picker, demo case, submit.
   Field rules are the same as on the server (src/cmr/web/intake.py). The server checks again and is the authority.
   Identity fields go only to POST /api/v1/cases. Upload file names are replaced here before the upload. */
"use strict";

const HISTORY = ["高血壓", "糖尿病", "高血脂", "冠心病", "心肌梗塞病史", "心律不整", "慢性腎病", "吸菸", "家族心臟病史"];
const SINGLE = [".zip", ".dcm", ".ima", ".nii", ".nii.gz", ""];
const DICOM = [".dcm", ".ima", ""];
const LIMITS = { id: 64, name: 50, indication: 100, history: 300 };
const FIELD_INPUT = { id: "f_id", name: "f_name", sex: "f_sex", birthdate: "f_birthdate", height_cm: "f_height",
  weight_kg: "f_weight", bp: "f_bp", hr: "f_hr", indication: "f_indication", history: "f_history_other",
  cloud_consent: "f_cloud_consent" };
const FREE_TEXT = ["indication", "history"];

let files = [];        // File objects chosen by the user
let demo = null;       // {case, height_cm, weight_kg} when the demo case is chosen
let hwFromDemo = false;
let maxBytes = 2 << 30;
let maxFiles = 20000;
const touched = new Set();
let submitting = false;
let cloudMode = false;  // the AI setting is a cloud mode (Gemini API or a custom cloud endpoint)
let cloudKey = "cloud.notice";
let yearAck = false;    // the user saw the year warning of the server

/* ---- helpers --------------------------------------------------------------- */
function suffixOf(name) {
  const low = name.toLowerCase();
  if (low.endsWith(".nii.gz")) return ".nii.gz";
  const base = low.split("/").pop();
  const i = base.lastIndexOf(".");
  return i > 0 ? base.slice(i) : "";
}
function todayIso() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}
function calcAge(iso) {
  const [y, m, d] = iso.split("-").map(Number);
  const now = new Date();
  let age = now.getFullYear() - y;
  if (now.getMonth() + 1 < m || (now.getMonth() + 1 === m && now.getDate() < d)) age -= 1;
  return age;
}
function val(id) { return ($("#" + id).value || "").trim(); }
function historyText() {
  const chosen = $$("#historyChips .chip[aria-pressed='true']").map((b) => b.dataset.value);
  const other = val("f_history_other");
  return [...chosen, ...(other ? [other] : [])].join("、");
}
function numIn(raw, lo, hi) {
  if (raw === "") return null;
  const v = Number(raw);
  return Number.isFinite(v) && v >= lo && v <= hi ? v : NaN;
}

/* Returns {field: key} for the current values. Same rules as validate_intake(). */
function validate() {
  const err = {};
  const id = val("f_id"), name = val("f_name"), sex = val("f_sex"), birth = val("f_birthdate");
  if (!id) err.id = "id_required"; else if (id.length > LIMITS.id) err.id = "id_long";
  if (!name) err.name = "name_required"; else if (name.length > LIMITS.name) err.name = "name_long";
  if (sex !== "男" && sex !== "女") err.sex = "sex_required";
  if (!birth) err.birthdate = "birthdate_required";
  else if (!/^\d{4}-\d{2}-\d{2}$/.test(birth) || Number.isNaN(Date.parse(birth)) || birth > todayIso()) err.birthdate = "birthdate_bad";
  else {
    const age = calcAge(birth);
    if (age < 18) err.birthdate = "age_min"; else if (age > 120) err.birthdate = "age_max";
  }
  if (Number.isNaN(numIn(val("f_height"), 50, 250))) err.height_cm = "height_bad";
  if (Number.isNaN(numIn(val("f_weight"), 10, 300))) err.weight_kg = "weight_bad";
  const bp = val("f_bp");
  const m = bp.match(/^(\d{2,3})\/(\d{2,3})$/);
  if (!bp) err.bp = "bp_required";
  else if (!m) err.bp = "bp_bad";
  else {
    const s = Number(m[1]), d = Number(m[2]);
    if (!(s >= 60 && s <= 260 && d >= 30 && d <= 160)) err.bp = "bp_range";
    else if (s <= d) err.bp = "bp_order";
  }
  const hr = val("f_hr");
  if (!hr) err.hr = "hr_required";
  else if (!/^\d{2,3}$/.test(hr) || Number(hr) < 20 || Number(hr) > 250) err.hr = "hr_bad";
  const ind = val("f_indication"), hist = historyText();
  if (ind.length > LIMITS.indication) err.indication = "indication_long";
  if (hist.length > LIMITS.history) err.history = "history_long";
  const forms = [id, name].filter((x) => x.length >= 2);
  if (/^\d{4}-\d{2}-\d{2}$/.test(birth)) {
    const [y, mo, d] = birth.split("-");
    forms.push(birth, `${y}/${mo}/${d}`, `${y}${mo}${d}`, `${y}.${mo}.${d}`, `${Number(y)}/${Number(mo)}/${Number(d)}`);
  }
  [["indication", ind], ["history", hist]].forEach(([f, text]) => {
    if (!err[f] && text && forms.some((x) => text.includes(x))) err[f] = "identity_in_text";
  });
  if (cloudShown() && !$("#f_cloud_consent").checked) err.cloud_consent = "cloud_consent";
  return err;
}

/* Shows or clears the inline error of one field. The message stays next to the field. */
function fieldText(key, reasons) {
  if (key === "free_text_year") return t("warn.free_text_year");
  if (key === "free_text_identity") {
    const list = (reasons || []).map((r) => t("ft." + r)).join(t("common.list_sep"));
    return t("err.free_text_identity", { reasons: list });
  }
  return t("err." + key);
}
function setFieldError(field, key, reasons) {
  const box = $(`[data-field="${field}"]`);
  const msg = $("#e_" + field);
  const input = $("#" + FIELD_INPUT[field]);
  if (!msg) return;
  if (key) {
    msg.innerHTML = icon("alert") + `<span>${esc(fieldText(key, reasons))}</span>`;
    msg.dataset.key = key;
    msg.dataset.reasons = (reasons || []).join(",");
  } else {
    msg.textContent = "";
    delete msg.dataset.key;
    delete msg.dataset.reasons;
  }
  if (box) box.classList.toggle("invalid", Boolean(key));
  if (input) input.setAttribute("aria-invalid", String(Boolean(key)));
}

function refreshErrors(all) {
  const err = validate();
  Object.keys(FIELD_INPUT).forEach((f) => {
    if (all || touched.has(f)) setFieldError(f, err[f]);
  });
  updateLiveStatus();
  return err;
}

/* ---- live values ------------------------------------------------------------ */
function updateAge() {
  const birth = val("f_birthdate");
  const el = $("#ageText");
  if (/^\d{4}-\d{2}-\d{2}$/.test(birth) && birth <= todayIso()) {
    el.dataset.i18n = "f.age";
    el.dataset.i18nVars = JSON.stringify({ n: calcAge(birth) });
  } else {
    el.dataset.i18n = "f.adult";
    delete el.dataset.i18nVars;
  }
  applyI18n(el.parentElement);
}
function updateBsa() {
  const h = numIn(val("f_height"), 50, 250), w = numIn(val("f_weight"), 10, 300);
  const ok = typeof h === "number" && typeof w === "number" && !Number.isNaN(h) && !Number.isNaN(w);
  $("#bsaVal").textContent = ok ? fmtNum(Math.sqrt((h * w) / 3600), 2) : t("common.dash");
  $("#h_hw").hidden = !hwFromDemo;
}
function updateCounters() {
  const ind = $("#c_indication"), hist = $("#c_history");
  const n1 = val("f_indication").length, n2 = historyText().length;
  ind.textContent = t("f.indication_count", { n: n1 });
  hist.textContent = t("f.history_count", { n: n2 });
  ind.classList.toggle("over", n1 > LIMITS.indication);
  hist.classList.toggle("over", n2 > LIMITS.history);
  $("#cloudBox").hidden = !cloudShown();
}
/* Gemini mode with free text: the consent box shows and its checkbox is required. */
function cloudShown() {
  return cloudMode && Boolean(val("f_indication") || historyText());
}

function renderChips() {
  const box = $("#historyChips");
  const pressed = new Set($$(".chip[aria-pressed='true']", box).map((b) => b.dataset.value));
  box.innerHTML = HISTORY.map((h) =>
    `<button type="button" class="chip" data-value="${esc(h)}" aria-pressed="${pressed.has(h)}">${esc(t("hist." + h))}</button>`).join("");
}

/* ---- files ------------------------------------------------------------------ */
function fileError() {
  if (demo) return null;
  if (!files.length) return "files_required";
  const sfx = files.map((f) => suffixOf(f.name));
  if (files.length === 1 && !SINGLE.includes(sfx[0])) return "files_type";
  if (files.length > 1 && sfx.some((s) => !DICOM.includes(s))) return "files_type";
  if (files.length > maxFiles) return "files_type";
  if (files.reduce((a, f) => a + f.size, 0) > maxBytes) return "too_large";
  return null;
}
function showFileError(key) {
  const el = $("#e_files");
  el.innerHTML = key ? icon("alert") + `<span>${esc(t("err." + key, { mb: Math.round(maxBytes / 1048576) }))}</span>` : "";
  el.dataset.key = key || "";
}

function renderFiles() {
  syncDicom();
  updateLiveStatus();
  if (fileError() === null) showFileError(null);
  const area = $("#fileArea");
  if (demo) {
    area.innerHTML = `<ul class="files"><li><span class="name"><span class="stem">${esc(t("demo.selected", { case: demo.case }))}</span></span>
      <button type="button" class="btn ghost icon small" id="rmDemo" aria-label="${esc(t("upload.remove", { name: demo.case }))}">${icon("x")}</button></li></ul>`;
    $("#rmDemo").addEventListener("click", () => { clearDemo(); renderFiles(); $("#drop").focus(); });
    return;
  }
  if (!files.length) {
    area.innerHTML = `<p class="empty">${esc(t("upload.empty"))}</p>`;
    return;
  }
  const shown = files.slice(0, 8);
  const total = files.reduce((a, f) => a + f.size, 0);
  area.innerHTML = `<ul class="files">${shown.map((f, i) => {
    const s = suffixOf(f.name), base = f.name.split("/").pop();
    const stem = s ? base.slice(0, base.length - s.length) : base;
    return `<li><span class="name" title="${esc(base)}"><span class="stem">${esc(stem)}</span><span class="ext">${esc(s)}</span></span>
      <span class="size num">${esc(fmtSize(f.size))}</span>
      <button type="button" class="btn ghost icon small" data-rm="${i}" aria-label="${esc(t("upload.remove", { name: base }))}">${icon("x")}</button></li>`;
  }).join("")}</ul>
    <div class="files-sum"><span class="num">${esc(t("upload.count", { n: fmtNum(files.length, 0), size: fmtSize(total) }))}</span>
    <button type="button" class="btn ghost small" id="rmAll">${esc(t("upload.remove_all"))}</button></div>`;
  $$("[data-rm]", area).forEach((b) => b.addEventListener("click", () => {
    files.splice(Number(b.dataset.rm), 1);
    renderFiles();
    $("#drop").focus();
  }));
  $("#rmAll").addEventListener("click", () => { files = []; renderFiles(); $("#drop").focus(); });
}

function addFiles(list) {
  const clean = Array.from(list).filter((f) => !f.name.split("/").pop().startsWith("."));
  if (!clean.length) return;
  clearDemo();
  files = clean.length > 1 || files.length === 0 ? files.concat(clean) : files.concat(clean);
  showFileError(null);
  renderFiles();
}

function clearDemo() {
  if (!demo) return;
  demo = null;
  if (hwFromDemo) {
    hwFromDemo = false;
    updateBsa();
  }
}

/* Reads dropped folders (DataTransferItem entries). */
async function readEntries(entry, out) {
  if (entry.isFile) {
    await new Promise((res) => entry.file((f) => { out.push(f); res(); }, () => res()));
  } else if (entry.isDirectory) {
    const reader = entry.createReader();
    let batch;
    do {
      batch = await new Promise((res) => reader.readEntries(res, () => res([])));
      for (const e of batch) await readEntries(e, out);
    } while (batch.length);
  }
}

async function useDemo() {
  const btn = $("#submitBtn");
  btn.disabled = true;
  try {
    const d = await fetchJson("/api/v1/demo");
    if (!d.available) { showFileError("demo_missing"); return; }
    files = [];
    demo = d;
    if (!val("f_height") && !val("f_weight") && d.height_cm && d.weight_kg) {
      $("#f_height").value = d.height_cm;
      $("#f_weight").value = d.weight_kg;
      hwFromDemo = true;
    }
    showFileError(null);
    renderFiles();
    updateBsa();
  } catch (e) {
    showFormStatus(errText(e));
  } finally {
    btn.disabled = submitting;
  }
}

/* ---- DICOM ED/ES frame picker ---------------------------------------------------
   A DICOM upload (zip or .dcm files) goes to POST /api/v1/uploads first. The server reads the series and returns
   the phase count, the slice count, one mid-slice thumbnail per phase and the automatic ED/ES choice. The user
   confirms or changes the frames (1-based). NIfTI and the demo case skip this step. */
let dicom = null;      // {state, uploadId, series, chosen, frames, ed, es, target, errKey}
let filesSig = "";
let inspectSeq = 0;

function isDicomSelection() {
  if (demo || !files.length) return false;
  return !(files.length === 1 && [".nii", ".nii.gz"].includes(suffixOf(files[0].name)));
}
function selectionSig() {
  return demo ? "demo" : files.map((f) => `${f.name}:${f.size}:${f.lastModified}`).join("|");
}

/* Called after each change of the file list. */
function syncDicom() {
  const sig = selectionSig();
  if (sig === filesSig) return;
  filesSig = sig;
  dropUpload();
  dicom = null;
  if (isDicomSelection() && fileError() === null) inspect(null);
  renderPicker();
}

function dropUpload() {
  if (dicom && dicom.uploadId) {
    fetch("/api/v1/uploads/" + encodeURIComponent(dicom.uploadId), { method: "DELETE" }).catch(() => {});
  }
}

async function inspect(series) {
  const seq = ++inspectSeq;
  const prev = dicom;
  dicom = { ...(prev || {}), state: "loading", errKey: null };
  renderPicker();
  try {
    let d;
    if (series && prev && prev.uploadId) {
      d = await fetchJson(`/api/v1/uploads/${encodeURIComponent(prev.uploadId)}?series=${encodeURIComponent(series)}`);
    } else {
      const fd = new FormData();
      // Fixed names: the original file names never leave the browser.
      files.forEach((f, i) => fd.append("files", f, `f${String(i + 1).padStart(5, "0")}${suffixOf(f.name)}`));
      d = await fetchJson("/api/v1/uploads", { method: "POST", body: fd });
    }
    if (seq !== inspectSeq) return;
    const fr = d.frames;
    const auto = fr && fr.auto;
    dicom = { state: d.chosen ? "ready" : "pick_series", uploadId: d.upload_id, series: d.series || [], chosen: d.chosen,
      frames: fr, ed: auto ? auto.ed : (fr ? 1 : null), es: auto ? auto.es : null, target: "ed", errKey: null };
  } catch (e) {
    if (seq !== inspectSeq) return;
    const key = e.key && hasKey("err." + e.key) ? e.key : (e.code === "INPUT_TOO_LARGE" ? "too_large" : "inspect_failed");
    dicom = { ...(prev || {}), state: "error", errKey: key };
  }
  renderPicker();
  updateLiveStatus();
}

/* Returns {field: key} for the picker. Same rules as the server (_frame_errors in app.py). */
function pickerErrors() {
  if (!isDicomSelection() || fileError() !== null) return {};
  if (!dicom || dicom.state === "loading") return { frames: "inspect_wait" };
  if (dicom.state === "error") return { frames: dicom.errKey || "inspect_failed" };
  if (dicom.state === "pick_series" || !dicom.chosen) return { series_uid: "series_required" };
  const n = dicom.frames.n_phases;
  const err = {};
  const ok = (v) => Number.isInteger(v) && v >= 1 && v <= n;
  if (dicom.ed === null) err.ed_frame = "frame_required"; else if (!ok(dicom.ed)) err.ed_frame = "frame_range";
  if (dicom.es === null) err.es_frame = "frame_required"; else if (!ok(dicom.es)) err.es_frame = "frame_range";
  if (!err.ed_frame && !err.es_frame && dicom.ed === dicom.es) err.es_frame = "frame_same";
  return err;
}

function frameRow(which) {
  const n = dicom.frames.n_phases;
  const v = dicom[which];
  const auto = dicom.frames.auto;
  const isAuto = auto && v === auto[which];
  const label = t(which === "ed" ? "frames.ed" : "frames.es");
  return `<div class="frow">
    <label for="f_${which}">${esc(label)}</label>
    <input type="range" id="r_${which}" min="1" max="${n}" step="1" value="${v === null ? 1 : Math.min(Math.max(v, 1), n)}"
      aria-label="${esc(label)}" aria-describedby="e_${which}_frame">
    <input type="number" id="f_${which}" min="1" max="${n}" step="1" inputmode="numeric" value="${v === null ? "" : v}"
      aria-describedby="e_${which}_frame" aria-invalid="false">
    <span class="tag auto"${isAuto ? "" : " hidden"}>${esc(t("frames.auto"))}</span>
  </div>
  <p class="field-err" id="e_${which}_frame"></p>`;
}

function renderPicker() {
  const box = $("#framePicker");
  if (!isDicomSelection() || !dicom) { box.hidden = true; box.innerHTML = ""; return; }
  box.hidden = false;
  if (dicom.state === "loading") {
    box.innerHTML = `<p class="small">${icon("loader")} ${esc(t("frames.loading"))}</p>`;
    return;
  }
  if (dicom.state === "error") {
    box.innerHTML = `<p class="field-err">${icon("alert")}<span>${esc(t("err." + (dicom.errKey || "inspect_failed")))}</span></p>
      <button type="button" class="btn small" id="reInspect">${icon("refresh")}<span>${esc(t("common.retry"))}</span></button>`;
    $("#reInspect").addEventListener("click", () => inspect(null));
    return;
  }
  const seriesSel = dicom.series.length > 1 ? `<div class="field" data-field="series_uid">
      <label for="f_series">${esc(t("frames.series"))}</label>
      <select id="f_series" aria-describedby="e_series_uid"><option value="">${esc(t("f.sex_choose"))}</option>
      ${dicom.series.map((s) => `<option value="${esc(s.id)}"${s.id === dicom.chosen ? " selected" : ""}>${esc(t("frames.series_opt",
        { id: s.id, p: s.phases, s: s.slices }))}</option>`).join("")}</select>
      <p class="field-err" id="e_series_uid"></p></div>` : "";
  if (!dicom.chosen) {
    box.innerHTML = `<h3>${esc(t("frames.h"))}</h3><p class="small">${esc(t("frames.pick_series"))}</p>${seriesSel}`;
    $("#f_series").addEventListener("change", (e) => { if (e.target.value) inspect(e.target.value); });
    showPickerErrors(false);
    return;
  }
  const fr = dicom.frames;
  const note = !fr.auto ? t("frames.no_auto") : (fr.auto.reliable ? "" : t("frames.auto_unsure"));
  const thumbs = (fr.thumbs || []).map((src, i) => {
    const k = i + 1;
    const marks = [k === dicom.ed ? "ED" : "", k === dicom.es ? "ES" : ""].filter(Boolean).join(" ");
    return `<button type="button" class="thumb${marks ? " on" : ""}" data-k="${k}" aria-label="${esc(t("frames.thumb", { n: k }))}"
      aria-pressed="${Boolean(marks)}"><img src="${esc(src)}" alt=""><span class="k num">${k}</span>${marks ? `<span class="mk">${marks}</span>` : ""}</button>`;
  }).join("");
  box.innerHTML = `<div class="frames-head"><h3>${esc(t("frames.h"))}</h3>
      <span class="small num">${esc(t("frames.counts", { p: fr.n_phases, s: fr.n_slices }))}</span></div>
    ${seriesSel}
    ${frameRow("ed")}${frameRow("es")}
    ${note ? `<p class="hint">${esc(note)}</p>` : ""}
    ${thumbs ? `<div class="strip-head"><span class="small">${esc(t("frames.click"))}</span>
      <div class="seg" role="radiogroup" id="fTarget" aria-label="${esc(t("frames.target"))}">
        <button type="button" role="radio" data-tg="ed" aria-checked="${dicom.target === "ed"}">ED</button>
        <button type="button" role="radio" data-tg="es" aria-checked="${dicom.target === "es"}">ES</button></div></div>
      <div class="strip" role="group" aria-label="${esc(t("frames.strip"))}">${thumbs}</div>` : ""}`;
  if ($("#f_series")) $("#f_series").addEventListener("change", (e) => { if (e.target.value) inspect(e.target.value); });
  ["ed", "es"].forEach((w) => {
    $("#r_" + w).addEventListener("input", (e) => setFrame(w, Number(e.target.value), "r_" + w));
    $("#f_" + w).addEventListener("input", (e) => {
      const raw = e.target.value.trim();
      setFrame(w, raw === "" ? null : Number(raw), "f_" + w);
    });
  });
  $$(".thumb", box).forEach((b) => b.addEventListener("click", () => {
    setFrame(dicom.target, Number(b.dataset.k), null);
    dicom.target = dicom.target === "ed" ? "es" : "ed";
    renderPicker();
    const again = $(`.thumb[data-k="${b.dataset.k}"]`);
    if (again) again.focus();
  }));
  if ($("#fTarget")) {
    $("#fTarget").addEventListener("click", (e) => {
      const b = e.target.closest("[data-tg]");
      if (b) { dicom.target = b.dataset.tg; renderPicker(); $(`#fTarget [data-tg="${dicom.target}"]`).focus(); }
    });
  }
  showPickerErrors(touched.has("frames"));
}

/* Changes one frame without a full redraw while the user drags or types (the focus stays). */
function setFrame(which, v, fromId) {
  dicom[which] = Number.isFinite(v) ? v : null;
  touched.add("frames");
  if (fromId === null) return;
  const other = fromId.startsWith("r_") ? "f_" + which : "r_" + which;
  if (dicom[which] !== null) $("#" + other).value = dicom[which];
  const auto = dicom.frames.auto;
  const tag = $("#" + fromId).parentElement.querySelector(".tag.auto");
  tag.hidden = !(auto && dicom[which] === auto[which]);
  $$(".thumb", $("#framePicker")).forEach((b) => {
    const k = Number(b.dataset.k);
    const marks = [k === dicom.ed ? "ED" : "", k === dicom.es ? "ES" : ""].filter(Boolean).join(" ");
    b.classList.toggle("on", Boolean(marks));
    b.setAttribute("aria-pressed", String(Boolean(marks)));
    const mk = $(".mk", b);
    if (marks && !mk) b.insertAdjacentHTML("beforeend", `<span class="mk">${marks}</span>`);
    else if (mk && marks) mk.textContent = marks;
    else if (mk) mk.remove();
  });
  showPickerErrors(true);
  updateLiveStatus();
}

function showPickerErrors(show) {
  const err = show ? pickerErrors() : {};
  const n = dicom && dicom.frames ? dicom.frames.n_phases : 0;
  ["series_uid", "ed_frame", "es_frame"].forEach((f) => {
    const el = $("#e_" + f);
    if (!el) return;
    const key = err[f];
    el.innerHTML = key ? icon("alert") + `<span>${esc(t("err." + key, { n }))}</span>` : "";
    const input = f === "series_uid" ? $("#f_series") : $("#f_" + f.replace("_frame", ""));
    if (input) input.setAttribute("aria-invalid", String(Boolean(key)));
  });
}

/* ---- form status (submit errors) --------------------------------------------- */
let statusIsCount = false;
function showFormStatus(text, isCount) {
  const box = $("#formStatus");
  statusIsCount = Boolean(text && isCount);
  if (!text) { box.hidden = true; box.textContent = ""; return; }
  box.innerHTML = icon("alert") + `<span>${esc(text)}</span>`;
  box.hidden = false;
}
/* After a failed submit, keep the error count in step with the fields; hide it at zero. */
function updateLiveStatus() {
  if (!statusIsCount) return;
  const n = Object.keys(validate()).length + (fileError() ? 1 : 0) + Object.keys(pickerErrors()).length;
  showFormStatus(n ? t("err.fix_fields", { n }) : null, true);
}

/* ---- clear with undo -------------------------------------------------------- */
function snapshot() {
  const values = {};
  Object.values(FIELD_INPUT).forEach((id) => { values[id] = $("#" + id).value; });
  return { values, consent: $("#f_cloud_consent").checked, chips: $$("#historyChips .chip[aria-pressed='true']").map((b) => b.dataset.value),
    files: files.slice(), demo, hwFromDemo, dicom, filesSig };
}
function restore(snap) {
  Object.entries(snap.values).forEach(([id, v]) => { $("#" + id).value = v; });
  $("#f_cloud_consent").checked = snap.consent;
  $$("#historyChips .chip").forEach((b) => b.setAttribute("aria-pressed", String(snap.chips.includes(b.dataset.value))));
  files = snap.files; demo = snap.demo; hwFromDemo = snap.hwFromDemo; dicom = snap.dicom; filesSig = snap.filesSig;
  renderFiles(); renderPicker(); updateAge(); updateBsa(); updateCounters();
}
function clearAll() {
  const snap = snapshot();
  Object.values(FIELD_INPUT).forEach((id) => { if (id !== "f_cloud_consent") $("#" + id).value = ""; });
  $$("#historyChips .chip").forEach((b) => b.setAttribute("aria-pressed", "false"));
  $("#f_cloud_consent").checked = false;
  files = []; demo = null; hwFromDemo = false; yearAck = false; dicom = null; filesSig = ""; inspectSeq += 1;
  touched.clear();
  Object.keys(FIELD_INPUT).forEach((f) => setFieldError(f, null));
  showFileError(null);
  showFormStatus(null);
  renderFiles(); renderPicker(); updateAge(); updateBsa(); updateCounters();
  showSnack(t("snack.cleared"), () => restore(snap));
}

/* ---- submit ------------------------------------------------------------------ */
function setBusy(busy) {
  submitting = busy;
  const btn = $("#submitBtn");
  btn.disabled = busy;
  btn.dataset.i18n = busy ? "btn.submitting" : "btn.submit";
  btn.textContent = t(btn.dataset.i18n);
}

async function submit(ev) {
  ev.preventDefault();
  if (submitting) return;
  showFormStatus(null);
  const err = refreshErrors(true);
  Object.keys(FIELD_INPUT).forEach((f) => touched.add(f));
  const fileKey = fileError();
  showFileError(fileKey);
  touched.add("frames");
  const perr = pickerErrors();
  if (perr.frames) showFileError(perr.frames);
  showPickerErrors(true);
  const n = Object.keys(err).length + (fileKey ? 1 : 0) + Object.keys(perr).length;
  if (n) {
    showFormStatus(t("err.fix_fields", { n }), true);
    const first = Object.keys(FIELD_INPUT).find((f) => err[f]);
    const pick = perr.series_uid ? $("#f_series") : perr.ed_frame ? $("#f_ed") : perr.es_frame ? $("#f_es") : null;
    (first ? $("#" + FIELD_INPUT[first]) : (pick || $("#drop"))).focus();
    return;
  }
  const fd = new FormData();
  ["id", "name", "sex", "birthdate", "height_cm", "weight_kg", "bp", "hr", "indication"].forEach((f) => {
    fd.append(f, val(FIELD_INPUT[f]));
  });
  fd.append("history", historyText());
  if (cloudShown() && $("#f_cloud_consent").checked) {
    fd.append("cloud_consent", "1");
    if (yearAck) fd.append("year_ack", "1");
  }
  if (demo) {
    fd.append("demo", "1");
    if (hwFromDemo) fd.append("hw_source", "info_cfg");
  } else if (isDicomSelection()) {
    // The DICOM files are on the server already (inspect step). Send the choice only.
    fd.append("upload_id", dicom.uploadId);
    fd.append("series_uid", dicom.chosen);
    fd.append("ed_frame", String(dicom.ed));
    fd.append("es_frame", String(dicom.es));
  } else {
    // Fixed names: the original file names never leave the browser.
    files.forEach((f, i) => fd.append("files", f, `f${String(i + 1).padStart(5, "0")}${suffixOf(f.name)}`));
  }
  setBusy(true);
  try {
    const r = await fetchJson("/api/v1/cases", { method: "POST", body: fd });
    rememberCase(r.case_id);
    location.assign(r.result_url);
  } catch (e) {
    setBusy(false);
    if (e.code === "CONFIRM_YEAR" && e.fields) {
      // A year alone may go after the user sees the warning. The next submit sends year_ack.
      Object.entries(e.fields).forEach(([f, v]) => setFieldError(f, v.key));
      yearAck = true;
      showFormStatus(t("warn.free_text_year"));
      const first = FREE_TEXT.find((f) => e.fields[f]);
      if (first) $("#" + FIELD_INPUT[first]).focus();
    } else if (e.fields) {
      Object.entries(e.fields).forEach(([f, v]) => {
        touched.add(f);
        if (["series_uid", "ed_frame", "es_frame"].includes(f)) {
          const el = $("#e_" + f);
          if (el) el.innerHTML = icon("alert") + `<span>${esc(t("err." + v.key, v.params || {}))}</span>`;
        } else setFieldError(f, v.key, v.reasons);
      });
      showFormStatus(t("err.fix_fields", { n: Object.keys(e.fields).length }));
      const first = Object.keys(FIELD_INPUT).find((f) => e.fields[f]);
      if (first) $("#" + FIELD_INPUT[first]).focus();
    } else if (e.code === "UPLOAD_MISSING") {
      dicom = null; filesSig = "";
      renderFiles();
      showFormStatus(t("err.upload_missing"));
    } else if (e.code === "UNSUPPORTED_FILE_TYPE" || e.code === "INPUT_TOO_LARGE" || e.code === "TOO_MANY_FILES") {
      showFileError(e.code === "INPUT_TOO_LARGE" ? "too_large" : "files_type");
      showFormStatus(errText(e));
    } else {
      showFormStatus(errText(e));
    }
  }
}

/* ---- wiring ------------------------------------------------------------------ */
document.addEventListener("DOMContentLoaded", () => {
  $("#dropIcon").innerHTML = icon("upload");
  $("#icFiles").innerHTML = icon("file");
  $("#icFolder").innerHTML = icon("folder");
  $("#f_birthdate").max = todayIso();
  renderChips();
  renderFiles();
  updateAge(); updateBsa(); updateCounters();
  const types = () => { $("#upTypes").textContent = t("upload.types", { mb: fmtNum(Math.round(maxBytes / 1048576), 0) }); };
  types();
  fetchJson("/api/v1/intake/options").then((o) => {
    maxBytes = o.max_bytes; maxFiles = o.max_files; window.cmrMaxMb = Math.round(maxBytes / 1048576); types();
  }).catch(() => {});
  fetchJson("/api/v1/settings").then((s) => {
    cloudMode = Boolean(s.cloud);
    cloudKey = s.mode === "custom" ? "cloud.notice_custom" : "cloud.notice";
    $("#cloudNotice").dataset.i18n = cloudKey;
    $("#cloudNotice").textContent = t(cloudKey);
    updateCounters();
  }).catch(() => {});
  wireInfoTip();

  Object.entries(FIELD_INPUT).forEach(([field, id]) => {
    const el = $("#" + id);
    el.addEventListener("blur", () => { if (el.value.trim()) touched.add(field); refreshErrors(false); });
    el.addEventListener("input", () => {
      if (field === "height_cm" || field === "weight_kg") { hwFromDemo = false; updateBsa(); }
      if (field === "birthdate") updateAge();
      if (FREE_TEXT.includes(field)) yearAck = false;
      updateCounters();
      if (touched.has(field)) refreshErrors(false);
    });
    el.addEventListener("change", () => { touched.add(field); if (field === "birthdate") updateAge(); refreshErrors(false); });
  });
  // Enter in a text field must not submit while an IME composes a character.
  $("#intakeForm").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.isComposing || e.keyCode === 229)) e.preventDefault();
  });
  $("#historyChips").addEventListener("click", (e) => {
    const b = e.target.closest(".chip");
    if (!b) return;
    b.setAttribute("aria-pressed", String(b.getAttribute("aria-pressed") !== "true"));
    touched.add("history");
    yearAck = false;
    updateCounters();
    refreshErrors(false);
  });

  const drop = $("#drop");
  drop.addEventListener("click", () => $("#fileInput").click());
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#fileInput").click(); }
  });
  ["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((n) => drop.addEventListener(n, () => drop.classList.remove("over")));
  drop.addEventListener("drop", async (e) => {
    e.preventDefault();
    const items = Array.from(e.dataTransfer.items || []);
    const entries = items.map((it) => it.webkitGetAsEntry && it.webkitGetAsEntry()).filter(Boolean);
    if (entries.some((en) => en.isDirectory)) {
      const out = [];
      for (const en of entries) await readEntries(en, out);
      addFiles(out);
    } else {
      addFiles(e.dataTransfer.files);
    }
  });
  $("#pickFiles").addEventListener("click", () => $("#fileInput").click());
  $("#pickFolder").addEventListener("click", () => $("#folderInput").click());
  $("#fileInput").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  $("#folderInput").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  $("#demoBtn").addEventListener("click", useDemo);
  $("#clearBtn").addEventListener("click", clearAll);
  $("#intakeForm").addEventListener("submit", submit);
});

/* Info icon beside the title: the tip shows after 2.5 s of hover or keyboard focus; it hides on leave or blur. */
function wireInfoTip() {
  const btn = $("#infoBtn"), tip = $("#infoTip");
  btn.innerHTML = icon("info");
  let timer = null;
  const show = () => { clearTimeout(timer); timer = setTimeout(() => { tip.hidden = false; }, 2500); };
  const hide = () => { clearTimeout(timer); tip.hidden = true; };
  btn.addEventListener("mouseenter", show);
  btn.addEventListener("mouseleave", hide);
  btn.addEventListener("focus", show);
  btn.addEventListener("blur", hide);
  btn.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
}

/* Language change: rebuild the texts that the script made. */
document.addEventListener("cmr:lang", () => {
  renderChips();
  renderFiles();
  renderPicker();
  $("#infoBtn").innerHTML = icon("info");
  updateAge(); updateBsa(); updateCounters();
  $("#upTypes").textContent = t("upload.types", { mb: fmtNum(Math.round(maxBytes / 1048576), 0) });
  Object.keys(FIELD_INPUT).forEach((f) => {
    const msg = $("#e_" + f);
    if (msg && msg.dataset.key) setFieldError(f, msg.dataset.key, (msg.dataset.reasons || "").split(",").filter(Boolean));
  });
  const fk = $("#e_files").dataset.key;
  if (fk) showFileError(fk);
  setBusy(submitting);
});
