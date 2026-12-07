"""Flask app: intake, settings and result pages plus the JSON API. Research use only.

Identity rule: the intake takes MRN, name and birth date for the report. They stay in memory until the report
of the case is written and go into the report files only (never into job.json, run_log.json, a log line, a path
or an LLM prompt). Upload file names are replaced by fixed names before they touch the disk.
Case ids are random and not guessable.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Callable

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

from cmr.paths import PROJECT_ROOT
from cmr.web import settings as st
from cmr.web.freetext import cloud_gate
from cmr.web.intake import HISTORY_OPTIONS, IntakeError, validate_intake
from cmr.web.inspect import InspectError, inspect_dicom, model_auto_fn
from cmr.web.jobs import RESULT_FILES, CaseBusyError, JobRunner, QueueFullError, progress, valid_case_id

logger = logging.getLogger("cmr.web")

WEB_DIR = PROJECT_ROOT / "web"
PAGES = {"/": "intake.html", "/settings": "settings.html", "/result": "result.html"}
SINGLE_SUFFIXES = (".zip", ".dcm", ".ima", ".nii", ".nii.gz")
DICOM_SUFFIXES = (".dcm", ".ima", "")
SERIES_LABEL_RE = re.compile(r"^s-[0-9a-f]{6}$")
INSPECT_WAIT_S = 120.0  # an inspect waits this long for a running job to free the model, then skips the auto choice
FIGURES = ("aha17.png", "mask_overlay.png", "volume_curve.png", "montage_ed_es.png")
ACDC_ID_RE = re.compile(r"^patient\d{3}$")
PAGE_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
REPORT_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; sandbox"


def _err(code: str, message: str, http: int) -> tuple[Response, int]:
    return jsonify({"error": {"code": code, "message": message}}), http


def _suffix(name: str) -> str:
    low = name.lower()
    if low.endswith(".nii.gz"):
        return ".nii.gz"
    return Path(low).suffix


def _settings_err(exc: Any, http: int) -> tuple[Response, int]:
    body = {"code": "BAD_SETTINGS" if http == 400 else "PROVIDER_UNREACHABLE", "message": str(exc),
            "key": exc.key, "params": exc.params}
    return jsonify({"error": body}), http


def _info_cfg(path: Path) -> dict[str, float]:
    """Reads Height and Weight of an ACDC Info.cfg (demo case only)."""
    out: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        key, _, val = line.partition(":")
        if key.strip() in ("Height", "Weight"):
            try:
                out["height_cm" if key.strip() == "Height" else "weight_kg"] = round(float(val), 1)
            except ValueError:
                pass
    return out


class Resources:
    """Loads the model files and the RAG index once and keeps them for the next runs."""

    def __init__(self, diagnose_config: dict[str, Any]) -> None:
        from cmr.config import load_config
        from cmr.paths import get_paths

        self.config = diagnose_config
        self.pipeline_config = load_config()
        paths = get_paths()
        infer = self.pipeline_config.get("infer", {})
        dis = self.pipeline_config.get("disease", {})
        self.checkpoint = paths.checkpoint_dir / str(infer.get("default_checkpoint", "unet2d-final-s43.pt"))
        clf = paths.checkpoint_dir / str(dis.get("default_classifier", "disease-classifier.joblib"))
        self.classifier = clf if clf.is_file() else None
        self._predictor = None
        self._index = None
        self._lock = threading.Lock()

    def __call__(self, use_ai: bool) -> dict[str, Any]:
        from cmr.diagnose.flow import _load_index
        from cmr.pipeline import _resolve_predictor
        from cmr.utils.device import get_device_config

        with self._lock:
            if self._predictor is None:
                if not self.checkpoint.is_file():
                    raise FileNotFoundError("CHECKPOINT_MISSING")
                self._predictor = _resolve_predictor(None, self.checkpoint, get_device_config(None), 8)
            if self._index is None:
                idx_dir = Path(self.config.get("index_dir", "data/rag/index"))
                idx_dir = idx_dir if idx_dir.is_absolute() else PROJECT_ROOT / idx_dir
                try:
                    self._index = _load_index(idx_dir, self.config, None)
                except FileNotFoundError:
                    self._index = None  # run_diagnose records INDEX_MISSING in the report
        return {
            "config": self.config, "pipeline_config": self.pipeline_config, "checkpoint": self.checkpoint,
            "classifier": self.classifier, "predictor": self._predictor, "vector_index": self._index,
        }


def create_app(
    *,
    cases_dir: Path | str | None = None,
    settings_path: Path | str | None = None,
    acdc_dir: Path | str | None = None,
    demo_case: str | None = None,
    diagnose_fn: Callable[..., dict[str, Any]] | None = None,
    resources: Callable[[bool], dict[str, Any]] | None = None,
    diagnose_config: dict[str, Any] | None = None,
    arms_config: dict[str, Any] | None = None,
    generate_fn: Callable[..., dict[str, Any]] | None = None,
) -> Flask:
    """Builds the app. Tests pass a fake diagnose_fn and resources; production uses run_diagnose."""
    from cmr.diagnose.flow import load_diagnose_config
    from cmr.rag.run import load_arms_config

    dcfg = diagnose_config if diagnose_config is not None else load_diagnose_config()
    if arms_config is None:
        arms_path = Path(dcfg.get("arms_config", "configs/rag_arms.yaml"))
        arms_config = load_arms_config(arms_path if arms_path.is_absolute() else PROJECT_ROOT / arms_path)
    arms = arms_config
    template_model = ((arms.get("arms") or {}).get(st.TEMPLATE_ARM) or {}).get("model")

    cases = Path(cases_dir or os.environ.get("CMR_WEB_CASES") or PROJECT_ROOT / "outputs" / "web" / "cases")
    store = st.SettingsStore(
        settings_path or os.environ.get("CMR_WEB_SETTINGS") or PROJECT_ROOT / "outputs" / "web" / "settings.json",
        template_model
    )
    acdc_root = Path(acdc_dir or os.environ.get("ACDC_DIR") or PROJECT_ROOT / "data" / "ACDC")
    demo_id = demo_case or os.environ.get("CMR_WEB_DEMO_CASE") or "patient001"
    if not ACDC_ID_RE.fullmatch(demo_id):
        raise ValueError("CMR_WEB_DEMO_CASE must look like patient001")

    if diagnose_fn is None:
        from cmr.diagnose import run_diagnose as diagnose_fn
    if resources is None:
        resources = Resources(dcfg)

    def llm_setup() -> dict[str, Any]:
        cur = store.load()
        arm = st.build_arm(cur, arms)
        return {
            "mode": cur["mode"], "model": None if arm is None else arm["model"], "arm_name": st.arm_name_for(cur),
            "arm": arm, "arms": arms, "client_factory": st.make_client_factory(cur), "cloud": st.is_cloud(cur),
            "deadline_s": None if arm is None else st.deadline_of(cur),
            "max_tokens": None if arm is None else st.max_tokens_of(cur),
        }

    idx = Path(dcfg.get("index_dir", "data/rag/index"))
    index_dir = idx if idx.is_absolute() else PROJECT_ROOT / idx
    infer_lock = threading.Lock()
    runner = JobRunner(cases, diagnose_fn=diagnose_fn, resources=resources, llm_setup=llm_setup,
                       generate_fn=generate_fn, index_dir=index_dir, infer_lock=infer_lock)
    input_cfg = dcfg.get("input") or {}
    max_bytes = int(input_cfg.get("max_bytes", 2 << 30))
    max_files = int(input_cfg.get("max_files", 20000))

    app = Flask(__name__, static_folder=str(WEB_DIR / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = max_bytes + (1 << 20)  # room for the form fields
    app.extensions["cmr_runner"] = runner
    app.extensions["cmr_settings"] = store

    def demo_dir() -> Path | None:
        for split in ("training", "testing"):
            path = acdc_root / split / demo_id
            if (path / "Info.cfg").is_file():
                return path
        return None

    @app.after_request
    def _headers(resp: Response) -> Response:
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Content-Security-Policy", PAGE_CSP)
        if request.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.errorhandler(413)
    def _too_large(_e: Any):
        return _err("INPUT_TOO_LARGE", f"上傳檔案超過上限（{max_bytes // (1 << 20)} MB）", 413)

    @app.errorhandler(404)
    def _not_found(_e: Any):
        if request.path.startswith("/api/"):
            return _err("NOT_FOUND", "找不到資料", 404)
        return Response("找不到頁面", status=404, mimetype="text/plain")

    @app.errorhandler(500)
    def _server_error(_e: Any):
        return _err("SERVER_ERROR", "伺服器內部錯誤", 500)

    # ---- pages ---------------------------------------------------------

    def _page(name: str) -> Response:
        resp = send_from_directory(WEB_DIR / "pages", name, mimetype="text/html")
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    for route, fname in PAGES.items():
        app.add_url_rule(route, endpoint=f"page_{fname}", view_func=lambda fname=fname: _page(fname))

    @app.get("/healthz")
    def healthz():
        return jsonify({"ok": True})

    # ---- settings ------------------------------------------------------

    @app.get("/api/v1/settings")
    def get_settings():
        return jsonify(st.public_view(store.load()))

    @app.put("/api/v1/settings")
    def put_settings():
        body = request.get_json(silent=True)
        try:
            new = store.update(body if isinstance(body, dict) else {})
        except st.SettingsError as exc:
            return _settings_err(exc, 400)
        return jsonify(st.public_view(new))

    def _draft(require_model: bool = True) -> dict[str, Any]:
        body = request.get_json(silent=True)
        return st.merge_update(store.load(), body if isinstance(body, dict) else {}, require_ack=False,
                               require_model=require_model)

    @app.post("/api/v1/settings/test")
    def test_settings():
        try:
            draft = _draft()
        except st.SettingsError as exc:
            return jsonify({"ok": False, "message": str(exc), "key": exc.key, "params": exc.params})
        return jsonify(st.check_connection(draft, arms))

    @app.post("/api/v1/settings/models")
    def list_models_draft():
        """Returns the model list for the values on the page.

        A key typed but not saved yet travels in the body, never in the URL.
        """
        try:
            draft = _draft(require_model=False)
        except st.SettingsError as exc:
            return _settings_err(exc, 400)
        if draft["mode"] == "none":
            return jsonify({"mode": "none", "models": []})
        try:
            models = st.list_models(draft, arms)
        except st.SettingsError as exc:
            return _settings_err(exc, 502)
        return jsonify({"mode": draft["mode"], "models": models})

    @app.get("/api/v1/settings/models")
    def list_models():
        cur = store.load()
        mode = request.args.get("mode", cur["mode"])
        if mode not in st.MODES:
            return _err("BAD_SETTINGS", "模式不正確", 400)
        cur["mode"] = mode
        if mode == "none":
            return jsonify({"mode": mode, "models": []})
        for name in ("omlx", "ollama"):
            url = request.args.get(f"{name}_base_url")
            if url and name == mode:
                cur[name]["base_url"] = url.strip()
                try:
                    st.check_local_url(url.strip().rstrip("/") + ("/v1" if name == "ollama" else ""), f"{name} 網址")
                except st.SettingsError as exc:
                    return _settings_err(exc, 400)
        try:
            models = st.list_models(cur, arms)
        except st.SettingsError as exc:
            return _settings_err(exc, 502)
        return jsonify({"mode": mode, "models": models})

    # ---- demo ----------------------------------------------------------

    @app.get("/api/v1/demo")
    def demo_info():
        path = demo_dir()
        if path is None:
            return jsonify({"available": False})
        cfg = _info_cfg(path / "Info.cfg")
        return jsonify({"available": True, "case": demo_id, **cfg})

    @app.get("/api/v1/intake/options")
    def intake_options():
        return jsonify({"history": list(HISTORY_OPTIONS), "max_bytes": max_bytes, "max_files": max_files})

    # ---- cases ---------------------------------------------------------

    @app.post("/api/v1/cases")
    def create_case():
        try:
            intake = validate_intake(request.form)
        except IntakeError as exc:
            return jsonify({"error": {"code": "BAD_INPUT", "message": "表單有欄位需要修正", "fields": exc.as_json()}}), 400
        gate = cloud_gate(intake, request.form, st.is_cloud(store.load()))
        if gate is not None:
            return jsonify({"error": gate}), 400
        use_demo = request.form.get("demo") == "1"
        if use_demo and request.form.get("hw_source") == "info_cfg":
            intake["hw_from_demo"] = True  # the browser copied height and weight from Info.cfg unchanged
        files = [f for f in request.files.getlist("files") if f and f.filename]
        upload_id = (request.form.get("upload_id") or "").strip()
        if upload_id:
            if use_demo or files:
                return _err("BAD_INPUT", "影像只能擇一：示範病例、已讀取的 DICOM 或上傳檔案", 400)
            return _submit_upload(upload_id, intake)
        if use_demo and files:
            return _err("BAD_INPUT", "示範病例與上傳檔案只能擇一", 400)
        if not use_demo and not files:
            return _err("BAD_INPUT", "請選擇影像檔案", 400)
        if len(files) > max_files:
            return _err("TOO_MANY_FILES", "檔案數量超過上限", 400)
        if files:
            suffixes = [_suffix(f.filename) for f in files]
            if len(files) == 1 and suffixes[0] not in SINGLE_SUFFIXES and suffixes[0] != "":
                return _err("UNSUPPORTED_FILE_TYPE", "只接受 .zip、.dcm、.ima、.nii、.nii.gz", 400)
            if len(files) > 1 and any(s not in DICOM_SUFFIXES for s in suffixes):
                return _err("UNSUPPORTED_FILE_TYPE", "多個檔案時只接受 DICOM（.dcm、.ima 或無副檔名）；其他格式請一次上傳一個檔案或壓縮成 zip", 400)
        demo_path = None
        if use_demo:
            demo_path = demo_dir()
            if demo_path is None:
                return _err("DEMO_MISSING", "沒有可用的示範病例", 404)

        case_id, in_dir = runner.new_case()
        try:
            if demo_path is not None:
                input_path, kind = demo_path, "demo"
            elif len(files) == 1 and suffixes[0] in (".zip", ".nii", ".nii.gz"):
                input_path, kind = in_dir / f"upload{suffixes[0]}", suffixes[0].lstrip(".")
                files[0].save(input_path)
            else:
                # DICOM: fixed names in a folder. The original names never touch the disk.
                series = in_dir / "series"
                series.mkdir()
                for i, f in enumerate(files, 1):
                    f.save(series / f"{i:05d}.dcm")
                input_path, kind = series, "dicom"
            total = sum(p.stat().st_size for p in in_dir.rglob("*") if p.is_file())
            if total > max_bytes:
                runner.discard(case_id)
                return _err("INPUT_TOO_LARGE", "上傳檔案超過上限", 413)
            job = runner.submit(case_id, input_path, input_kind=kind, intake=intake)
        except QueueFullError:
            runner.discard(case_id)
            return _err("QUEUE_FULL", "目前已有分析在執行與排隊，請稍後再送出", 429)
        except Exception:  # noqa: BLE001 - never echo a path or a stack trace
            runner.discard(case_id)
            logger.error("case submit failed: %s", "SAVE_FAILED")
            return _err("SAVE_FAILED", "儲存上傳檔案失敗", 500)
        return jsonify({"case_id": case_id, "status": job["status"], "result_url": f"/result?case={case_id}"}), 202

    def _frame_errors(meta: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Checks series_uid, ed_frame and es_frame of the form against the inspected upload."""
        series = (request.form.get("series_uid") or "").strip()
        known = {r["id"]: r for r in meta.get("series") or []}
        if not SERIES_LABEL_RE.fullmatch(series) or series not in known or series != meta.get("chosen"):
            return {"series_uid": {"key": "series_required", "message": "請選擇序列"}}, {}
        n = int(meta.get("n_phases") or 0)
        errs: dict[str, Any] = {}
        vals: dict[str, int] = {}
        for name in ("ed_frame", "es_frame"):
            raw = (request.form.get(name) or "").strip()
            if not re.fullmatch(r"\d{1,4}", raw) or not 1 <= int(raw) <= n:
                errs[name] = {"key": "frame_range", "message": f"幀數需介於 1 與 {n}", "params": {"n": n}}
            else:
                vals[name] = int(raw)
        if not errs and vals["ed_frame"] == vals["es_frame"]:
            errs["es_frame"] = {"key": "frame_same", "message": "ED 與 ES 不可為同一幀"}
        if errs:
            return errs, {}
        return None, {"series_uid": series, **vals, "source": "user", "auto": meta.get("auto")}

    def _submit_upload(upload_id: str, intake: dict[str, Any]):
        try:
            udir = runner.upload_dir(upload_id)
        except ValueError:
            return _err("UPLOAD_MISSING", "找不到已讀取的影像，請重新選擇檔案", 404)
        meta_file = udir / "meta.json"
        if not meta_file.is_file():
            return _err("UPLOAD_MISSING", "找不到已讀取的影像，請重新選擇檔案", 404)

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        errs, frames = _frame_errors(meta)
        if errs:
            return jsonify({"error": {"code": "BAD_INPUT", "message": "表單有欄位需要修正", "fields": errs}}), 400
        case_id, in_dir = runner.new_case()
        try:
            src = udir / meta["input_name"]
            input_path = in_dir / meta["input_name"]
            shutil.move(str(src), str(input_path))
            shutil.rmtree(udir, ignore_errors=True)
            job = runner.submit(case_id, input_path, input_kind="dicom", intake=intake, frames=frames)
        except QueueFullError:
            # Gives the upload back, so the user can submit again later without a new upload.
            if (in_dir / meta["input_name"]).exists() and udir.is_dir():
                shutil.move(str(in_dir / meta["input_name"]), str(udir / meta["input_name"]))
            runner.discard(case_id)
            return _err("QUEUE_FULL", "目前已有分析在執行與排隊，請稍後再送出", 429)
        except Exception:  # noqa: BLE001 - never echo a path or a stack trace
            runner.discard(case_id)
            logger.error("case submit failed: %s", "SAVE_FAILED")
            return _err("SAVE_FAILED", "儲存上傳檔案失敗", 500)
        return jsonify({"case_id": case_id, "status": job["status"], "result_url": f"/result?case={case_id}"}), 202

    # ---- DICOM inspect (ED/ES choice) -----------------------------------------

    def _auto_fn():
        try:
            res = resources(False)
        except Exception:  # noqa: BLE001 - no model: the user chooses without an automatic choice
            return None
        predictor = res.get("predictor") if isinstance(res, dict) else None
        if predictor is None:
            return None
        auto = model_auto_fn(predictor)

        def locked(vol, series):
            if not infer_lock.acquire(timeout=INSPECT_WAIT_S):
                return None
            try:
                return auto(vol, series)
            finally:
                infer_lock.release()

        return locked

    def _inspect(udir: Path, meta: dict[str, Any], series: str | None):

        try:
            out = inspect_dicom(udir / meta["input_name"], series=series, auto_fn=_auto_fn())
        except InspectError as exc:
            return None, (jsonify({"error": {"code": exc.code, "message": str(exc), "key": "inspect_" + exc.code.lower()}}), 400)
        frames = out["frames"] or {}
        meta.update(series=out["series"], chosen=out["chosen"], n_phases=frames.get("n_phases"),
                    auto=frames.get("auto"))
        (udir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return out, None

    @app.post("/api/v1/uploads")
    def create_upload():
        """Saves a DICOM upload (zip or files) and inspects it. Identity fields are not part of this request."""

        files = [f for f in request.files.getlist("files") if f and f.filename]
        if not files:
            return _err("BAD_INPUT", "請選擇影像檔案", 400)
        if len(files) > max_files:
            return _err("TOO_MANY_FILES", "檔案數量超過上限", 400)
        suffixes = [_suffix(f.filename) for f in files]
        if len(files) == 1 and suffixes[0] not in (".zip", ".dcm", ".ima", ""):
            return _err("UNSUPPORTED_FILE_TYPE", "只有 DICOM（.zip、.dcm、.ima）需要選擇幀", 400)
        if len(files) > 1 and any(sx not in DICOM_SUFFIXES for sx in suffixes):
            return _err("UNSUPPORTED_FILE_TYPE", "多個檔案時只接受 DICOM（.dcm、.ima 或無副檔名）", 400)
        upload_id, udir = runner.new_upload()
        try:
            if len(files) == 1 and suffixes[0] == ".zip":
                name = "upload.zip"
                files[0].save(udir / name)
            else:
                name = "series"
                (udir / name).mkdir()
                for i, f in enumerate(files, 1):
                    f.save(udir / name / f"{i:05d}.dcm")
            total = sum(x.stat().st_size for x in udir.rglob("*") if x.is_file())
            if total > max_bytes:
                shutil.rmtree(udir, ignore_errors=True)
                return _err("INPUT_TOO_LARGE", "上傳檔案超過上限", 413)
        except Exception:  # noqa: BLE001
            shutil.rmtree(udir, ignore_errors=True)
            logger.error("upload failed: %s", "SAVE_FAILED")
            return _err("SAVE_FAILED", "儲存上傳檔案失敗", 500)
        meta = {"input_name": name}
        (udir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        out, err = _inspect(udir, meta, None)
        if err is not None:
            shutil.rmtree(udir, ignore_errors=True)
            return err
        return jsonify({"upload_id": upload_id, **out}), 201

    @app.get("/api/v1/uploads/<upload_id>")
    def inspect_upload(upload_id: str):
        """Inspects one series of a saved upload (the user picked it from the series list)."""

        series = (request.args.get("series") or "").strip()
        if not SERIES_LABEL_RE.fullmatch(series):
            return _err("BAD_INPUT", "序列不正確", 400)
        try:
            udir = runner.upload_dir(upload_id)
        except ValueError:
            abort(404)
        meta_file = udir / "meta.json"
        if not meta_file.is_file():
            abort(404)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if series not in {r["id"] for r in meta.get("series") or []}:
            return _err("SERIES_NOT_FOUND", "找不到選擇的序列", 400)
        os.utime(udir)  # keep the upload while the user works on it
        out, err = _inspect(udir, meta, series)
        if err is not None:
            return err
        return jsonify({"upload_id": upload_id, **out})

    @app.delete("/api/v1/uploads/<upload_id>")
    def delete_upload(upload_id: str):
        try:
            shutil.rmtree(runner.upload_dir(upload_id), ignore_errors=True)
        except ValueError:
            abort(404)
        return jsonify({"deleted": True})

    # ---- case list (record number, date, status only) -------------------------

    @app.get("/api/v1/cases")
    def list_cases():
        query = (request.args.get("q") or "")[:64]
        rows = runner.list_cases(query)
        return jsonify({"cases": [{k: r[k] for k in ("case_id", "record", "created_at", "status")} for r in rows]})

    @app.delete("/api/v1/cases")
    def delete_all_cases():
        body = request.get_json(silent=True) or {}
        if body.get("confirm") != "all":
            return _err("BAD_INPUT", "刪除全部病例需要確認", 400)
        return jsonify(runner.delete_all())

    @app.delete("/api/v1/cases/<case_id>")
    def delete_case(case_id: str):
        if not valid_case_id(case_id):
            abort(404)
        try:
            runner.delete_case(case_id)
        except KeyError:
            abort(404)
        except CaseBusyError:
            return _err("CASE_BUSY", "這個病例正在分析，完成後才能刪除", 409)
        return jsonify({"deleted": True})

    def _job_or_404(case_id: str) -> dict[str, Any]:
        if not valid_case_id(case_id):
            abort(404)
        job = runner.get(case_id)
        if job is None:
            abort(404)
        return job

    @app.get("/api/v1/cases/<case_id>")
    def case_status(case_id: str):
        job = _job_or_404(case_id)
        out = {k: job.get(k) for k in ("case_id", "status", "input_kind", "created_at", "started_at", "finished_at",
                                       "seconds", "llm", "steps", "expected_steps", "report_status", "module5_status",
                                       "pdf", "error", "deadline_s", "module5_started_at", "frames")}
        out["progress"] = progress(job)
        out["files"] = {name: f"/api/v1/cases/{case_id}/{name}" for name in RESULT_FILES
                        if runner.result_file(case_id, name) is not None}
        return jsonify(out)

    @app.get("/api/v1/cases/<case_id>/<name>")
    def case_file(case_id: str, name: str):
        _job_or_404(case_id)
        path = runner.result_file(case_id, name)
        if path is None:
            abort(404)
        download = request.args.get("download") == "1"
        resp = send_file(path, mimetype=RESULT_FILES[name], as_attachment=download,
                         download_name=f"cmr-{case_id[:8]}-{name}" if download else None)
        resp.headers["Cache-Control"] = "no-store"
        if name == "report.html":
            resp.headers["Content-Security-Policy"] = REPORT_CSP
        return resp

    return app
