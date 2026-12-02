"""Local single-user web server for the CNQ training app.

Run with ``python -m server [port] [-b BIND]`` from inside ``cnq_app``. It uses
only the standard library ThreadingHTTPServer with a SimpleHTTPRequestHandler
subclass to serve the ``static/`` front end, and accepts CSV uploads as the raw
request body (no multipart parsing).

Only the standard library (plus the stdlib-only ``paths`` module) is imported at
module level. The scientific stack (pandas, torch, matplotlib) and the app's
``pipeline``/``jobs`` modules are imported lazily inside the handlers, so the
server always starts and can report — via ``/api/health`` and a banner on the
page — when a package is missing or the deepcnq repository cannot be found.
Filesystem locations come from ``paths`` (repo discovery + app-local dirs),
never from the current working directory.
"""
from __future__ import annotations

import argparse
import errno
import importlib.util
import json
import os
import re
import sys
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import paths  # stdlib-only; discovers the repo and puts deepquantreg on sys.path

STATIC_DIR = paths.STATIC
SAMPLE_DATA = paths.SAMPLE_DATA
UPLOAD_DIR = paths.OUTPUT_DIR / "uploads"
MODELS_DIR = paths.MODELS_DIR
MAX_UPLOAD = 64 * 1024 * 1024  # 64 MB raw-body cap

# Predict-tab "Use demo new subjects" choices: key -> (description, has_outcomes)
DEMO_SUBJECT_INFO = {
    "new": ("20 new patients, no outcomes — includes 2 out-of-range rows and a note column", False),
    "outcomes": ("500 new patients with known outcomes (same population) — for external validation", True),
    "shifted": ("500 patients from a shifted population — watch calibration degrade", True),
}

# Packages the app needs; import name -> pip name (for the health banner).
# torch is installed by run.py from the wheel index; deepquantreg comes from the repo.
REQUIRED_PACKAGES = {
    "numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn",
    "matplotlib": "matplotlib", "yaml": "PyYAML", "torch": "torch",
    "deepquantreg": "deepquantreg (from the deepcnq repo)",
}

# Lazily created; importing jobs pulls in the whole scientific stack.
_MANAGER = None


def _get_manager():
    global _MANAGER
    if _MANAGER is None:
        from jobs import JobManager  # lazy: heavy import
        _MANAGER = JobManager()
    return _MANAGER


def check_packages() -> dict:
    """Report which required packages are importable, without importing them."""
    status = {}
    for name in REQUIRED_PACKAGES:
        try:
            status[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            status[name] = False
    missing = [name for name, ok in status.items() if not ok]
    return {
        "ok": not missing,
        "packages": status,
        "missing": missing,
        "missing_pip": [REQUIRED_PACKAGES[name] for name in missing],
    }


def health_report() -> dict:
    """Combined health: package availability plus repo discovery status."""
    pkg = check_packages()
    repo = paths.repo_info()
    pkg["repo"] = repo
    pkg["ok"] = pkg["ok"] and repo["found"]
    return pkg


# --------------------------------------------------------------------------- #
# Template CSV
# --------------------------------------------------------------------------- #
TEMPLATE_CSV = (
    "subject_id,time,event,age,biomarker,treatment\n"
    "S001,12.4,1,58,2.7,1\n"
    "S002,36.0,0,64,1.2,0\n"
)


# --------------------------------------------------------------------------- #
# CSV preview + guessing + validation (import the scientific stack lazily)
# --------------------------------------------------------------------------- #
def preview_csv(path: Path, n: int = 5) -> dict:
    import pandas as pd
    import pipeline

    frame = pipeline.load_frame(path)
    columns = list(frame.columns)
    # is_numeric_dtype handles pandas extension dtypes (e.g. StringDtype in pandas 3).
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(frame[c])]
    binaryish = []
    for c in columns:
        try:
            vals = pd.unique(frame[c].dropna())
            if len(vals) <= 2 and set(vals).issubset({0, 1, 0.0, 1.0}):
                binaryish.append(c)
        except (TypeError, ValueError):
            pass
    head = frame.head(n).astype(object).where(frame.head(n).notna(), None).values.tolist()
    return {
        "columns": columns,
        "numeric_columns": numeric,
        "binary_columns": binaryish,
        "n_rows": int(len(frame)),
        "preview": {"columns": columns, "rows": head},
    }


def guess_mapping(columns: list[str], numeric: list[str], binary: list[str]) -> dict:
    """Best-effort default column mapping (the UI can override every choice)."""
    numeric = numeric or list(columns)
    duration = next((c for c in numeric
                     if re.search(r"time|dur|surv|month|day|year|follow|fu", c, re.I)),
                    numeric[0] if numeric else (columns[0] if columns else None))
    event_re = r"event|status|death|died|dead|censor|relaps|recur"
    # Prefer a binary column whose name looks like an event, then any name match,
    # then the first binary column, so a 0/1 covariate isn't mistaken for the event.
    event = (next((c for c in binary if re.search(event_re, c, re.I)), None)
             or next((c for c in columns if re.search(event_re, c, re.I)), None)
             or (binary[0] if binary else None))
    id_col = next((c for c in columns
                   if re.fullmatch(r"(subject_?id|patient_?id|case_?id|id)", c, re.I)
                   or re.search(r"_id$", c, re.I)), None)
    features = [c for c in numeric if c not in {duration, event, id_col}]
    return {"duration_col": duration, "event_col": event, "id_col": id_col,
            "feature_cols": features}


def run_validation(cfg: dict) -> dict:
    """Load the CSV named in cfg and run validation.validate against the mapping.

    Also attaches ``suggested_custom`` (data-driven default hyper-parameters).
    """
    import pipeline
    import presets
    import validation

    frame = pipeline.load_frame(cfg["csv_path"])
    result = validation.validate(
        frame, cfg.get("duration_col"), cfg.get("event_col"),
        cfg.get("feature_cols") or [], cfg.get("id_col") or None,
        ratio=tuple(cfg.get("ratio") or (65, 15, 20)),
        seed=int(cfg.get("seed", 42)), n_splits=int(cfg.get("n_splits", 1)),
        event_positive=cfg.get("event_positive"))
    summary = result.get("summary", {})
    # Data-driven default hyper-parameters (pre-fills the settings fields).
    result["suggested_custom"] = presets.defaults(
        summary.get("rows_used") or 0, summary.get("n_features"),
        summary.get("censoring_pct"))
    return result


def validate_run(cfg: dict) -> list[str]:
    import pipeline
    import presets

    errors = []
    quantiles = cfg.get("quantiles") or []
    try:
        quantiles = sorted(float(q) for q in quantiles)
    except (TypeError, ValueError):
        return ["quantiles must be numbers"]
    if any(not 0 < q < 1 for q in quantiles):
        errors.append("all quantiles must lie strictly in (0, 1)")
    if any(a >= b for a, b in zip(quantiles, quantiles[1:])):
        errors.append("quantiles must be strictly increasing / unique")
    for required in pipeline.REQUIRED_QUANTILES:
        if not any(abs(q - required) < 1e-9 for q in quantiles):
            errors.append(f"quantiles must include {required} (needed for ICP / Uno C)")
    cfg["quantiles"] = quantiles

    models = cfg.get("models") or []
    if not models:
        errors.append("select at least one model")
    for m in models:
        if m not in presets.APP_MODELS:
            errors.append(f"unknown model {m!r}")
    if not cfg.get("duration_col"):
        errors.append("map the duration column")
    if not cfg.get("event_col"):
        errors.append("map the event column")
    if not cfg.get("feature_cols"):
        errors.append("select at least one feature column")
    ratio = cfg.get("ratio") or [65, 15, 20]
    if len(ratio) != 3 or sum(float(r) for r in ratio) <= 0 or any(float(r) < 0 for r in ratio):
        errors.append("split ratio must be three non-negative numbers")
    if int(cfg.get("n_splits", 1)) < 1:
        errors.append("number of splits must be >= 1")
    if not cfg.get("csv_path") or not Path(cfg["csv_path"]).exists():
        errors.append("upload a CSV first")
    return errors


# --------------------------------------------------------------------------- #
class Handler(SimpleHTTPRequestHandler):
    """Serve static/ for everything except the /api/* routes."""

    server_version = "CNQApp/1.0"

    # When True, every request's received path is logged (set by main() from
    # --verbose or CNQ_VERBOSE). Off by default to keep the console quiet.
    verbose = bool(os.environ.get("CNQ_VERBOSE"))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _log_path(self, method):
        """Verbose: show the exact path the server received for this request.

        Behind a reverse proxy (jupyter-server-proxy) the mount prefix should be
        stripped before it reaches us, so this reveals what the proxy forwards —
        the key fact for diagnosing a broken proxied mount. See /api/ping too.
        """
        if self.verbose:
            print(f"[req] {method} {self.path}", file=sys.stderr, flush=True)

    # ---- helpers ----
    def _send_json(self, obj, status=200):
        body = json.dumps(obj, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data: bytes, content_type: str, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_UPLOAD:
            raise ValueError("upload exceeds size limit")
        return self.rfile.read(length) if length else b""

    def _error(self, message, status=400):
        self._send_json({"error": message}, status=status)

    def _repo_ready(self) -> bool:
        """Guard endpoints that need the repo; send a clean error if it's missing."""
        if paths.REPO_ROOT is None:
            self._error("deepcnq repository not found. " + (paths.REPO_ERROR or ""), 503)
            return False
        return True

    # ---- routing ----
    def do_GET(self):
        self._log_path("GET")
        parsed = urlparse(self.path)
        route = parsed.path
        if not route.startswith("/api/"):
            return super().do_GET()  # static file serving from static/
        query = parse_qs(parsed.query)
        try:
            if route == "/api/ping":
                # Liveness + proxy diagnostic: echoes the exact path the server
                # received. Behind jupyter-server-proxy the prefix (/proxy/8000)
                # should already be stripped, so path_seen should read "/api/ping".
                return self._send_json({"ok": True, "path_seen": self.path})
            if route == "/api/health":
                return self._send_json(health_report())
            if route == "/api/config":
                return self._handle_config()
            if route == "/api/status":
                return self._handle_status(query)
            if route == "/api/results":
                return self._handle_results(query)
            if route == "/api/report":
                return self._handle_download(query, "report.html", "text/html",
                                             "cnq_report.html", inline=True)
            if route == "/api/zip":
                return self._handle_download(query, "results.zip", "application/zip",
                                             "cnq_results.zip")
            if route == "/api/sample":
                import demo
                return self._send_bytes(demo.ensure_sample_data().read_bytes(), "text/csv",
                                        filename="sample_survival.csv")
            if route == "/api/template":
                return self._send_bytes(TEMPLATE_CSV.encode("utf-8"), "text/csv",
                                        filename="cnq_template.csv")
            if route == "/api/models":
                return self._handle_list_models()
            if route == "/api/models/download":
                return self._handle_model_download(query)
            if route.startswith("/api/models/") and route.endswith("/template.csv"):
                from urllib.parse import unquote
                name = unquote(route[len("/api/models/"):-len("/template.csv")])
                return self._handle_model_template(name)
            if route == "/api/predictions":
                return self._handle_download(query, "predictions.csv", "text/csv",
                                             "cnq_predictions.csv")
            if route == "/api/projection":
                return self._handle_download(query, "projection.csv", "text/csv",
                                             "cnq_projection.csv")
            if route == "/api/demo/train":
                import demo
                return self._send_bytes(demo.resolve_csv("train").read_bytes(), "text/csv",
                                        filename="demo_train.csv")
            if route == "/api/demo/data":
                return self._handle_demo_data(query)
            return self._error("not found", 404)
        except Exception as exc:  # noqa: BLE001
            return self._error(f"{type(exc).__name__}: {exc}", 500)

    def do_DELETE(self):
        self._log_path("DELETE")
        parsed = urlparse(self.path)
        route = parsed.path
        query = parse_qs(parsed.query)
        try:
            if route == "/api/models":
                return self._handle_delete_model(query)
            return self._error("not found", 404)
        except Exception as exc:  # noqa: BLE001
            return self._error(f"{type(exc).__name__}: {exc}", 500)

    def do_POST(self):
        self._log_path("POST")
        parsed = urlparse(self.path)
        route = parsed.path
        query = parse_qs(parsed.query)
        try:
            if route == "/api/upload":
                return self._handle_upload()
            if route == "/api/upload-path":
                return self._handle_upload_path()
            if route == "/api/validate":
                return self._handle_validate()
            if route == "/api/run":
                return self._handle_run()
            if route == "/api/cancel":
                return self._handle_cancel(query)
            if route == "/api/save":
                return self._handle_save()
            if route == "/api/predict/upload-model":
                return self._handle_upload_model()
            if route == "/api/predict/upload-data":
                return self._handle_predict_upload_data()
            if route == "/api/predict/upload-path":
                return self._handle_predict_upload_path()
            if route == "/api/predict/validate":
                return self._handle_predict_validate()
            if route == "/api/predict/run":
                return self._handle_predict_run()
            if route == "/api/demo/build":
                return self._handle_demo_build()
            if route == "/api/project/run":
                return self._handle_project_run()
            if route == "/api/tune/run":
                return self._handle_tune_run()
            return self._error("not found", 404)
        except Exception as exc:  # noqa: BLE001
            return self._error(f"{type(exc).__name__}: {exc}", 500)

    # ---- handlers ----
    def _handle_config(self):
        if not self._repo_ready():
            return
        import pipeline
        import presets

        self._send_json({
            "models": list(presets.TABULAR_MODELS),
            "required_quantiles": list(pipeline.REQUIRED_QUANTILES),
            "has_sample": SAMPLE_DATA.exists(),
        })

    def _handle_upload(self):
        if not self._repo_ready():
            return
        data = self._read_body()
        if not data:
            return self._error("empty upload")
        file_name = self.headers.get("X-Filename") or "upload.csv"
        return self._ingest_csv_bytes(data, file_name)

    def _resolve_data_path(self, raw_path: str) -> Path | None:
        """Resolve a path typed into the local-path field. Absolute paths and
        ~-paths are used as given. A relative path is tried first against the
        server's own working directory, then against the home directory —
        that second lookup is what lets a path copied from JupyterLab's
        "Copy Path" (relative to the notebook server's root, typically the
        home dir on Workbench) work without the user having to prepend
        /home/jupyter/ themselves. Returns the first existing match, or None."""
        p = Path(raw_path).expanduser()
        if p.is_absolute():
            return p if p.exists() else None
        candidates = [Path.cwd() / p, Path.home() / p]
        for c in candidates:
            if c.exists():
                return c
        return None

    def _handle_upload_path(self):
        """Load a CSV already on the workstation (same machine the server runs
        on) by its filesystem path, instead of sending its bytes over HTTP.
        Reusable for large real-data files that the 64 MB /api/upload body
        cap isn't meant for."""
        if not self._repo_ready():
            return
        body = json.loads(self._read_body() or b"{}")
        raw_path = (body.get("path") or "").strip().strip('"')
        if not raw_path:
            return self._error("enter a file path")
        src = self._resolve_data_path(raw_path)
        if src is None:
            return self._error(f"no such file: {raw_path}")
        if not src.is_file():
            return self._error(f"not a file: {src}")
        try:
            data = src.read_bytes()
        except OSError as exc:
            return self._error(f"could not read {src}: {exc}")
        if not data:
            return self._error(f"{src} is empty")
        return self._ingest_csv_bytes(data, src.name)

    def _ingest_csv_bytes(self, data: bytes, file_name: str):
        """Write CSV bytes into uploads/, preview + guess-map + validate it,
        and send back the info blob the frontend uses to open step 2.
        Shared by the browser-upload and local-path routes."""
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        upload_id = uuid.uuid4().hex[:12]
        path = UPLOAD_DIR / f"{upload_id}.csv"
        path.write_bytes(data)
        try:
            info = preview_csv(path)
        except Exception as exc:  # noqa: BLE001
            path.unlink(missing_ok=True)
            return self._error(f"could not parse CSV: {exc}")
        info["csv_path"] = str(path)
        info["upload_id"] = upload_id
        info["file_name"] = file_name
        # Guess a mapping and validate it immediately so the UI opens pre-filled.
        guess = guess_mapping(info["columns"], info["numeric_columns"], info["binary_columns"])
        info["guess"] = guess
        try:
            info["validation"] = run_validation({"csv_path": str(path), **guess})
        except Exception as exc:  # noqa: BLE001
            info["validation"] = {"errors": [{"code": "validation_failed",
                                              "message": f"could not validate: {exc}"}],
                                  "warnings": [], "summary": {}}
        self._send_json(info)

    def _handle_validate(self):
        if not self._repo_ready():
            return
        cfg = json.loads(self._read_body() or b"{}")
        if not cfg.get("csv_path") or not Path(cfg["csv_path"]).exists():
            return self._error("upload a CSV first")
        try:
            self._send_json(run_validation(cfg))
        except Exception as exc:  # noqa: BLE001
            self._error(f"validation failed: {exc}", 500)

    def _handle_run(self):
        if not self._repo_ready():
            return
        import presets

        import grids

        cfg = json.loads(self._read_body() or b"{}")
        if cfg.get("mode") != "custom":
            cfg["custom"] = None
        else:
            cfg["preset"] = None
        # Build the canonical quantile grid server-side (rounding + required levels).
        cfg["quantiles"] = grids.resolve(cfg)
        errors = validate_run(cfg)
        if errors:
            return self._error("; ".join(errors))
        # Re-validate the data itself; refuse to start while there are errors.
        try:
            data_report = run_validation(cfg)
        except Exception as exc:  # noqa: BLE001
            return self._error(f"could not validate data: {exc}")
        if data_report["errors"]:
            return self._error("; ".join(m["message"] for m in data_report["errors"]))
        manager = _get_manager()
        if manager.active() is not None:
            return self._error("a job is already running", 409)
        try:
            # fail fast on bad hyper-parameters (e.g. hidden_dim not divisible by nhead)
            for m in cfg["models"]:
                presets.resolve(m, preset=cfg.get("preset"), custom=cfg.get("custom"),
                                quantiles=cfg["quantiles"])
        except Exception as exc:  # noqa: BLE001
            return self._error(str(exc))
        job = manager.start(cfg)
        self._send_json({"job_id": job.id, **job.status()})

    def _handle_status(self, query):
        job = _get_manager().get(_one(query, "id"))
        if job is None:
            return self._error("unknown job", 404)
        self._send_json(job.status())

    def _handle_results(self, query):
        job = _get_manager().get(_one(query, "id"))
        if job is None or job.results is None:
            return self._error("results not ready", 404)
        payload = {k: v for k, v in job.results.items() if not k.startswith("_")}
        self._send_json(payload)

    def _handle_cancel(self, query):
        ok = _get_manager().cancel(_one(query, "id"))
        self._send_json({"cancelled": ok})

    def _handle_download(self, query, filename, content_type, download_name, inline=False):
        job = _get_manager().get(_one(query, "id"))
        if job is None:
            return self._error("unknown job", 404)
        target = job.dir / filename
        if not target.exists():
            return self._error("file not ready", 404)
        self._send_bytes(target.read_bytes(), content_type,
                         filename=None if inline else download_name)

    # ---- saved models (id-based) ----
    def _resolve_model(self, model_id):
        """Resolve a model **id** to a bundle Path, or raise a clear message.
        The single resolver used by validate, run, template and download."""
        import demo
        if not model_id:
            raise ValueError("no model selected")
        path = demo.bundle_for_id(model_id)
        if path is not None and path.exists():
            return path
        if model_id == demo.DEMO_ID:
            raise LookupError("The demo model isn't built yet. Click Build demo model.")
        if str(model_id).startswith("upload:"):
            raise LookupError("That uploaded model is no longer available; upload it again.")
        raise LookupError(f"Saved model '{model_id}' no longer exists; refresh the list.")

    def _handle_list_models(self):
        import demo
        import model_io
        out = []
        # The demo model is always listed first, with a stable id and a label.
        entry = {"id": demo.DEMO_ID, "label": demo.DEMO_LABEL, "is_demo": True,
                 "source": demo.demo_source()}
        demo_path = demo.resolve_model()
        if demo_path is None:
            entry["needs_build"] = True
        else:
            try:
                meta = demo.with_training_survival(model_io.read_meta(demo_path))
                entry.update(model_io.summarize(meta))
            except Exception as exc:  # noqa: BLE001 - a broken demo bundle needs rebuilding
                entry.update(needs_rebuild=True, error=str(exc))
        out.append(entry)
        if MODELS_DIR.exists():
            for p in sorted(MODELS_DIR.glob("*.cnqmodel")):
                e = {"id": p.stem, "label": p.stem, "source": "models"}
                try:
                    e.update(model_io.summarize(model_io.read_meta(p)))
                except Exception as exc:  # noqa: BLE001 - list what we can, flag the rest
                    e["error"] = str(exc)
                out.append(e)
        self._send_json({"models": out})

    def _handle_model_download(self, query):
        import demo
        model_id = _one(query, "id")
        try:
            path = self._resolve_model(model_id)
        except (ValueError, LookupError) as exc:
            return self._error(str(exc), 404)
        stem = "demo_model" if model_id == demo.DEMO_ID else path.stem
        self._send_bytes(path.read_bytes(), "application/octet-stream", filename=f"{stem}.cnqmodel")

    def _handle_delete_model(self, query):
        import demo
        import model_io
        model_id = _one(query, "id")
        if not model_id:
            return self._error("model id required")
        if model_id == demo.DEMO_ID:
            return self._error("the demo model can't be deleted", 403)
        if str(model_id).startswith("upload:"):
            return self._error("uploaded models aren't in the saved list", 400)
        path = MODELS_DIR / f"{model_io.safe_name(model_id)}.cnqmodel"
        if not path.exists():
            return self._error("model not found", 404)
        path.unlink()
        self._send_json({"deleted": True, "id": path.stem})

    def _handle_model_template(self, model_id):
        """A CSV template for a model: header of subject_id + the model's features
        in order, and one example row from training medians (blank if unknown)."""
        import demo
        import model_io
        try:
            path = self._resolve_model(model_id)
        except (ValueError, LookupError) as exc:
            return self._error(str(exc), 404)
        try:
            meta = model_io.read_meta(path)
        except Exception as exc:  # noqa: BLE001
            return self._error(f"could not read the model: {exc}")
        features = list(meta.get("feature_names") or [])
        ranges = meta.get("feature_ranges") or {}

        def median_cell(f):
            v = (ranges.get(f) or {}).get("median")
            return "" if v is None else format(float(v), "g")

        header = ["subject_id", *features]
        row = ["", *[median_cell(f) for f in features]]
        csv = ",".join(header) + "\n" + ",".join(row) + "\n"
        stem = "demo" if model_id == demo.DEMO_ID else model_io.safe_name(model_id)
        self._send_bytes(csv.encode("utf-8"), "text/csv", filename=f"{stem}_template.csv")

    # ---- demo new-subject data + model build ----
    def _handle_demo_data(self, query):
        import demo
        key = _one(query, "name")
        if key not in DEMO_SUBJECT_INFO:
            return self._error("unknown demo file", 404)
        description, has_outcomes = DEMO_SUBJECT_INFO[key]
        path = demo.resolve_csv(key)   # generates on the spot if missing
        info = demo.preview(path)      # torch-free preview
        info["csv_path"] = str(path)
        info["file_name"] = demo.CSV_FILES[key]
        info["description"] = description
        info["has_outcomes"] = has_outcomes
        if has_outcomes:
            info["time_col"] = "time"
            info["event_col"] = "event"
        self._send_json(info)

    def _handle_demo_build(self):
        """Start (or attach to) the demo-model build job."""
        if not self._repo_ready():
            return
        manager = _get_manager()
        active = manager.active()
        if active is not None:
            if active.kind == "demo":
                # A build is already running — attach to it instead of starting another.
                return self._send_json({"job_id": active.id, "attached": True, **active.status()})
            return self._error("a job is already running", 409)
        job = manager.start({"kind": "demo"})
        self._send_json({"job_id": job.id, **job.status()})

    # ---- save a trained model ----
    def _handle_save(self):
        if not self._repo_ready():
            return
        import model_io
        import presets

        cfg = json.loads(self._read_body() or b"{}")

        # source run must exist and have results
        source = cfg.get("source_job_id")
        if not source:
            return self._error("missing 'source_job_id'")
        results_path = paths.OUTPUT_DIR / str(source) / "results.json"
        if not results_path.exists():
            return self._error("that training run was not found (nothing to save)", 404)
        rconfig = json.loads(results_path.read_text()).get("config", {})
        run_models = list(rconfig.get("models", []))
        n_splits = int(rconfig.get("n_splits", 1))

        # model: accept internal OR display name, but it must be one this run trained
        if not cfg.get("model"):
            return self._error("missing 'model'")
        model = presets.resolve_model_name(cfg["model"], run_models)
        if not model:
            return self._error(
                f"unknown model {cfg['model']!r}; this run trained: "
                f"{', '.join(run_models) or '(none)'}")

        # bundle type
        bundle_type = cfg.get("bundle_type")
        if bundle_type not in ("final", "ensemble", "single_split"):
            return self._error("invalid 'bundle_type'; choose final, ensemble or single_split")

        # split index (only for single_split), must be in range
        split_index = None
        if bundle_type == "single_split":
            try:
                split_index = int(cfg.get("split_index"))
            except (TypeError, ValueError):
                return self._error("a single-split bundle needs a numeric 'split_index'")
            if not 0 <= split_index < n_splits:
                return self._error(
                    f"'split_index' {cfg.get('split_index')} is out of range "
                    f"(this run had {n_splits} split(s): 0..{n_splits - 1})")

        # name must be provided and path-safe, and not already taken
        try:
            name = model_io.safe_name(cfg.get("name"))
        except model_io.BundleError as exc:
            return self._error(str(exc))
        if (MODELS_DIR / f"{name}.cnqmodel").exists():
            return self._error(f"a saved model named {name!r} already exists; choose another name", 409)

        manager = _get_manager()
        if manager.active() is not None:
            return self._error("a job is already running", 409)
        payload = {"kind": "save", "source_job_id": str(source), "model": model,
                   "bundle_type": bundle_type, "name": name}
        if split_index is not None:
            payload["split_index"] = split_index
        job = manager.start(payload)
        self._send_json({"job_id": job.id, **job.status()})

    # ---- predict ----
    def _handle_upload_model(self):
        if not self._repo_ready():
            return
        import demo
        import model_io
        data = self._read_body()
        if not data:
            return self._error("empty upload")
        demo.UPLOAD_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex[:12]
        path = demo.UPLOAD_MODELS_DIR / f"{token}.cnqmodel"
        path.write_bytes(data)
        try:
            meta = model_io.read_meta(path)
        except Exception as exc:  # noqa: BLE001
            path.unlink(missing_ok=True)
            return self._error(f"not a valid model bundle: {exc}")
        label = self.headers.get("X-Filename") or "Uploaded model"
        if label.endswith(".cnqmodel"):
            label = label[:-len(".cnqmodel")]
        # Uploaded bundles get an id ("upload:<token>") like every other model;
        # the browser never references them by file path.
        self._send_json({"id": f"upload:{token}", "label": label,
                         "summary": model_io.summarize(meta)})

    def _handle_predict_upload_data(self):
        if not self._repo_ready():
            return
        data = self._read_body()
        if not data:
            return self._error("empty upload")
        file_name = self.headers.get("X-Filename")
        return self._ingest_predict_csv_bytes(data, file_name)

    def _handle_predict_upload_path(self):
        """Predict-tab counterpart to _handle_upload_path: load the subjects
        CSV directly off the server's own disk by path, instead of sending
        its bytes over HTTP. Same path resolution (absolute / ~ / relative
        to cwd / relative to home) as the training-data path field."""
        if not self._repo_ready():
            return
        body = json.loads(self._read_body() or b"{}")
        raw_path = (body.get("path") or "").strip().strip('"')
        if not raw_path:
            return self._error("enter a file path")
        src = self._resolve_data_path(raw_path)
        if src is None:
            return self._error(f"no such file: {raw_path}")
        if not src.is_file():
            return self._error(f"not a file: {src}")
        try:
            data = src.read_bytes()
        except OSError as exc:
            return self._error(f"could not read {src}: {exc}")
        if not data:
            return self._error(f"{src} is empty")
        return self._ingest_predict_csv_bytes(data, src.name)

    def _ingest_predict_csv_bytes(self, data: bytes, file_name: str | None):
        """Write subject-data CSV bytes into uploads/ and preview it. Shared
        by the browser-upload and local-path routes for the Predict tab."""
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        path = UPLOAD_DIR / f"predict_{uuid.uuid4().hex[:12]}.csv"
        path.write_bytes(data)
        try:
            info = preview_csv(path)
        except Exception as exc:  # noqa: BLE001
            path.unlink(missing_ok=True)
            return self._error(f"could not parse CSV: {exc}")
        info["csv_path"] = str(path)
        info["file_name"] = file_name or path.name
        self._send_json(info)

    def _handle_predict_validate(self):
        if not self._repo_ready():
            return
        import model_io
        cfg = json.loads(self._read_body() or b"{}")
        if not cfg.get("csv_path") or not Path(cfg["csv_path"]).exists():
            return self._error("upload a CSV first")
        try:
            path = self._resolve_model(cfg.get("model_id"))
        except (ValueError, LookupError) as exc:
            return self._error(str(exc))
        meta = model_io.read_meta(path)
        import pandas as pd
        import predict as predict_mod
        raw = pd.read_csv(cfg["csv_path"])
        result = predict_mod.validate(
            meta, raw, cfg.get("feature_map"), id_col=cfg.get("id_col"),
            time_col=cfg.get("time_col"), event_col=cfg.get("event_col"),
            event_positive=cfg.get("event_positive"))
        result["model_summary"] = model_io.summarize(meta)
        self._send_json(result)

    def _handle_predict_run(self):
        if not self._repo_ready():
            return
        import model_io
        cfg = json.loads(self._read_body() or b"{}")
        if not cfg.get("csv_path") or not Path(cfg["csv_path"]).exists():
            return self._error("upload a CSV first")
        # Resolve the model first (no torch): a 400 with a clear message beats a
        # job that fails at 0 seconds.
        try:
            path = self._resolve_model(cfg.get("model_id"))
        except (ValueError, LookupError) as exc:
            return self._error(str(exc))
        meta = model_io.read_meta(path)
        import pandas as pd
        import predict as predict_mod
        # Reject an unmapped or duplicate mapping with a 400 before starting a job.
        vres = predict_mod.validate(
            meta, pd.read_csv(cfg["csv_path"]), cfg.get("feature_map"),
            id_col=cfg.get("id_col"), time_col=cfg.get("time_col"),
            event_col=cfg.get("event_col"), event_positive=cfg.get("event_positive"))
        blocking = [e for e in vres["errors"]
                    if e["code"] in ("missing_features", "duplicate_mapping", "feature_not_numeric")]
        if blocking:
            return self._error(blocking[0]["message"])
        manager = _get_manager()
        if manager.active() is not None:
            return self._error("a job is already running", 409)
        job = manager.start({"kind": "predict", **cfg})
        self._send_json({"job_id": job.id, **job.status()})

    def _handle_tune_run(self):
        if not self._repo_ready():
            return
        import grids
        import presets
        cfg = json.loads(self._read_body() or b"{}")
        if not cfg.get("csv_path") or not Path(cfg["csv_path"]).exists():
            return self._error("upload a CSV first")
        if not cfg.get("feature_cols"):
            return self._error("select at least one feature column")
        cfg["quantiles"] = grids.resolve(cfg)
        try:
            data_report = run_validation(cfg)
        except Exception as exc:  # noqa: BLE001
            return self._error(f"could not validate data: {exc}")
        if data_report["errors"]:
            return self._error("; ".join(m["message"] for m in data_report["errors"]))
        enabled = [m for m in (cfg.get("enabled_models") or []) if m in presets.TUNE_ALLOWED_MODELS]
        cfg["enabled_models"] = enabled or list(presets.TUNE_DEFAULT_MODELS)
        manager = _get_manager()
        if manager.active() is not None:
            return self._error("a job is already running", 409)
        job = manager.start({"kind": "tune", **cfg})
        self._send_json({"job_id": job.id, **job.status()})

    def _handle_project_run(self):
        if not self._repo_ready():
            return
        import model_io
        cfg = json.loads(self._read_body() or b"{}")
        try:
            path = self._resolve_model(cfg.get("model_id"))
        except (ValueError, LookupError) as exc:
            return self._error(str(exc))
        meta = model_io.read_meta(path)
        mode = cfg.get("mode")
        if mode == "population":
            if cfg.get("model_id") == "demo":
                import demo
                meta = demo.with_training_survival(meta)
            if not (meta.get("training_survival") or {}).get("time"):
                return self._error("this model doesn't support population projection; re-save it")
            try:
                n = float(cfg.get("n"))
            except (TypeError, ValueError):
                return self._error("enter a sample size N")
            if n <= 0:
                return self._error("sample size N must be positive")
        elif mode == "cohort":
            if not cfg.get("csv_path") or not Path(cfg["csv_path"]).exists():
                return self._error("upload a cohort CSV first")
            import pandas as pd
            import predict as predict_mod
            vres = predict_mod.validate(meta, pd.read_csv(cfg["csv_path"]),
                                        cfg.get("feature_map"), id_col=cfg.get("id_col"))
            blocking = [e for e in vres["errors"]
                        if e["code"] in ("missing_features", "duplicate_mapping", "feature_not_numeric")]
            if blocking:
                return self._error(blocking[0]["message"])
        else:
            return self._error("choose population or cohort mode")
        manager = _get_manager()
        if manager.active() is not None:
            return self._error("a job is already running", 409)
        job = manager.start({"kind": "project", **cfg})
        self._send_json({"job_id": job.id, **job.status()})


class Server(ThreadingHTTPServer):
    # http.server sets allow_reuse_address = True, but on Windows SO_REUSEADDR
    # lets a second process bind an already-listening port, which would hide a
    # busy port instead of raising EADDRINUSE. Disable reuse there so the
    # port-busy message actually fires; keep it on POSIX to avoid TIME_WAIT.
    allow_reuse_address = os.name != "nt"


def _one(query, key):
    values = query.get(key)
    return values[0] if values else None


def _json_default(obj):
    # numpy may be absent in a minimal environment; fall back to str.
    try:
        import numpy as np
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    return str(obj)


def workstation_url(port: int, env=None) -> str | None:
    """The browser link for this server on Google Cloud Workstations, or None.

    Cloud Workstations sets ``WEB_HOST`` to the workstation's hostname, and
    serves each port at ``https://<port>-<WEB_HOST>/``. There, the plain
    ``http://127.0.0.1:<port>/`` link does not open from the user's browser,
    so we print this one instead (Ctrl+click it in the editor's terminal).
    """
    env = os.environ if env is None else env
    host = (env.get("WEB_HOST") or "").strip()
    if not host:
        return None
    host = re.sub(r"^https?://", "", host).strip("/")
    # Defensive: drop a port prefix if one is already present (e.g. "80-...").
    host = re.sub(r"^\d+-", "", host)
    if not host:
        return None
    return f"https://{port}-{host}/"


# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m server", description="Local CNQ training web app.")
    parser.add_argument("port", nargs="?", type=int, default=8000,
                        help="port to listen on (default: 8000)")
    parser.add_argument("-b", "--bind", default="127.0.0.1",
                        help="address to bind (default: 127.0.0.1)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="log each request's received path to stderr "
                             "(useful for diagnosing a reverse-proxy mount); "
                             "also enabled by the CNQ_VERBOSE env var")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verbose:
        Handler.verbose = True
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    try:
        httpd = Server((args.bind, args.port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            print(f"Port {args.port} is already in use - try another, "
                  f"e.g. python -m server {args.port + 1}")
        else:
            print(f"Could not bind {args.bind}:{args.port} - {exc}")
        return 1

    display_host = "127.0.0.1" if args.bind in ("0.0.0.0", "::", "") else args.bind
    print(f"Serving CNQ app on {args.bind}:{args.port} "
          f"(http://{display_host}:{args.port}/)")
    ws_url = workstation_url(args.port)
    if ws_url:
        print("")
        print("Google Cloud Workstations detected. Open CNQ at this link "
              "(Ctrl+click it, or Cmd+click on a Mac):")
        print(f"  {ws_url}")
        print("")
    if Handler.verbose:
        print("Verbose: logging each request's received path to stderr.")
    repo = paths.repo_info()
    if repo["found"]:
        print(f"Repository: {repo['path']} ({repo['version_str']})")
    else:
        print("WARNING: deepcnq repository not found - the app cannot train until "
              "it is available.")
        print("  If the deepcnq folder is empty, the app was cloned without "
              "--recursive. Fix it with:")
        repo_root = Path(__file__).resolve().parent.parent
        print(f'    cd "{repo_root}" && git submodule update --init --recursive')
        print("  Otherwise set CNQ_REPO or place the repo at ../deepcnq. "
              "See /api/health for details.")
    packages = check_packages()
    if not packages["ok"]:
        print(f"WARNING: missing packages: {', '.join(packages['missing_pip'])}")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
