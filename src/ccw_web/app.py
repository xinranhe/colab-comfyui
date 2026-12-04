"""HTTP API + static frontend for the local web UI (FastAPI). Run with `ccw-web` (see __main__.py)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ccw import colab_cli
from ccw.workflow import WorkflowError

from .manager import BusyError, Manager

STATIC = Path(__file__).parent / "static"


def create_app(manager: Manager) -> FastAPI:
    app = FastAPI(title="ccw web", docs_url="/api/docs", redoc_url=None)
    app.state.manager = manager
    m = manager

    @app.exception_handler(BusyError)
    async def _busy(_req, e):
        return JSONResponse({"ok": False, "error": str(e)}, status_code=409)

    @app.exception_handler(WorkflowError)
    async def _wf(_req, e):
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

    @app.exception_handler(ValueError)
    async def _val(_req, e):
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

    @app.exception_handler(colab_cli.ColabError)
    async def _colab(_req, e):
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)

    @app.exception_handler(RuntimeError)
    async def _rt(_req, e):
        return JSONResponse({"ok": False, "error": str(e)}, status_code=409)

    # ---------------------------------------------------------------- state + runtime
    @app.get("/api/state")
    def state():
        return {"ok": True, **m.state()}

    @app.post("/api/runtime/start")
    def start(body: dict | None = None):
        gpu = (body or {}).get("gpu") or m.gpu
        if gpu not in ("L4", "A100"):  # the GPUs this account can use (H3 needs compute capability >= 8)
            raise ValueError(f"unsupported GPU {gpu!r}")
        return {"ok": True, "op": m.start(gpu, retry=bool((body or {}).get("retry", True))).view()}

    @app.post("/api/runtime/stop")
    def stop():
        return {"ok": True, "op": m.stop().view()}

    @app.post("/api/runtime/bootstrap")
    def bootstrap(body: dict | None = None):
        branch = (body or {}).get("branch") or None
        if branch and not re.fullmatch(r"[\w./-]{1,100}", branch):
            raise ValueError("bad branch name")
        return {"ok": True, "op": m.bootstrap(branch).view()}

    @app.post("/api/runtime/restart-kernel")
    def restart_kernel():
        m.restart_kernel()
        return {"ok": True}

    @app.post("/api/runtime/use")
    def use(body: dict):
        m.use_session(str(body.get("session", "")))
        return {"ok": True, "session": m.session}

    @app.post("/api/runtime/refresh")
    def refresh():
        m.refresh_sessions()
        if m.active:
            m.refresh_doctor()
            m.refresh_status()
        return {"ok": True, **m.state()}

    # ---------------------------------------------------------------- workflows
    @app.get("/api/workflows")
    def workflows():
        return {"ok": True, "workflows": m.workflows()}

    @app.post("/api/setup")
    def setup(body: dict):
        ids = body.get("workflows") or []
        if not isinstance(ids, list):
            raise ValueError("workflows must be a list")
        return {"ok": True, "op": m.setup([str(i) for i in ids]).view()}

    # ---------------------------------------------------------------- jobs
    @app.post("/api/jobs")
    async def submit(request: Request):
        form = await request.form()
        workflow = str(form.get("workflow") or "")
        try:
            params = json.loads(str(form.get("params") or "{}"))
        except ValueError:
            raise ValueError("params must be JSON") from None
        if not isinstance(params, dict):
            raise ValueError("params must be a JSON object")
        files: dict[str, list] = {}  # param -> uploads in order; params refer to them as "@upload:<k>"
        for key, val in form.multi_items():
            if key.startswith("file:") and hasattr(val, "read"):
                files.setdefault(key[5:], []).append((val.filename or "input", await val.read()))
        note = str(form.get("note") or "").strip()[:80] or None
        import anyio
        sub = await anyio.to_thread.run_sync(lambda: m.submit(workflow, params, files, note))
        return {"ok": True, "job": sub["job"], "submitted": sub}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        _check_job_id(job_id)
        return {"ok": True, **m.cancel(job_id)}

    @app.get("/files/{job_id}/{name}")
    def files(job_id: str, name: str):
        _check_job_id(job_id)
        p = (m.outputs / job_id / name).resolve()
        if not p.is_file() or m.outputs.resolve() not in p.parents:
            raise HTTPException(404)
        return FileResponse(p)

    @app.get("/assets/inputs/{name}")
    def sample_input(name: str):
        """The repo's sample inputs, so example values preview in the form."""
        from ccw.paths import repo_root
        base = (repo_root() / "assets" / "inputs").resolve()
        p = (base / name).resolve()
        if p.parent != base or not p.is_file():
            raise HTTPException(404)
        return FileResponse(p)

    # ---------------------------------------------------------------- frontend
    @app.middleware("http")
    async def no_stale_frontend(request, call_next):
        # the page and its JS/CSS change with every update of the repo: make the browser revalidate
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


def _check_job_id(job_id: str) -> None:
    if not re.fullmatch(r"[\w.-]{1,64}", job_id):
        raise HTTPException(400, "bad job id")
