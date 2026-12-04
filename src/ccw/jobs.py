"""Jobs: background setup and ComfyUI renders. All state is on disk under CCW_HOME/jobs, so it
survives kernel restarts and reconnects (a new `colab exec` or notebook kernel on the same runtime)."""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

from . import comfy, media, models, paths, runtime
from .workflow import WorkflowError, load as load_workflow, validate

TERMINAL = {"success", "error", "interrupted", "failed", "done"}


# ---------------------------------------------------------------- records

def new_id(prefix: str) -> str:
    return f"{prefix}-{time.strftime('%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def _path(job_id: str) -> Path:
    return paths.jobs_dir() / f"{job_id}.json"


def save(rec: dict) -> dict:
    paths.ensure_dirs()
    tmp = _path(rec["job"]).with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(_path(rec["job"]))
    return rec


def load(job_id: str) -> dict:
    p = _path(job_id)
    if not p.exists():
        raise KeyError(f"unknown job {job_id!r}")
    return json.loads(p.read_text())


def all_jobs() -> list[dict]:
    if not paths.jobs_dir().exists():
        return []
    recs = [json.loads(p.read_text()) for p in paths.jobs_dir().glob("*.json")]
    return sorted(recs, key=lambda r: r.get("created", 0))


def facts(refresh: bool = False) -> dict:
    """GPU facts cached for the life of the runtime (nvidia-smi + torch probe takes seconds)."""
    p = paths.home() / "facts.json"
    if not refresh and p.exists():
        return json.loads(p.read_text())
    f = runtime.gpu_facts()
    paths.home().mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(f))
    return f


# ---------------------------------------------------------------- setup (background worker)

def submit_setup(workflow_ids: list[str], comfy_ref: str | None = None, start_server: bool = True) -> dict:
    wfs = [load_workflow(w) for w in workflow_ids]  # fail fast on bad ids
    f = facts()
    problems = sorted({p for w in wfs for p in runtime.gpu_problems(f, w.requires.get("gpu"))})
    if problems:
        return {"ok": False, "error": "runtime does not meet workflow GPU requirements",
                "problems": problems, "facts": f}
    running = [r for r in all_jobs() if r["kind"] == "setup" and r.get("status") == "running"
               and _alive(r.get("pid"))]
    if running:
        return {"ok": True, "job": running[0]["job"], "note": "setup already running"}
    job_id = new_id("setup")
    log_path = paths.logs_dir() / f"{job_id}.log"
    rec = save({"job": job_id, "kind": "setup", "workflows": workflow_ids, "comfy_ref": comfy_ref,
                "start_server": start_server, "created": time.time(), "status": "running",
                "steps": {}, "log": str(log_path)})
    paths.ensure_dirs()
    proc = subprocess.Popen([sys.executable, "-m", "ccw", "_setup-worker", job_id],
                            stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    rec["pid"] = proc.pid
    save(rec)
    return {"ok": True, "job": job_id, "workflows": workflow_ids}


def run_setup_worker(job_id: str) -> None:
    """Runs detached. Installs ComfyUI and downloads models in parallel, then starts the server."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    rec = load(job_id)
    lock = threading.Lock()  # steps are recorded from parallel threads: serialize read-modify-write

    def step(step_name: str, state: str, **extra):
        with lock:
            r = load(job_id)
            r["steps"][step_name] = {"state": state, "t": round(time.time() - r["created"], 1), **extra}
            save(r)

    def log(msg):
        print(time.strftime("[%H:%M:%S] ") + msg, flush=True)

    try:
        registry = models.load_registry()
        f = facts()
        wanted: dict[str, dict] = {}
        for w in rec["workflows"]:
            for mid in load_workflow(w).model_ids:
                wanted[mid] = models.resolve(mid, f, registry)
        cfg = registry.get("comfyui") or {}
        ref = rec.get("comfy_ref") or cfg.get("ref")

        def do_comfy():
            step("comfyui", "running", ref=ref)
            commit = runtime.install_comfy(cfg.get("repo", "https://github.com/comfyanonymous/ComfyUI.git"),
                                           ref, log=log)
            step("comfyui", "done", commit=commit)

        def do_model(spec):
            step(f"model:{spec['id']}", "running", file=spec["name"])
            r = models.download(spec, log=log)
            step(f"model:{spec['id']}", "done", file=spec["name"], cached=r["cached"])

        # install_comfy uses `git init` + fetch + checkout, so it works even though the model
        # downloads below are already writing into ComfyUI/models/ in parallel.
        paths.comfy_root().mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(do_comfy)] + [ex.submit(do_model, s) for s in wanted.values()]
            for fut in futs:
                fut.result()
        if rec.get("start_server", True):
            step("server", "running")
            info = runtime.start_comfy(log=log)
            client = comfy.Client()
            oi = client.object_info(refresh=True)
            need = sorted({n for w in rec["workflows"] for n in load_workflow(w).requires.get("nodes", [])})
            missing = [n for n in need if n not in oi]
            if missing:
                raise RuntimeError(f"ComfyUI is missing node types {missing}")
            step("server", "done", url=info["url"], node_types=len(oi))
        r = load(job_id)
        r.update(status="done", finished=time.time())
        save(r)
        log("setup done")
    except Exception as e:  # noqa: BLE001 - report every failure into the job record
        r = load(job_id)
        r.update(status="failed", error=f"{type(e).__name__}: {e}"[:3000], finished=time.time())
        save(r)
        log(f"setup failed: {e}")
        raise


def _alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True
    # zombie check (child processes of this interpreter)
    try:
        st = Path(f"/proc/{pid}/stat").read_text().split()[2]
        return st != "Z"
    except OSError:
        return True


# ---------------------------------------------------------------- renders

SUFFIXES = {"image": {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
            "video": {".mp4", ".webm", ".mov", ".mkv", ".gif"},
            "audio": {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".mp4"}}


def resolve_input(value: str, kind: str) -> Path:
    """Turn a file param value into a file on the runtime.

    - `job:<id>`              first output of a finished job; for an image param fed from a video
                              output, its last frame (chain shots / image -> video)
    - `job:<id>:first`        ... its first frame instead
    - absolute path, or a path relative to the current directory or the repo root
      (sample inputs live in assets/inputs/)
    """
    if value.startswith("job:"):
        parts = value.split(":")
        rec = load(parts[1])
        outs = [o for o in rec.get("outputs") or [] if o.get("type", "output") == "output"]
        if rec.get("status") != "success" or not outs:
            raise WorkflowError(f"{value}: job is {rec.get('status')!r} with no outputs yet; wait for it first")
        src = Path(outs[0]["path"])
        if kind == "image" and src.suffix.lower() in SUFFIXES["video"]:
            which = parts[2] if len(parts) > 2 else "last"
            return media.extract_frame(src, which, paths.home() / "derived" / f"{parts[1]}_{which}.png")
        p = src
    else:
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = next((c for c in (Path.cwd() / p, paths.repo_root() / p) if c.exists()), Path.cwd() / p)
    if not p.exists():
        raise WorkflowError(f"input file {value!r} not found on the runtime (tried cwd and repo root)")
    if kind in SUFFIXES and p.suffix.lower() not in SUFFIXES[kind]:
        raise WorkflowError(f"input {value!r} ({p.suffix}) is not a {kind} file")
    return p


def submit_render(workflow_id: str, params: dict, client: comfy.Client | None = None,
                  note: str | None = None) -> dict:
    client = client or comfy.Client()
    if not client.ready():
        return {"ok": False, "error": "ComfyUI is not running; run `ccw setup <workflow>` first"}
    wf = load_workflow(workflow_id)
    values = wf.coerce_params(params)
    job_id = new_id("r")
    uploads = {}

    def upload(v: str, kind: str) -> str:
        # ComfyUI's /upload/image stores any file type into input/ (its UI uploads audio/video the same way)
        name = client.upload_image(resolve_input(v, kind), content_name=True)
        uploads[v] = name
        return name

    graph = wf.render(values, facts(), output_prefix=f"ccw/{job_id}", upload=upload)
    graph, warnings = validate(graph, client.object_info(), uploaded=set(uploads.values()))
    prompt_id = client.submit(graph)
    rec = save({"job": job_id, "kind": "render", "workflow": workflow_id, "params": values,
                "prompt_id": prompt_id, "created": time.time(), "status": "queued", "note": note,
                "uploads": uploads, "warnings": warnings})
    q = client.queue()
    pos = q["pending"].index(prompt_id) + 1 if prompt_id in q["pending"] else 0
    return {"ok": True, "job": job_id, "workflow": workflow_id, "params": _short(values),
            "queue_position": pos, "warnings": warnings}


def _short(values: dict) -> dict:
    return {k: (v[:80] + "...") if isinstance(v, str) and len(v) > 80 else v for k, v in values.items()}


_PROGRESS = re.compile(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+)")


def progress_from_log(text: str) -> dict | None:
    """Progress of the running prompt from ComfyUI's log: last sampler step (tqdm) plus the last
    non-progress line, which says what happens outside sampling (model loading, VAE decode)."""
    text = text.replace("\r", "\n")
    cut = text.rfind("Prompt executed in")  # ignore the previous job's output
    if cut != -1:
        text = text[text.find("\n", cut) + 1:]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    out: dict = {}
    hits = _PROGRESS.findall("\n".join(lines))
    if hits:
        _, done, total = hits[-1]
        out.update(step=int(done), steps=int(total))
    others = [ln for ln in lines if not _PROGRESS.search(ln)]
    if others:
        last = re.sub(r"^\[\w+\]\s*", "", others[-1])
        out["last_log"] = last[:160]
        if out.get("step") and out["step"] == out.get("steps") and lines.index(others[-1]) > max(
                i for i, ln in enumerate(lines) if _PROGRESS.search(ln)):
            out["phase"] = "decoding"
    if "step" in out and "phase" not in out:
        out["phase"] = "sampling"
    return out or None


def _progress_from_log() -> dict | None:
    return progress_from_log(runtime.tail(runtime.comfy_log_path(), 60))


def state(job_id: str, client: comfy.Client | None = None, probe: bool = True) -> dict:
    rec = load(job_id)
    if rec["kind"] == "setup":
        alive = _alive(rec.get("pid"))
        if rec["status"] == "running" and not alive:
            rec.update(status="failed", error=rec.get("error") or "setup worker died; see log")
            save(rec)
        out = {"job": job_id, "kind": "setup", "status": rec["status"], "created": rec["created"],
               "workflows": rec.get("workflows"),
               "elapsed_s": round((rec.get("finished") or time.time()) - rec["created"], 1),
               "steps": {k: v["state"] for k, v in rec["steps"].items()}}
        if rec.get("error"):
            out["error"] = rec["error"]
        if rec["status"] != "done":
            out["log_tail"] = runtime.tail(Path(rec["log"]), 4)
        return out

    if rec["status"] in TERMINAL:
        return _render_view(rec)
    client = client or comfy.Client()
    hist = client.history(rec["prompt_id"])
    if hist is None:
        q = client.queue()
        if rec["prompt_id"] in q["running"]:
            rec["status"] = "running"
            rec.setdefault("started_seen", time.time())
        elif rec["prompt_id"] in q["pending"]:
            rec["status"] = "queued"
        else:
            rec["status"] = "lost"  # server restarted: prompt gone
        save(rec)
        view = _render_view(rec)
        if rec["status"] == "running":
            prog = _progress_from_log()
            if prog:
                view["progress"] = prog
        elif rec["status"] == "queued":
            view["queue_position"] = q["pending"].index(rec["prompt_id"]) + 1
        return view
    summary = comfy.status_summary(hist)
    rec.update(status=summary["status"], finished=time.time(), render_s=summary.get("render_s"))
    if summary.get("error"):
        rec["error"] = summary["error"]
    files = comfy.output_files(hist)
    rec["outputs"] = [{**f, **(media.probe(f["path"]) if probe else {})} for f in files
                      if f["type"] == "output"]
    save(rec)
    return _render_view(rec)


def _render_view(rec: dict) -> dict:
    out = {"job": rec["job"], "kind": "render", "workflow": rec["workflow"], "status": rec["status"],
           "created": rec["created"],
           "elapsed_s": round((rec.get("finished") or time.time()) - rec["created"], 1)}
    if rec.get("params"):
        out["params"] = _short(rec["params"])
    for k in ("note", "render_s", "error", "outputs"):
        if rec.get(k) is not None:
            out[k] = rec[k]
    return out


def wait_jobs(job_ids: list[str], timeout: float = 270, poll: float | None = None,
              client: comfy.Client | None = None) -> dict:
    """Block until every job is terminal or `timeout` passes. Keep timeout <= 270 s so one remote call stays bounded.

    Prints a short `[ccw] …` progress line every CCW_HEARTBEAT_S seconds (default 20; 0 = off). Remote
    runners drop a connection that has been silent for about a minute (`colab exec` hangs on the next call;
    its default idle timeout is 30 s), so long waits must not be silent. The last line stays the JSON."""
    poll = poll if poll is not None else float(os.environ.get("CCW_POLL_S", "5"))
    beat = float(os.environ.get("CCW_HEARTBEAT_S", "20"))
    client = client or comfy.Client()
    t0 = time.time()
    t_end, next_beat = t0 + timeout, t0 + beat
    while True:
        views = [state(j, client) for j in job_ids]
        done = all(v["status"] in TERMINAL or v["status"] == "lost" for v in views)
        if done or time.time() >= t_end:
            return {"ok": True, "done": done, "jobs": views}
        if beat > 0 and time.time() >= next_beat:
            print(f"[ccw] {time.time() - t0:.0f}s " + "; ".join(_beat(v) for v in views), flush=True)
            next_beat = time.time() + beat
        time.sleep(poll)


def _beat(v: dict) -> str:
    """One job in a few words: id status [step n/N | phase | setup steps done/total]."""
    out = f"{v.get('job')} {v.get('status')}"
    p = v.get("progress") or {}
    if p.get("step"):
        out += f" {p['step']}/{p.get('steps')}"
    if p.get("phase"):
        out += f" {p['phase']}"
    steps = v.get("steps")
    if isinstance(steps, dict) and steps:
        out += f" {sum(1 for s in steps.values() if (s.get('state') if isinstance(s, dict) else s) == 'done')}/{len(steps)} steps"
    return out


def cancel(job_id: str, client: comfy.Client | None = None) -> dict:
    client = client or comfy.Client()
    rec = load(job_id)
    if rec["kind"] != "render":
        return {"ok": False, "error": "only render jobs can be cancelled"}
    q = client.queue()
    if rec["prompt_id"] in q["pending"]:
        client.delete_pending([rec["prompt_id"]])
    elif rec["prompt_id"] in q["running"]:
        client.interrupt()
    rec.update(status="interrupted", finished=time.time())
    save(rec)
    return {"ok": True, "job": job_id, "status": "interrupted"}
