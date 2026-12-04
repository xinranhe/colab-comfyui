"""Runtime + job state for the local web UI. Talks to Colab only through ccw.colab_cli.

One Manager per server process:
- every `colab exec` goes through one lock (the runtime kernel runs one thing at a time, and the CLI is
  happiest that way); calls are short: no long `wait`, the poller asks `wait --timeout 0` instead;
- runtime operations (start, bootstrap, stop, setup) run one at a time in a background thread and keep a
  log the UI shows;
- a poller thread refreshes sessions/usage, the runtime status and unfinished jobs, and downloads the
  outputs of finished jobs into <outputs>/<job>/;
- the runtime is reused: start does nothing for a session that already exists, bootstrap is skipped when
  ccw already answers there.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Callable

from ccw import colab_cli
from ccw.workflow import FILE_TYPES, list_ids, load

TERMINAL = {"success", "error", "interrupted", "lost", "done", "failed"}
# compute units/hour measured on this project's account (colab usage, 2026-12-04); others are learned
# while they run and saved in outputs/.ccw-web/rates.json
KNOWN_RATES = {"L4": 2.73}

# the poller's quick calls (doctor, status, wait --timeout 0) answer in seconds; one that is silent this long
# hit the `colab exec` hang: kill it, restart the kernel and retry once, so the page goes stale ~1-2 min
# at most (the default 360 s deadline is for real work)
POLL_DEADLINE_S = 60


def _now() -> float:
    return time.time()


class Op:
    """A background runtime operation with a log for the UI."""

    def __init__(self, kind: str, title: str):
        self.id = uuid.uuid4().hex[:8]
        self.kind, self.title = kind, title
        self.status = "running"
        self.started, self.finished = _now(), None
        self.log: list[str] = []
        self.error: str | None = None
        self.result: dict | None = None
        self.cancel_requested = False
        self.proc = None            # the colab subprocess running right now (killed on cancel)
        self.before: set[str] | None = None  # runtime ids on the account before a start (see stop)
        self.attempt = 0                     # start: `colab new` attempts so far
        self.next_try: float | None = None   # start: when the next attempt runs (waiting for a free GPU)
        self.acquired: str | None = None     # start: hardware of the runtime this start created
        self._cancel_ev = threading.Event()

    def set_proc(self, p) -> None:
        self.proc = p
        if self.cancel_requested:
            p.kill()

    def cancel(self) -> None:
        self.cancel_requested = True
        self._cancel_ev.set()
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def check(self) -> None:
        if self.cancel_requested:
            raise Cancelled("cancelled")

    def sleep(self, seconds: float) -> None:
        """Wait, but return at once (raising Cancelled) when the op is cancelled."""
        self._cancel_ev.wait(seconds)
        self.check()

    def add(self, line: str) -> None:
        self.log.append(colab_cli.clean(line) if "token=" in line else line[:500])
        del self.log[:-200]

    def view(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
                "cancelling": self.cancel_requested and self.status == "running",
                "started": self.started, "finished": self.finished, "error": self.error,
                "result": self.result, "log": self.log[-40:],
                "attempt": self.attempt, "next_try": self.next_try, "acquired": self.acquired}


class Manager:
    def __init__(self, outputs: Path, session: str = "ccw", gpu: str = "L4",
                 poll_s: float = 5.0, start_poller: bool = True, notify: bool = False):
        self.outputs = Path(outputs)
        self.web_dir = self.outputs / ".ccw-web"
        self.uploads_dir = self.web_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.session = session
        self.gpu = gpu
        self.poll_s = poll_s
        self.release_window_s = 60  # after cancelling a start: how long to watch for a late runtime
        self.retry_wait_s = 60      # keep-trying start: pause between `colab new` attempts
        self.notify = notify        # desktop notification (macOS) when a start gets its runtime
        self.exec_lock = threading.RLock()
        self.op_lock = threading.Lock()  # one runtime operation at a time
        self.state_lock = threading.RLock()
        self.ops: list[Op] = []
        self.sessions: list[dict] = []
        self.usage: dict = {}
        self.doctor: dict | None = None
        self.bootstrapped: bool | None = None
        self.status: dict | None = None
        self.last_error: str | None = None
        self.jobs: dict[str, dict] = self._load_jobs()
        self.rates: dict[str, float] = {**KNOWN_RATES, **self._load_json(self._rates_file, {})}
        self._uploaded: set[tuple[str, str]] = set()
        self._t_sessions = self._t_status = self._t_doctor = 0.0
        self._stop = threading.Event()
        if start_poller:
            threading.Thread(target=self._poll_loop, daemon=True, name="ccw-web-poller").start()

    # ------------------------------------------------------------------ persistence (local job index)
    @property
    def _jobs_file(self) -> Path:
        return self.web_dir / "jobs.json"

    def _load_jobs(self) -> dict[str, dict]:
        return self._load_json(self._jobs_file, {})

    @property
    def _rates_file(self) -> Path:
        return self.web_dir / "rates.json"

    @staticmethod
    def _load_json(path: Path, default):
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return default

    def _record_rate(self) -> None:
        """Remember compute units/hour per hardware type, as `colab usage` reports it while exactly one
        runtime runs (with more, the rate is a sum). Shown before starting the next one."""
        rate, hw = self.usage.get("rate_per_hour"), (self.active or {}).get("hardware")
        if hw and rate and len(self.sessions) == 1 and self.usage.get("assignments") == 1 \
                and self.rates.get(hw) != rate:
            self.rates[hw] = rate
            self._rates_file.write_text(json.dumps(self.rates, indent=1))

    def _save_jobs(self) -> None:
        tmp = self._jobs_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.jobs, indent=1))
        tmp.replace(self._jobs_file)

    # ------------------------------------------------------------------ runtime facts
    @property
    def active(self) -> dict | None:
        return next((s for s in self.sessions if s["name"] == self.session), None)

    def _ccw(self, *args: str, on_line: Callable[[str], None] | None = None, **kw) -> colab_cli.Result:
        t_ask = _now()
        with self.exec_lock:
            t0 = _now()
            r = colab_cli.ccw(self.session, *args, on_line=on_line, **kw)
        self._trace(f"ccw {' '.join(args)[:80]} lock_wait={t0 - t_ask:.1f}s run={_now() - t0:.1f}s rc={r.rc}"
                    + (f" error={r.error[:120]}" if r.error else ""))
        return r

    def _trace(self, line: str) -> None:
        """Timing of every call to the runtime, in outputs/.ccw-web/calls.log (to diagnose a stale page)."""
        try:
            f = self.web_dir / "calls.log"
            if f.exists() and f.stat().st_size > 1_000_000:
                f.replace(f.with_suffix(".log.1"))
            with f.open("a") as fh:
                fh.write(time.strftime("%H:%M:%S ") + line + "\n")
        except OSError:
            pass

    def refresh_sessions(self) -> None:
        try:
            self.sessions = colab_cli.sessions()
            self.usage = colab_cli.usage()
            self.last_error = None
        except colab_cli.ColabError as e:
            self.last_error = str(e)
        if not self.active:
            self.bootstrapped, self.doctor, self.status = None, None, None
        else:
            self._record_rate()
        self._t_sessions = _now()

    def refresh_doctor(self) -> None:
        if not self.active:
            return
        r = self._ccw("doctor", deadline_s=POLL_DEADLINE_S)
        data = r.json
        if data and data.get("ok"):
            self.doctor, self.bootstrapped = data, True
        elif any("No module named ccw" in ln for ln in r.lines):
            self.doctor, self.bootstrapped = None, False
        elif r.error:
            self.last_error = r.error
        self._t_doctor = _now()

    def refresh_status(self) -> None:
        if not self.active or not self.bootstrapped:
            return
        r = self._ccw("status", "--last", "40", deadline_s=POLL_DEADLINE_S)
        data = r.json
        if data and data.get("ok"):
            self.status = data
            for v in data.get("jobs") or []:
                self._merge_job(v)
        elif r.error:
            self.last_error = r.error
        self._t_status = _now()

    def poll_jobs(self) -> None:
        """Unfinished jobs: one `wait --timeout 0` for all of them; download finished outputs."""
        if not self.active or not self.bootstrapped:
            return
        with self.state_lock:
            ids = [j for j, v in self.jobs.items()
                   if v.get("status") not in TERMINAL and v.get("session") in (None, self.session)]
        if ids:
            r = self._ccw("wait", *ids, "--timeout", "0", deadline_s=POLL_DEADLINE_S)
            for v in (r.json or {}).get("jobs") or []:
                if v.get("kind") == "setup" and v.get("status") == "done" and \
                        self.jobs.get(v["job"], {}).get("status") != "done":
                    self._t_doctor = 0  # models changed: re-run doctor soon
                self._merge_job(v)
        self._download_finished()

    def _merge_job(self, view: dict) -> None:
        jid = view.get("job")
        if not jid:
            return
        with self.state_lock:
            cur = self.jobs.setdefault(jid, {"job": jid, "session": self.session, "source": "runtime"})
            cur.update({k: v for k, v in view.items() if v is not None})
            if "status" in view and "progress" not in view:
                cur.pop("progress", None)  # progress is only meaningful while sampling/decoding
            self._save_jobs()

    def _download_finished(self) -> None:
        with self.state_lock:
            todo = [(j, o) for j, v in self.jobs.items() if v.get("status") == "success"
                    for o in v.get("outputs") or [] if o.get("path")]
        for jid, o in todo:
            local = self.outputs / jid / Path(o["path"]).name
            if local.exists() and (o.get("bytes") is None or local.stat().st_size == o["bytes"]):
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            try:
                with self.exec_lock:
                    colab_cli.download(self.session, o["path"], str(local))
            except Exception as e:  # noqa: BLE001  (keep polling; retried next round)
                self.last_error = f"download {jid}: {e}"[:300]

    def local_files(self, jid: str) -> list[dict]:
        d = self.outputs / jid
        if not d.is_dir():
            return []
        return [{"name": p.name, "url": f"/files/{jid}/{p.name}", "bytes": p.stat().st_size,
                 "kind": _kind(p.name)} for p in sorted(d.iterdir()) if p.is_file()]

    # ------------------------------------------------------------------ poller
    def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001
                self.last_error = traceback.format_exc(limit=2)[-300:]
            self._stop.wait(self.poll_s)

    def tick(self) -> None:
        busy = self.op_lock.locked()
        if _now() - self._t_sessions > (10 if busy else 30):
            self.refresh_sessions()
        if not self.active or busy:
            return
        if self.bootstrapped is None or _now() - self._t_doctor > 300:
            self.refresh_doctor()
        self.poll_jobs()
        if _now() - self._t_status > 20:
            self.refresh_status()

    def close(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ operations
    @property
    def running_op(self) -> Op | None:
        return next((o for o in reversed(self.ops) if o.status == "running"), None)

    def _run_op(self, kind: str, title: str, fn: Callable[[Op], dict | None], wait: bool = False,
                queue: bool = False) -> Op:
        """Run fn in the background as the one runtime operation. queue=True waits for the current one
        (used by stop after it cancels a start) instead of refusing."""
        if not queue and not self.op_lock.acquire(blocking=False):
            running = self.running_op.title if self.running_op else "another operation"
            raise BusyError(f"busy: {running} is still running")
        op = Op(kind, title)
        self.ops.append(op)
        del self.ops[:-30]

        def body():
            if queue:
                self.op_lock.acquire()
            try:
                op.result = fn(op) or {}
                op.status = "done"
            except Cancelled:
                op.status = "cancelled"
                op.add("cancelled")
            except Exception as e:  # noqa: BLE001
                op.status, op.error = "failed", str(e)[:500]
                op.add(f"error: {op.error}")
            finally:
                op.finished = _now()
                self.op_lock.release()
                self._t_sessions = 0

        if wait:
            body()
        else:
            threading.Thread(target=body, daemon=True, name=f"ccw-web-{kind}").start()
        return op

    def start(self, gpu: str | None = None, wait: bool = False, retry: bool = True) -> Op:
        """Reuse the session or create it. With retry, a refusal because no GPU is free (Colab's
        "Service Unavailable") is retried every retry_wait_s until it works or Stop cancels; nothing
        bills while waiting. Other errors fail at once."""
        gpu = gpu or self.gpu

        def fn(op: Op):
            self.refresh_sessions()
            if self.active:
                op.add(f"reusing the running session '{self.session}' ({self.active.get('hardware')})")
            else:
                t0 = _now()
                while True:
                    op.attempt += 1
                    op.next_try = None
                    op.before = {a["id"] for a in colab_cli.assignments()}
                    op.add(f"attempt {op.attempt}: colab new -s {self.session}"
                           + (f" --gpu {gpu}" if gpu != "CPU" else "") + " (bills once granted; Stop cancels)")
                    try:
                        colab_cli.new(self.session, gpu=None if gpu == "CPU" else gpu, on_proc=op.set_proc)
                        break
                    except colab_cli.ColabError as e:
                        op.check()
                        if not (retry and no_capacity(str(e))):
                            raise
                        op.before = None  # nothing can be granted while we wait
                        op.next_try = _now() + self.retry_wait_s
                        op.add(f"{e}; trying again in {self.retry_wait_s:g} s")
                        op.sleep(self.retry_wait_s)
                op.check()
                self.refresh_sessions()
                hw = self.active.get("hardware") if self.active else gpu
                op.acquired = hw or gpu
                waited = _now() - t0
                op.add(f"session ready: {hw} (attempt {op.attempt}, {waited / 60:.1f} min)")
                self._notify(f"{op.acquired} runtime acquired",
                             f"Session '{self.session}' is up after {op.attempt} attempt(s), "
                             f"{waited / 60:.0f} min. It bills from now; installing ccw.")
            self._bootstrap(op, force=False)
            return {"session": self.session, "acquired": op.acquired}

        return self._run_op("start", f"Start {gpu} runtime" + (" (keep trying)" if retry else ""), fn, wait)

    def _notify(self, title: str, text: str) -> None:
        """Best-effort macOS notification (the page also notifies, for other systems)."""
        if not self.notify:
            return
        def q(v: str) -> str:
            return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        try:
            subprocess.run(["osascript", "-e", f"display notification {q(text)} with title {q('ccw: ' + title)} "
                            'sound name "Glass"'], timeout=10, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            pass

    def bootstrap(self, branch: str | None = None, wait: bool = False) -> Op:
        return self._run_op("bootstrap", "Bootstrap ccw on the runtime",
                            lambda op: self._bootstrap(op, force=True, branch=branch), wait)

    def _bootstrap(self, op: Op, force: bool, branch: str | None = None) -> dict:
        if not self.active:
            raise RuntimeError(f"no session '{self.session}'")
        if not force:
            self.refresh_doctor()
            if self.bootstrapped:
                op.add("ccw already installed on the runtime; skipping bootstrap")
                return {"doctor": self.doctor}
        op.add("bootstrap: clone/pull the repo, pip install, ccw doctor")
        with self.exec_lock:
            r = colab_cli.bootstrap(self.session, branch, on_line=op.add, on_proc=op.set_proc)
        op.check()
        if r.error or not (r.json or {}).get("ok"):
            raise RuntimeError(r.error or (r.json or {}).get("error") or "bootstrap failed")
        self.doctor, self.bootstrapped, self._t_doctor = r.json, True, _now()
        op.add(f"GPU: {self.doctor.get('gpu')}  CUDA {self.doctor.get('cuda')}")
        return {"doctor": self.doctor}

    def stop(self, wait: bool = False) -> Op:
        """Release the runtime. While a start (or bootstrap) is running, cancel it first: kill its `colab
        new`, then release whatever it created, including a runtime Colab granted just as the call was
        killed (it shows up unnamed, `[?]`; only ids that weren't there before the start are touched)."""
        running = self.running_op
        cancelled = running if running and running.kind in ("start", "bootstrap") else None
        if running and not cancelled:
            raise BusyError(f"busy: {running.title} is still running")
        if cancelled:
            cancelled.cancel()

        def fn(op: Op):
            if cancelled:
                op.add(f"cancelled: {cancelled.title}")
            self.refresh_sessions()
            if self.active:
                op.add(f"colab stop -s {self.session}")
                colab_cli.stop(self.session)
            elif cancelled and cancelled.before is not None:
                op.add("checking for a runtime the cancelled start may still have created "
                       f"(up to {self.release_window_s:g} s)")
                deadline = _now() + self.release_window_s
                while _now() < deadline:
                    new = [a for a in colab_cli.assignments() if a["id"] not in cancelled.before]
                    for a in new:
                        if a["name"]:
                            op.add(f"colab stop -s {a['name']}")
                            colab_cli.stop(a["name"])
                        else:
                            op.add(f"releasing unnamed runtime {a['id'][:24]}…")
                            colab_cli.release_endpoint(a["id"])
                    if new:
                        break
                    time.sleep(min(5, self.release_window_s / 3))
                else:
                    op.add("no runtime was created")
            else:
                op.add(f"no session '{self.session}' to stop")
            self.refresh_sessions()
            return {}

        title = f"Cancel start and release '{self.session}'" if cancelled else f"Stop runtime '{self.session}'"
        return self._run_op("stop", title, fn, wait, queue=bool(cancelled))

    def restart_kernel(self) -> None:
        with self.exec_lock:
            colab_cli.restart_kernel(self.session)

    def use_session(self, name: str) -> None:
        if not re.fullmatch(r"[\w.-]{1,64}", name):
            raise ValueError("bad session name")
        self.session = name
        self.bootstrapped, self.doctor, self.status = None, None, None
        self._t_sessions = self._t_doctor = 0

    def setup(self, workflow_ids: list[str], wait: bool = False) -> Op:
        known = set(list_ids())
        bad = [w for w in workflow_ids if w not in known]
        if bad or not workflow_ids:
            raise ValueError(f"unknown workflows {bad}")

        def fn(op: Op):
            if not self.active or not self.bootstrapped:
                raise RuntimeError("start and bootstrap the runtime first")
            op.add(f"ccw setup {' '.join(workflow_ids)} (runs in the background on the runtime)")
            r = self._ccw("setup", *workflow_ids, on_line=op.add)
            data = r.json or {}
            if r.error or not data.get("ok"):
                raise RuntimeError(r.error or data.get("error") or "; ".join(data.get("problems") or []) or
                                   "setup failed")
            self._merge_job({"job": data["job"], "kind": "setup", "status": "running",
                             "workflows": workflow_ids, "created": _now()})
            op.add(f"setup job {data['job']} started; progress shows in the jobs list")
            return {"job": data["job"]}

        return self._run_op("setup", f"Set up {', '.join(workflow_ids)}", fn, wait)

    # ------------------------------------------------------------------ renders
    def upload_input(self, filename: str, data: bytes) -> str:
        """Put a user file on the runtime under /content/inputs/; returns its runtime path."""
        digest = hashlib.sha1(data).hexdigest()[:12]
        stem = re.sub(r"[^\w.-]+", "_", Path(filename).stem)[:40] or "input"
        ext = re.sub(r"[^\w.]", "", Path(filename).suffix.lower())[:8]
        name = f"{digest}_{stem}{ext}"
        remote = f"{colab_cli.INPUTS_DIR}/{name}"
        if (self.session, name) in self._uploaded:
            return remote
        local = self.uploads_dir / name
        local.write_bytes(data)
        with self.exec_lock:
            colab_cli.upload(self.session, str(local), remote)
        self._uploaded.add((self.session, name))
        return remote

    def submit(self, workflow_id: str, params: dict, files: dict[str, list[tuple[str, bytes]]],
               note: str | None = None) -> dict:
        """params: file values are runtime paths, `job:<id>`, or "@upload:<k>" = the k-th uploaded file for
        that param (in `files[param]`). List params take a list of those."""
        if not self.active or not self.bootstrapped:
            raise RuntimeError("the runtime is not ready: start it (and bootstrap) first")
        wf = load(workflow_id)
        params = {k: v for k, v in params.items() if v not in (None, "", [])}
        for name in files:
            spec = wf.params.get(name)
            if not spec or spec.get("type") not in FILE_TYPES:
                raise ValueError(f"{name!r} is not a file input of {workflow_id}")
            if name not in params:  # uploads without a value: use them (all of them for a list)
                refs = [f"@upload:{k}" for k in range(len(files[name]))]
                params[name] = refs if spec.get("list") else refs[0]

        def resolve(name: str, v):
            if isinstance(v, str) and v.startswith("@upload:"):
                k = int(v.split(":", 1)[1])
                try:
                    filename, data = files[name][k]
                except (KeyError, IndexError):
                    raise ValueError(f"{name}: no uploaded file #{k}") from None
                if not data:
                    raise ValueError(f"{name}: uploaded file {filename!r} is empty")
                return self.upload_input(filename, data)
            return v

        for name, v in list(params.items()):
            params[name] = [resolve(name, x) for x in v] if isinstance(v, list) else resolve(name, v)
        wf.coerce_params(params)  # fail fast locally with the same rules the runtime uses
        payload = [{**params, **({"name": note} if note else {})}]
        batch = self.uploads_dir / f"batch_{uuid.uuid4().hex[:8]}.json"
        batch.write_text(json.dumps(payload))
        remote_batch = f"/content/ccw-web/{batch.name}"
        with self.exec_lock:
            colab_cli.upload(self.session, str(batch), remote_batch)
            r = colab_cli.ccw(self.session, "run", workflow_id, "--batch", remote_batch, retry=False)
        data = r.json or {}
        if r.error or not data.get("ok"):
            raise RuntimeError(r.error or data.get("error") or "run failed")
        sub = data["submitted"][0]
        self._merge_job({"job": sub["job"], "kind": "render", "workflow": workflow_id, "status": "queued",
                         "params": sub.get("params"), "note": note, "created": _now(),
                         "queue_position": sub.get("queue_position"), "source": "web"})
        return sub

    def cancel(self, job_id: str) -> dict:
        r = self._ccw("cancel", job_id, retry=False)
        data = r.json or {}
        if r.error or not data.get("ok"):
            raise RuntimeError(r.error or data.get("error") or "cancel failed")
        self._merge_job({"job": job_id, "status": data.get("status", "interrupted")})
        return data

    # ------------------------------------------------------------------ views
    def workflows(self) -> list[dict]:
        out = []
        ready = (self.doctor or {}).get("workflows") or {}
        for wid in list_ids():
            wf = load(wid)
            d = wf.describe()
            for name, spec in wf.params.items():
                d["params"][name].update({k: spec[k] for k in ("choices", "multiple_of") if k in spec})
                if spec.get("list"):
                    d["params"][name]["list"] = {"max": spec["list"]["max"],
                                                 "min": 1 if spec.get("required") else spec["list"].get("min", 0)}
            ex_file = wf.dir / "examples.json"
            d["examples"] = json.loads(ex_file.read_text()) if ex_file.exists() else []
            r = ready.get(wid)
            d["ready"] = None if r is None else (not r.get("models_missing") and r.get("gpu_ok", True))
            d["models_missing"] = (r or {}).get("models_missing")
            out.append(d)
        return out

    def state(self) -> dict:
        with self.state_lock:
            jobs = sorted(self.jobs.values(), key=lambda v: v.get("created") or 0, reverse=True)[:60]
            jobs = [{**j, "files": self.local_files(j["job"])} for j in jobs]
        doc = self.doctor or {}
        st = self.status or {}
        return {
            "session": self.session, "gpu_default": self.gpu,
            "sessions": self.sessions, "usage": self.usage, "rates": self.rates,
            "runtime": {
                "exists": bool(self.active), "hardware": (self.active or {}).get("hardware"),
                "bootstrapped": self.bootstrapped,
                "gpu": doc.get("gpu"), "cuda": doc.get("cuda"), "vram_gb": doc.get("vram_gb"),
                "disk_free_gb": doc.get("disk_free_gb"),
                "comfyui_running": st.get("comfyui_running"), "queue": st.get("queue"),
                "vram_used_gb": st.get("vram_used_gb"),
            },
            "busy": self.op_lock.locked(), "native_notify": self.notify,
            "starting": bool(self.running_op and self.running_op.kind in ("start", "bootstrap")),
            "ops": [o.view() for o in reversed(self.ops[-8:])],
            "jobs": jobs,
            "error": self.last_error,
        }


def no_capacity(msg: str) -> bool:
    """A `colab new` failure that means "no GPU free right now", worth retrying later."""
    return bool(re.search(r"available right now|service unavailable|no backend|capacity|try again later",
                          msg, re.I))


class BusyError(RuntimeError):
    pass


class Cancelled(Exception):
    pass


def _kind(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        return "image"
    if ext in (".mp4", ".webm", ".mov"):
        return "video"
    if ext in (".wav", ".flac", ".mp3", ".m4a"):
        return "audio"
    return "file"
