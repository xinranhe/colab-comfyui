"""Local-side client for Google's Colab CLI (`colab`): runtimes, files, and `ccw` commands on the runtime.

Used by tools/ccw_remote.py, tools/ccw_pull.py and the local web UI (ccw_web). Stdlib only, so the tools
run without installing anything; it never runs on the runtime itself.

Every `ccw` call goes through `colab exec` as Python that runs an argv list (no shell, no IPython `!`
interpolation), streams the output and reports the exit code after a sentinel line. `colab exec` can hang
(after a long silence or idle time): each call has a hard deadline, and on a hang the kernel is restarted
(the VM, files, jobs and ComfyUI stay). Read-only commands are retried once; others are not, because a
`run` may already have been submitted.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import selectors
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

REPO_URL = "https://github.com/xinranhe/colab-comfyui"
REPO_DIR = "/content/colab-comfyui"
INPUTS_DIR = "/content/inputs"
DEADLINE_S = 360      # every ccw command is bounded (waits <= 270 s), plus slack for startup
IDLE_TIMEOUT_S = 120  # colab exec fails after this long without output; ccw prints every 20 s
READ_ONLY = {"doctor", "workflows", "status", "outputs", "wait", "thumb", "bootstrap"}
SENTINEL = "__ccw_remote_rc="


class ColabError(RuntimeError):
    pass


@contextlib.contextmanager
def exec_lock(session: str) -> Iterator[None]:
    """Machine-wide lock per session: agents' tools and the web UI take turns on the runtime kernel, so
    one's long `wait` is never mistaken for a hang by the other (the deadline starts after the lock)."""
    d = Path(os.environ.get("CCW_LOCK_DIR") or Path.home() / ".cache" / "ccw")
    d.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w.-]", "_", session)
    with open(d / f"exec-{safe}.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def clean(msg: str) -> str:
    """A `colab` error line without the runtime proxy token it may carry inside a URL."""
    msg = (msg or "").strip()
    if "token=" in msg:
        msg = msg.split("http")[0].strip() or "colab failed (details hidden: they contain a token)"
    return msg[:300]


def colab(*args: str, stdin: str | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["colab", *args], input=stdin, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise ColabError("the `colab` CLI is not installed: uv tool install google-colab-cli") from None


def _last_error(cp: subprocess.CompletedProcess, default: str) -> str:
    """The useful part of a failed `colab` call: the exception line of a traceback (with its wrapped
    continuation lines) or the last `[colab] …` message on stderr; stdout progress lines are ignored."""
    err = [ln.rstrip() for ln in (cp.stderr or "").splitlines() if ln.strip()]
    msg = ""
    for i in range(len(err) - 1, -1, -1):
        if re.match(r"^[A-Za-z_.]*(Error|Exception)\b.*:", err[i]):
            msg = " ".join([err[i].strip()] + [x.strip() for x in err[i + 1:]
                                               if not x.lstrip().startswith(("│", "╰", "╭"))])
            break
    if not msg:
        msg = next((ln.strip() for ln in reversed(err) if not ln.lstrip().startswith(("│", "╰", "╭"))), "")
    if not msg:
        out = [ln.strip() for ln in (cp.stdout or "").splitlines() if ln.strip()]
        msg = out[-1] if out else default
    msg = re.sub(r"https?://\S+", "<url>", msg)
    if "Service Unavailable" in msg and "accelerator=" in (cp.stderr or ""):
        acc = re.findall(r"accelerator=([A-Z]\w*)", cp.stderr or "")  # the URL's, not source lines
        msg = f"no {acc[-1] if acc else 'GPU'} available right now (Colab answered Service Unavailable)"
    return clean(msg)


# ------------------------------------------------------------------------------------------ sessions

_ROW = re.compile(r"^\[(?P<name>[^\]?]+)\]\s+(?P<id>\S+)\s*\|(?P<rest>.*)$")


_ANY_ROW = re.compile(r"^\[(?P<name>[^\]]+)\]\s+(?P<id>\S+)\s*\|(?P<rest>.*)$")


def assignments() -> list[dict]:
    """Every runtime on the account, as `colab sessions` lists it: [{name, id, hardware, …}]. name is None
    for one the CLI has no local record of (shown as `[?]`): e.g. opened in a Colab browser tab, or a
    `colab new` that was interrupted after Colab had granted the runtime. `[colab] …` lines are messages."""
    cp = colab("sessions")
    if cp.returncode != 0:
        raise ColabError(_last_error(cp, "colab sessions failed"))
    out = []
    for line in cp.stdout.splitlines():
        m = _ANY_ROW.match(line.strip())
        if not m or m["name"] == "colab":
            continue
        row = {"name": None if m["name"] == "?" else m["name"], "id": m["id"]}
        for part in m["rest"].split("|"):
            if ":" in part:
                k, v = part.split(":", 1)
                row[k.strip().lower()] = v.strip()
        out.append(row)
    return out


def sessions() -> list[dict]:
    """Named sessions (the ones `colab -s NAME …` can address)."""
    return [a for a in assignments() if a["name"]]


def pick_session(given: str | None) -> str:
    if given:
        return given
    names = [s["name"] for s in sessions()]
    if len(names) == 1:
        return names[0]
    if not names:
        raise ColabError("no active Colab session; create one with `colab new -s ccw --gpu L4`")
    raise ColabError(f"several sessions {names}: pass -s NAME")


def usage() -> dict:
    """{balance, rate_per_hour, assignments} from `colab usage` (missing keys when not reported)."""
    cp = colab("usage")
    if cp.returncode != 0:
        raise ColabError(_last_error(cp, "colab usage failed"))
    out: dict = {}
    for key, pat in (("balance", r"balance:\s*([\d.]+)"), ("rate_per_hour", r"rate:\s*([\d.]+)"),
                     ("assignments", r"assignments:\s*(\d+)")):
        m = re.search(pat, cp.stdout, re.I)
        if m:
            out[key] = float(m[1]) if "." in m[1] else int(m[1])
    return out


def new(name: str, gpu: str | None = None, timeout: float = 600,
        on_proc: Callable[[subprocess.Popen], None] | None = None) -> None:
    """`colab new`. on_proc receives the process, so a caller can kill it to cancel (the CLI retries a busy
    GPU pool for ~3 min). A kill can still leave a granted runtime behind: see release_new_since()."""
    args = ["colab", "new", "-s", name] + (["--gpu", gpu] if gpu else [])
    try:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except FileNotFoundError:
        raise ColabError("the `colab` CLI is not installed: uv tool install google-colab-cli") from None
    if on_proc:
        on_proc(p)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
    if p.returncode != 0:
        if p.returncode < 0:
            raise ColabError("colab new was stopped")
        raise ColabError(_last_error(subprocess.CompletedProcess(args, p.returncode, out, err), "colab new failed"))


def stop(name: str) -> None:
    cp = colab("stop", "-s", name, timeout=120)
    if cp.returncode != 0:
        raise ColabError(_last_error(cp, "colab stop failed"))


def release_endpoint(endpoint: str) -> None:
    """Release a runtime that has no session name (`[?]`), by its endpoint id. `colab stop` can't address
    it, so this calls the CLI's own client (google-colab-cli internals, checked with 0.8.0) in the CLI's
    Python. Only use it for an endpoint you know you created."""
    import shutil
    exe = shutil.which("colab")
    if not exe:
        raise ColabError("the `colab` CLI is not installed")
    py = open(exe).readline()[2:].strip()
    code = ("import sys\nfrom colab_cli.common import state\n"
            "state.client.unassign(sys.argv[1])\nprint('released')\n")
    try:
        cp = subprocess.run([py, "-c", code, endpoint], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ColabError(f"could not release runtime {endpoint}: {e}") from None
    if cp.returncode != 0 or "released" not in cp.stdout:
        raise ColabError(f"could not release runtime {endpoint}: " + _last_error(cp, "unassign failed"))


def restart_kernel(name: str) -> None:
    colab("restart-kernel", "-s", name, timeout=120)


def upload(name: str, local: str, remote: str, timeout: float = 900) -> None:
    run_ccw(name, ["mkdir", "-p", remote.rsplit("/", 1)[0]], retry=True, deadline_s=60)
    cp = colab("upload", "-s", name, str(local), remote, timeout=timeout)
    if cp.returncode != 0 or "Upload failed" in (cp.stdout + cp.stderr):
        raise ColabError(_last_error(cp, "colab upload failed"))


def download(name: str, remote: str, local: str, timeout: float = 900) -> None:
    cp = colab("download", "-s", name, remote, str(local), timeout=timeout)
    if cp.returncode != 0:
        raise ColabError(_last_error(cp, "colab download failed"))


# ------------------------------------------------------------------------------------------ ccw calls

def kernel_code(argv: list[str]) -> str:
    """Python for the remote kernel: run argv, stream its output line by line, report the exit code."""
    return (
        "import json, subprocess\n"
        f"_argv = json.loads({json.dumps(json.dumps(argv))})\n"
        f"_cwd = next((d for d in ({REPO_DIR!r}, '/content') if __import__('os').path.isdir(d)), None)\n"
        "_p = subprocess.Popen(_argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,"
        " bufsize=1, cwd=_cwd)\n"
        "for _line in _p.stdout:\n"
        "    print(_line, end='', flush=True)\n"
        f"print({SENTINEL!r} + str(_p.wait()), flush=True)\n"
    )


def bootstrap_argv(branch: str | None = None) -> list[str]:
    get = (f"git clone -q {REPO_URL} {REPO_DIR} 2>/dev/null; cd {REPO_DIR} && "
           + (f"git fetch -q origin {branch} && git checkout -q -B {branch} FETCH_HEAD"
              if branch else "git checkout -q main && git pull -q --ff-only"))
    return ["bash", "-c", f"{get} && pip install -q -e {REPO_DIR} && python -m ccw doctor"]


@dataclass
class Result:
    rc: int
    lines: list[str] = field(default_factory=list)
    error: str | None = None  # set when colab itself failed or hung (no exit code from the runtime)

    @property
    def json(self) -> dict | None:
        """The last JSON object line (ccw's result), if any."""
        for line in reversed(self.lines):
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except ValueError:
                    return None
        return None


def _stream(p: subprocess.Popen, deadline_s: float, on_line: Callable[[str], None] | None,
            lines: list[str]) -> int | None:
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    end = time.time() + deadline_s
    while True:
        left = end - time.time()
        if left <= 0 or not sel.select(timeout=left):
            raise subprocess.TimeoutExpired(p.args, deadline_s)
        line = p.stdout.readline()
        if not line:  # colab exec exited without the sentinel
            return None
        if line.startswith(SENTINEL):
            return int(line[len(SENTINEL):].strip() or 1)
        line = line.rstrip("\n")
        lines.append(line)
        if on_line:
            on_line(line)


def run_ccw(session: str, argv: list[str], retry: bool = False, deadline_s: float | None = None,
            on_line: Callable[[str], None] | None = None,
            on_proc: Callable[[subprocess.Popen], None] | None = None) -> Result:
    """Run argv on the runtime. on_line gets each output line as it arrives; on_proc the `colab exec`
    process (kill it to cancel; the runtime command itself may keep running)."""
    with exec_lock(session):
        return _run_ccw(session, argv, retry, deadline_s, on_line, on_proc)


def _run_ccw(session: str, argv: list[str], retry: bool, deadline_s: float | None,
             on_line: Callable[[str], None] | None,
             on_proc: Callable[[subprocess.Popen], None] | None = None) -> Result:
    code = kernel_code(argv)
    deadline_s = deadline_s or DEADLINE_S
    for attempt in (1, 2):
        lines: list[str] = []
        try:
            p = subprocess.Popen(["colab", "exec", "-s", session, "--timeout", str(IDLE_TIMEOUT_S)],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True)
        except FileNotFoundError:
            return Result(1, [], "the `colab` CLI is not installed: uv tool install google-colab-cli")
        if on_proc:
            on_proc(p)
        p.stdin.write(code)
        p.stdin.close()
        try:
            rc = _stream(p, deadline_s, on_line, lines)
        except subprocess.TimeoutExpired:
            p.kill()
            restart_kernel(session)
            if retry and attempt == 1:
                if on_line:
                    on_line("[ccw-remote] colab exec hung; kernel restarted, retrying once")
                continue
            return Result(1, lines, "colab exec hung; the kernel was restarted. The command may or may not "
                                    "have run: check `status` before resubmitting.")
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:  # the command finished; only the client is slow to exit
            p.kill()
        if rc is None and p.returncode is not None and p.returncode < 0:
            return Result(1, lines, "cancelled")
        if rc is None:
            err = [ln for ln in (p.stderr.read() or "").splitlines() if ln.strip()]
            return Result(1, lines, "colab: " + clean(err[-1] if err else "colab exec failed"))
        return Result(rc, lines)
    return Result(1, [], "unreachable")


def ccw(session: str, *args: str, retry: bool | None = None, deadline_s: float | None = None,
        on_line: Callable[[str], None] | None = None) -> Result:
    """`python -m ccw <args>` on the runtime."""
    retry = args[0] in READ_ONLY if retry is None else retry
    return run_ccw(session, ["python", "-m", "ccw", *args], retry=retry, deadline_s=deadline_s, on_line=on_line)


def bootstrap(session: str, branch: str | None = None,
              on_line: Callable[[str], None] | None = None,
              on_proc: Callable[[subprocess.Popen], None] | None = None) -> Result:
    return run_ccw(session, bootstrap_argv(branch), retry=True, on_line=on_line, on_proc=on_proc)
