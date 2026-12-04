#!/usr/bin/env python3
"""Run a `ccw` command on the Colab runtime from this machine, through Google's Colab CLI.

    python3 tools/ccw_remote.py bootstrap [--branch B]    # clone/pull the repo, pip install, ccw doctor
    python3 tools/ccw_remote.py doctor
    python3 tools/ccw_remote.py setup minimax-h3/t2v --wait 270
    python3 tools/ccw_remote.py run minimax-h3/t2v --set prompt="Any 'text', {braces} or $signs" --wait 270
    python3 tools/ccw_remote.py wait --timeout 270

Arguments go to the runtime as an argv list (no shell, no IPython `!` line), so prompts need no escaping.
Output streams back as it comes; the last line is ccw's JSON. Exit code = the remote command's.

Session: -s NAME, else $CCW_SESSION, else the only active `colab` session.

`colab exec` can hang (after a long silence or idle time). Each call has a hard deadline; on a hang the
kernel is restarted (the VM, files, jobs and ComfyUI stay). Read-only commands are then retried once;
others are not (a `run` may already have been submitted): check with `status`.
Stdlib only; needs `colab` (google-colab-cli) signed in.
"""

from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ccw_pull import pick_session  # noqa: E402

REPO_URL = "https://github.com/xinranhe/colab-comfyui"
REPO_DIR = "/content/colab-comfyui"
DEADLINE_S = 360      # every ccw command is bounded (waits <= 270 s), plus slack for startup
IDLE_TIMEOUT_S = 120  # colab exec fails after this long without output; ccw prints every 20 s
READ_ONLY = {"doctor", "workflows", "status", "outputs", "wait", "thumb", "bootstrap"}
SENTINEL = "__ccw_remote_rc="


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


def bootstrap_argv(branch: str | None) -> list[str]:
    get = (f"git clone -q {REPO_URL} {REPO_DIR} 2>/dev/null; cd {REPO_DIR} && "
           + (f"git fetch -q origin {branch} && git checkout -q -B {branch} FETCH_HEAD"
              if branch else "git checkout -q main && git pull -q --ff-only"))
    return ["bash", "-c", f"{get} && pip install -q -e {REPO_DIR} && python -m ccw doctor"]


def _stream(p: subprocess.Popen, deadline_s: float) -> int | None:
    """Print the remote output as it arrives. Returns the remote exit code, or None if the sentinel never
    came (colab failed). Raises TimeoutExpired if nothing finishes before the deadline."""
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    end = time.time() + deadline_s
    while True:
        left = end - time.time()
        if left <= 0 or not sel.select(timeout=left):
            raise subprocess.TimeoutExpired(p.args, deadline_s)
        line = p.stdout.readline()
        if not line:  # colab exec exited
            return None
        if line.startswith(SENTINEL):
            return int(line[len(SENTINEL):].strip() or 1)
        print(line, end="", flush=True)


def run_remote(session: str, argv: list[str], retry: bool) -> int:
    code = kernel_code(argv)
    for attempt in (1, 2):
        p = subprocess.Popen(["colab", "exec", "-s", session, "--timeout", str(IDLE_TIMEOUT_S)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        p.stdin.write(code)
        p.stdin.close()
        try:
            rc = _stream(p, DEADLINE_S)
        except subprocess.TimeoutExpired:
            p.kill()
            subprocess.run(["colab", "restart-kernel", "-s", session], capture_output=True, timeout=120)
            if retry and attempt == 1:
                print("[ccw-remote] colab exec hung; kernel restarted, retrying once", flush=True)
                continue
            print(json.dumps({"ok": False, "error": "colab exec hung; the kernel was restarted. The command may "
                              "or may not have run: check `status` before resubmitting."}))
            return 1
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:  # the command finished; only the client is slow to exit
            p.kill()
        if rc is None:  # colab itself failed (auth, session gone, idle timeout): show its error, not tokens
            err = [ln for ln in (p.stderr.read() or "").splitlines() if ln.strip()]
            msg = err[-1].strip() if err else "colab exec failed"
            if "token=" in msg:
                msg = msg.split("http")[0].strip() or "colab exec failed (details hidden: they contain a token)"
            print(json.dumps({"ok": False, "error": f"colab: {msg[:300]}"}))
            return 1
        return rc
    return 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    session = os.environ.get("CCW_SESSION")
    if args[:1] in (["-s"], ["--session"]):
        session, args = args[1], args[2:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    session = pick_session(session)
    if args[0] == "bootstrap":
        branch = args[args.index("--branch") + 1] if "--branch" in args else None
        remote = bootstrap_argv(branch)
    else:
        remote = ["python", "-m", "ccw", *args]
    return run_remote(session, remote, retry=args[0] in READ_ONLY)


if __name__ == "__main__":
    sys.exit(main())
