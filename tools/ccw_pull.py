#!/usr/bin/env python3
"""Download finished ccw outputs from a Colab runtime to this machine, through Google's Colab CLI.

    python3 tools/ccw_pull.py                       # every output not yet here, from the only session
    python3 tools/ccw_pull.py -s ccw r-1204-0609…   # one session, only these jobs
    python3 tools/ccw_pull.py --dest ~/Videos/h3    # somewhere else (default: ./outputs)

Files land in <dest>/<job>/<file name>. A file already there with the same size is skipped, so re-running
fetches only what is new. Stdlib only; needs `colab` (google-colab-cli) signed in. The last line printed is
a JSON summary, like every ccw command.

If `colab exec` hangs (seen after a long silence or idle time), the kernel is restarted once and the
listing retried; the VM, its files and the ComfyUI server are not touched.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

LIST_TIMEOUT_S = 90
DOWNLOAD_TIMEOUT_S = 600


def colab(*args: str, stdin: str | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["colab", *args], input=stdin, capture_output=True, text=True, timeout=timeout)


def pick_session(given: str | None) -> str:
    if given:
        return given
    out = colab("sessions").stdout
    # session rows look like "[name] id | Hardware: …"; "[colab] …" lines are the CLI's own messages
    names = [n for n in re.findall(r"^\[([^\]?]+)\] \S+ \|", out, flags=re.M) if n != "colab"]
    if len(names) == 1:
        return names[0]
    if not names:
        raise SystemExit(json.dumps({"ok": False, "error": "no active Colab session; create one with "
                                     "`colab new -s ccw --gpu L4`"}))
    raise SystemExit(json.dumps({"ok": False, "error": f"several sessions {names}: pass -s NAME"}))


def list_outputs(session: str) -> list[dict]:
    """`ccw outputs` on the runtime. One kernel restart + retry if the exec hangs."""
    for attempt in (1, 2):
        try:
            r = colab("exec", "-s", session, "--timeout", "60",
                      stdin="!python -m ccw outputs --last 100000\n", timeout=LIST_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            if attempt == 2:
                raise SystemExit(json.dumps({"ok": False, "error": "colab exec hung twice; check the session"}))
            colab("restart-kernel", "-s", session, timeout=120)
            continue
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        if not lines:
            raise SystemExit(json.dumps({"ok": False, "error": "no JSON from ccw outputs",
                                         "stderr": r.stderr[-500:]}))
        data = json.loads(lines[-1])
        if not data.get("ok"):
            raise SystemExit(json.dumps(data))
        return data["outputs"]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jobs", nargs="*", help="only these job ids (default: all)")
    ap.add_argument("-s", "--session", help="colab session name (default: the only active one)")
    ap.add_argument("--dest", type=Path, default=Path("outputs"), help="local folder (default ./outputs)")
    a = ap.parse_args(argv)

    session = pick_session(a.session)
    rows = [o for o in list_outputs(session) if not a.jobs or o["job"] in a.jobs]
    got, skipped, failed = [], [], []
    for o in rows:
        local = a.dest / o["job"] / Path(o["path"]).name
        if local.exists() and o.get("bytes") is not None and local.stat().st_size == o["bytes"]:
            skipped.append(str(local))
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            r = colab("download", "-s", session, o["path"], str(local), timeout=DOWNLOAD_TIMEOUT_S)
            ok = r.returncode == 0 and local.exists()
        except subprocess.TimeoutExpired:
            ok = False
        (got if ok else failed).append(str(local) if ok else o["path"])
        print(f"[ccw-pull] {'ok  ' if ok else 'FAIL'} {o['job']} {local.name}", flush=True)
    print(json.dumps({"ok": not failed, "session": session, "downloaded": got, "skipped": len(skipped),
                      "failed": failed, "dest": str(a.dest)}))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
