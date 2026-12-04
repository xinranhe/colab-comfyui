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
Stdlib only (the logic is in src/ccw/colab_cli.py); needs `colab` (google-colab-cli) signed in.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ccw import colab_cli  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    session = os.environ.get("CCW_SESSION")
    if args[:1] in (["-s"], ["--session"]):
        session, args = args[1], args[2:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    try:
        session = colab_cli.pick_session(session)
    except colab_cli.ColabError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    show = lambda line: print(line, flush=True)  # noqa: E731
    if args[0] == "bootstrap":
        branch = args[args.index("--branch") + 1] if "--branch" in args else None
        r = colab_cli.bootstrap(session, branch, on_line=show)
    else:
        r = colab_cli.ccw(session, *args, on_line=show)
    if r.error:
        print(json.dumps({"ok": False, "error": r.error}))
    return r.rc


if __name__ == "__main__":
    sys.exit(main())
