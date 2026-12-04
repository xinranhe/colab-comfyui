#!/usr/bin/env python3
"""Download finished ccw outputs from a Colab runtime to this machine, through Google's Colab CLI.

    python3 tools/ccw_pull.py                       # every output not yet here, from the only session
    python3 tools/ccw_pull.py -s ccw r-1204-0609…   # one session, only these jobs
    python3 tools/ccw_pull.py --dest ~/Videos/h3    # somewhere else (default: ./outputs)

Files land in <dest>/<job>/<file name>. A file already there with the same size is skipped, so re-running
fetches only what is new. Stdlib only (the logic is in src/ccw/colab_cli.py); needs `colab`
(google-colab-cli) signed in. The last line printed is a JSON summary, like every ccw command.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ccw import colab_cli  # noqa: E402

LIST_DEADLINE_S = 90


def pull(session: str, jobs: list[str], dest: Path, on_line=print) -> dict:
    r = colab_cli.ccw(session, "outputs", "--last", "100000", deadline_s=LIST_DEADLINE_S)
    data = r.json
    if r.error or not data or not data.get("ok"):
        return {"ok": False, "error": r.error or (data or {}).get("error") or "no JSON from ccw outputs"}
    got, skipped, failed = [], [], []
    for o in data["outputs"]:
        if jobs and o["job"] not in jobs:
            continue
        local = dest / o["job"] / Path(o["path"]).name
        if local.exists() and o.get("bytes") is not None and local.stat().st_size == o["bytes"]:
            skipped.append(str(local))
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            colab_cli.download(session, o["path"], str(local))
            ok = local.exists()
        except (colab_cli.ColabError, OSError):
            ok = False
        except Exception:  # noqa: BLE001  (subprocess timeout and the like)
            ok = False
        (got if ok else failed).append(str(local) if ok else o["path"])
        on_line(f"[ccw-pull] {'ok  ' if ok else 'FAIL'} {o['job']} {local.name}")
    return {"ok": not failed, "session": session, "downloaded": got, "skipped": len(skipped),
            "failed": failed, "dest": str(dest)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("jobs", nargs="*", help="only these job ids (default: all)")
    ap.add_argument("-s", "--session", help="colab session name (default: the only active one)")
    ap.add_argument("--dest", type=Path, default=Path("outputs"), help="local folder (default ./outputs)")
    a = ap.parse_args(argv)
    try:
        session = colab_cli.pick_session(a.session)
    except colab_cli.ColabError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    out = pull(session, a.jobs, a.dest, on_line=lambda s: print(s, flush=True))
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
