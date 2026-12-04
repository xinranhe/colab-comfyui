"""`ccw-web` / `python -m ccw_web`: start the local web UI (binds to 127.0.0.1 only)."""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    from ccw.paths import repo_root

    ap = argparse.ArgumentParser(description="Local web UI for ccw on a Colab runtime (Colab CLI).")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--session", default=os.environ.get("CCW_SESSION", "ccw"),
                    help="colab session name to use / create (default ccw)")
    ap.add_argument("--gpu", default="L4", help="GPU for new runtimes (default L4)")
    ap.add_argument("--outputs", type=Path, default=repo_root() / "outputs",
                    help="where results are downloaded (default <repo>/outputs, git-ignored)")
    ap.add_argument("--open", action="store_true", help="open the browser")
    ap.add_argument("--no-notify", action="store_true",
                    help="no macOS notification when a runtime start gets its GPU")
    a = ap.parse_args(argv)

    import uvicorn

    from .app import create_app
    from .manager import Manager

    app = create_app(Manager(a.outputs, session=a.session, gpu=a.gpu,
                             notify=sys.platform == "darwin" and not a.no_notify))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"ccw web UI on {url}  (session '{a.session}', outputs in {a.outputs})", flush=True)
    if a.open:
        webbrowser.open(url)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
