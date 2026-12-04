"""Start googlecolab/colab-mcp with two changes for agents:

1. Open a chosen notebook instead of the blank scratch notebook (colab-mcp hard-codes
   `/notebooks/empty.ipynb`). A notebook whose metadata requests a runtime type
   (notebooks/runtime_l4.ipynb) makes Colab attach that GPU when the first cell runs.

2. Let the agent decide who opens the Colab tab. colab-mcp accepts exactly ONE browser connection,
   so an agent that drives its own browser (Claude in Chrome, a browser pane) must stop colab-mcp from
   popping a tab in the user's normal browser first. Every time `open_colab_browser_connection` runs:
     - the bridge URL is written to the URL file (0600; it carries the local bridge token), and
     - the tab is opened only if the browser mode is "system".
   Browser mode: contents of the mode file if present, else env COLAB_MCP_BROWSER, else "system".
     system  open the URL in the user's default browser (colab-mcp's normal behaviour)
     none    don't open anything; the agent opens the URL from the URL file in its own browser tab,
             or gives it to the human to open
   The mode file is re-read on every call, so an agent can switch modes without restarting colab-mcp:
     python tools/colab_mcp_launcher.py --set-browser none     (or: system)
     python tools/colab_mcp_launcher.py --print-url

Files (override the directory with COLAB_MCP_STATE_DIR): ~/.cache/colab-comfyui/{bridge_url,browser_mode}

Notebook path, relative to https://colab.research.google.com, from COLAB_MCP_NOTEBOOK:
  /github/<owner>/<repo>/blob/<branch>/<path>.ipynb   (default: this repo's notebooks/runtime_l4.ipynb)
  /drive/<file-id>                                     (a copy in your own Drive: no "Run anyway" warning)
  /notebooks/empty.ipynb                               (colab-mcp's default)

Run through uvx so colab-mcp is installed on the fly (see .mcp.json):
  uvx --from git+https://github.com/googlecolab/colab-mcp@<sha> python tools/colab_mcp_launcher.py
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import sys
import types
import webbrowser
from pathlib import Path

DEFAULT_NOTEBOOK = "/github/xinranhe/colab-comfyui/blob/main/notebooks/runtime_l4.ipynb"
MODES = ("system", "none")


def state_dir() -> Path:
    return Path(os.environ.get("COLAB_MCP_STATE_DIR") or Path.home() / ".cache" / "colab-comfyui")


def url_file() -> Path:
    return state_dir() / "bridge_url"


def mode_file() -> Path:
    return state_dir() / "browser_mode"


def browser_mode() -> str:
    try:
        mode = mode_file().read_text().strip()
    except OSError:
        mode = ""
    mode = mode or os.environ.get("COLAB_MCP_BROWSER", "") or "system"
    return mode if mode in MODES else "system"


def notebook_path() -> str:
    path = os.environ.get("COLAB_MCP_NOTEBOOK") or DEFAULT_NOTEBOOK
    return path if path.startswith("/") else "/" + path


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(path, 0o600)


def open_bridge(url: str, *_args, **_kwargs) -> bool:
    """Replacement for webbrowser.open_new inside colab_mcp.session."""
    _write_private(url_file(), url + "\n")
    if browser_mode() == "none":
        return True
    return webbrowser.open_new(url)


def _patch_wait(session_module) -> None:
    """Keep the bridge usable after `open_colab_browser_connection` times out.

    Upstream waits with `wait_for(gather(connection_live.wait(), _start_task), 60)`. On timeout,
    wait_for cancels the gather, and gather cancels `_start_task`: the one task that opens the MCP
    session over the websocket. From then on every tab that connects is dropped at once ("Disconnected
    from the local Colab MCP server") and later calls never succeed, until colab-mcp restarts. Shielding
    the task keeps it alive, so a tab may connect after a timed-out call and the next call returns true.
    """
    cls = session_module.ColabProxyClient

    async def await_proxy_connection(self):
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(
                asyncio.gather(self.wss.connection_live.wait(), asyncio.shield(self._start_task)),
                timeout=session_module.UI_CONNECTION_TIMEOUT,
            )

    cls.await_proxy_connection = await_proxy_connection


def patch(session_module) -> None:
    needed = ("SCRATCH_PATH", "webbrowser", "ColabProxyClient", "UI_CONNECTION_TIMEOUT")
    if not all(hasattr(session_module, n) for n in needed):
        sys.exit(f"colab_mcp.session changed (need {', '.join(needed)}); update tools/colab_mcp_launcher.py")
    session_module.SCRATCH_PATH = notebook_path()
    session_module.webbrowser = types.SimpleNamespace(open_new=open_bridge, open=open_bridge)
    _patch_wait(session_module)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set-browser", choices=MODES, help="who opens the Colab tab on the next connect")
    ap.add_argument("--print-url", action="store_true", help="print the last bridge URL")
    a = ap.parse_args(argv)
    if a.set_browser:
        _write_private(mode_file(), a.set_browser + "\n")
        print(f"browser mode: {a.set_browser}")
        return
    if a.print_url:
        try:
            print(url_file().read_text().strip())
        except OSError:
            sys.exit("no bridge URL yet: call open_colab_browser_connection first")
        return
    import colab_mcp
    import colab_mcp.session as session

    patch(session)
    colab_mcp.main()


if __name__ == "__main__":
    main()
