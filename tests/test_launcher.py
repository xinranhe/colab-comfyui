"""tools/colab_mcp_launcher.py against a stand-in colab_mcp.session module (no colab-mcp install)."""

import asyncio
import importlib.util
import stat
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_MCP_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("COLAB_MCP_BROWSER", raising=False)
    monkeypatch.delenv("COLAB_MCP_NOTEBOOK", raising=False)
    spec = importlib.util.spec_from_file_location("colab_mcp_launcher", REPO / "tools" / "colab_mcp_launcher.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    opened = []
    monkeypatch.setattr(mod.webbrowser, "open_new", lambda url: opened.append(url) or True)
    class ColabProxyClient:  # the attributes the patched wait uses
        def __init__(self, start_task):
            self.wss = types.SimpleNamespace(connection_live=asyncio.Event())
            self._start_task = start_task

    session = types.SimpleNamespace(
        SCRATCH_PATH="/notebooks/empty.ipynb",
        webbrowser=mod.webbrowser,
        ColabProxyClient=ColabProxyClient,
        UI_CONNECTION_TIMEOUT=0.05,
    )
    mod.patch(session)
    return mod, session, opened


URL = "https://colab.research.google.com/x#mcpProxyToken=t&mcpProxyPort=1"


def test_patch_sets_notebook(launcher):
    mod, session, _ = launcher
    assert session.SCRATCH_PATH == mod.DEFAULT_NOTEBOOK


def test_system_mode_opens_and_records(launcher):
    mod, session, opened = launcher
    session.webbrowser.open_new(URL)
    assert opened == [URL]
    assert mod.url_file().read_text().strip() == URL
    assert stat.S_IMODE(mod.url_file().stat().st_mode) == 0o600


def test_none_mode_only_records(launcher, capsys):
    mod, session, opened = launcher
    mod.main(["--set-browser", "none"])
    session.webbrowser.open_new(URL)  # mode file is re-read per call
    assert opened == [] and mod.url_file().exists()
    mod.main(["--print-url"])
    assert capsys.readouterr().out.strip().endswith(URL)
    mod.main(["--set-browser", "system"])
    session.webbrowser.open_new(URL)
    assert opened == [URL]


def test_env_mode_and_bad_values(launcher, monkeypatch):
    mod, _, _ = launcher
    monkeypatch.setenv("COLAB_MCP_BROWSER", "none")
    assert mod.browser_mode() == "none"
    monkeypatch.setenv("COLAB_MCP_BROWSER", "firefox")
    assert mod.browser_mode() == "system"


def test_notebook_override(launcher, monkeypatch):
    mod, _, _ = launcher
    monkeypatch.setenv("COLAB_MCP_NOTEBOOK", "drive/abc")
    assert mod.notebook_path() == "/drive/abc"


def test_timed_out_wait_keeps_bridge_alive(launcher):
    """A tab that attaches after a timed-out open_colab_browser_connection must still connect."""
    _, session, _ = launcher

    async def scenario():
        tab_attached = asyncio.Event()

        async def start_proxy_client():  # stands in for the MCP handshake over the websocket
            await tab_attached.wait()

        client = session.ColabProxyClient(asyncio.create_task(start_proxy_client()))
        await client.await_proxy_connection()  # first call: no tab yet, times out
        assert not client._start_task.cancelled()  # upstream cancels it here

        tab_attached.set()
        client.wss.connection_live.set()
        await client.await_proxy_connection()  # second call: tab attached meanwhile
        assert client._start_task.done() and not client._start_task.cancelled()

    asyncio.run(scenario())
