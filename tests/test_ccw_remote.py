"""src/ccw/colab_cli.py and tools/ccw_remote.py against the fake `colab` (no Colab account)."""

import importlib.util
import json
import sys

from conftest import REPO, colab_calls

from ccw import colab_cli


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_argv_survives_quotes_braces_dollars(fake_colab):
    prompt = """A "red" kite's {tail} costs $5 and `ls`; echo pwned"""
    r = colab_cli.run_ccw("ccw", [sys.executable, "-c", "import sys, json; print(json.dumps(sys.argv[1:]))",
                                  "--set", f"prompt={prompt}"])
    assert r.rc == 0 and json.loads(r.lines[-1]) == ["--set", f"prompt={prompt}"]


def test_streams_lines_and_returns_remote_exit_code(fake_colab):
    seen = []
    r = colab_cli.run_ccw("ccw", [sys.executable, "-c",
                                  "print('[ccw] 20s beat', flush=True); print('{\"ok\": false}'); raise SystemExit(3)"],
                          on_line=seen.append)
    assert r.rc == 3 and seen == ["[ccw] 20s beat", '{"ok": false}'] and r.json == {"ok": False}


def test_real_ccw_runs_through_fake_runtime(env, fake_colab):
    r = colab_cli.ccw("ccw", "workflows")
    assert r.rc == 0 and "minimax-h3/t2v" in r.json["workflows"]


def test_tool_main_picks_only_session(env, fake_colab, capsys):
    assert load_tool("ccw_remote").main(["workflows"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"]
    assert any(c.startswith("exec -s ccw") for c in colab_calls(fake_colab))


def test_bootstrap_branch():
    argv = colab_cli.bootstrap_argv("test/x")
    assert argv[:2] == ["bash", "-c"] and "git fetch -q origin test/x" in argv[2] and "ccw doctor" in argv[2]
    assert "git pull -q --ff-only" in colab_cli.bootstrap_argv(None)[2]


def test_hang_read_only_retries_once(fake_colab, monkeypatch):
    monkeypatch.setattr(colab_cli, "DEADLINE_S", 2)
    (fake_colab / "hang").write_text("1")
    r = colab_cli.run_ccw("ccw", [sys.executable, "-c", "print('{\"ok\": true}')"], retry=True)
    assert r.rc == 0 and r.json == {"ok": True}
    assert sum(c.startswith("restart-kernel") for c in colab_calls(fake_colab)) == 1


def test_hang_on_run_does_not_resubmit(fake_colab, monkeypatch):
    monkeypatch.setattr(colab_cli, "DEADLINE_S", 2)
    (fake_colab / "hang").write_text("1")
    r = colab_cli.run_ccw("ccw", [sys.executable, "-c", "print('submitted')"], retry=False)
    assert r.rc == 1 and "check `status`" in r.error
    assert sum(c.startswith("exec") for c in colab_calls(fake_colab)) == 1


def test_colab_error_hides_token(fake_colab):
    (fake_colab / "auth_fail").write_text("")
    r = colab_cli.run_ccw("ccw", ["true"])
    assert r.rc == 1 and "401" in r.error and "SECRET" not in r.error


def test_sessions_usage_new_stop(fake_colab):
    assert [s["name"] for s in colab_cli.sessions()] == ["ccw"]
    assert colab_cli.sessions()[0]["hardware"] == "L4"
    colab_cli.new("other", gpu="T4")
    assert {s["name"] for s in colab_cli.sessions()} == {"ccw", "other"}
    u = colab_cli.usage()
    assert u["balance"] == 780.5 and u["rate_per_hour"] == 2.73 and u["assignments"] == 2
    colab_cli.stop("other"); colab_cli.stop("ccw")
    assert colab_cli.sessions() == []
    import pytest
    with pytest.raises(colab_cli.ColabError, match="no active Colab session"):
        colab_cli.pick_session(None)
    (fake_colab / "refuse_new").write_text("")
    with pytest.raises(colab_cli.ColabError, match="Allocation refused"):
        colab_cli.new("ccw", gpu="L4")


def test_upload_creates_folder(fake_colab, tmp_path):
    src = tmp_path / "in.png"
    src.write_bytes(b"x")
    colab_cli.upload("ccw", str(src), "/content/inputs/a/in.png")
    assert (fake_colab / "content" / "inputs" / "a" / "in.png").read_bytes() == b"x"


def test_exec_lock_serializes_processes(fake_colab, tmp_path):
    """A second process (e.g. an agent's tool while the web UI polls) waits for the first exec to end."""
    import subprocess
    import time
    slow = [sys.executable, "-c", "import time; time.sleep(2); print('{\"ok\": true}')"]
    t0 = time.time()
    other = subprocess.Popen([sys.executable, "-c",
                              "import sys; from ccw import colab_cli; "
                              f"r = colab_cli.run_ccw('ccw', {slow!r}); sys.exit(r.rc)"])
    time.sleep(0.5)
    r = colab_cli.run_ccw("ccw", [sys.executable, "-c", "print('{\"ok\": true}')"])
    assert other.wait() == 0 and r.rc == 0 and time.time() - t0 >= 2


def test_last_error_extracts_reason():
    import subprocess
    tb = ("╭─ Traceback ─╮\n│ 239 │ f\"Failed {x}\" │\n╰─────────────╯\n"
          "ColabRequestError: Failed to issue request POST \n"
          "https://colab.research.google.com/tun/m/assign?nbh=x&variant=GPU&accelerator=L4: Service Unavailable\n")
    msg = colab_cli._last_error(subprocess.CompletedProcess([], 1, "[colab] Creating session 'ccw'...\n", tb), "x")
    assert msg == "no L4 available right now (Colab answered Service Unavailable)"
    msg = colab_cli._last_error(subprocess.CompletedProcess(
        [], 1, "", "[colab] Unauthorized (HTTP 401): https://x/?colab-runtime-proxy-token=SECRET\n"), "x")
    assert "401" in msg and "SECRET" not in msg
