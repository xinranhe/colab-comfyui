"""tools/ccw_remote.py against a fake `colab` that runs the kernel code locally (no Colab account)."""

import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

FAKE = r'''#!{py}
import os, subprocess, sys, time
from pathlib import Path
state = Path(os.environ["FAKE_COLAB_STATE"])
with (state / "calls.log").open("a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
cmd = sys.argv[1]
if cmd == "sessions":
    print("[ccw] gpu-l4-x | Hardware: L4 | Shape: Standard | Variant: GPU")
elif cmd == "exec":
    code = sys.stdin.read()
    (state / "last_code.py").write_text(code)
    hang = state / "hang"
    if hang.exists() and int(hang.read_text()) > 0:
        hang.write_text(str(int(hang.read_text()) - 1))
        time.sleep(30)
    if (state / "auth_fail").exists():
        print("[colab] Unauthorized (HTTP 401): https://x.dev/?colab-runtime-proxy-token=SECRET", file=sys.stderr)
        sys.exit(1)
    sys.exit(subprocess.run([sys.executable, "-c", code]).returncode)
elif cmd == "restart-kernel":
    pass
'''


@pytest.fixture
def remote(tmp_path, monkeypatch):
    bindir, state = tmp_path / "bin", tmp_path / "state"
    bindir.mkdir(); state.mkdir()
    exe = bindir / "colab"
    exe.write_text(FAKE.format(py=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_COLAB_STATE", str(state))
    monkeypatch.delenv("CCW_SESSION", raising=False)
    spec = importlib.util.spec_from_file_location("ccw_remote", REPO / "tools" / "ccw_remote.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, state


def calls(state):
    return (state / "calls.log").read_text().splitlines()


def test_argv_survives_quotes_braces_dollars(remote, capsys):
    mod, state = remote
    prompt = """A "red" kite's {tail} costs $5 and `ls`; echo pwned"""
    rc = mod.run_remote("ccw", [sys.executable, "-c", "import sys, json; print(json.dumps(sys.argv[1:]))",
                                "--set", f"prompt={prompt}"], retry=False)
    assert rc == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == ["--set", f"prompt={prompt}"]


def test_streams_lines_and_returns_remote_exit_code(remote, capsys):
    mod, state = remote
    rc = mod.run_remote("ccw", [sys.executable, "-c",
                                "print('[ccw] 20s beat', flush=True); print('{\"ok\": false}'); raise SystemExit(3)"],
                        retry=False)
    out = capsys.readouterr().out.splitlines()
    assert rc == 3 and out == ["[ccw] 20s beat", '{"ok": false}']


def test_main_picks_only_session_and_prefixes_ccw(remote, capsys):
    mod, state = remote
    mod.main(["status"])  # runs `python -m ccw status` locally in the fake; we only check the plumbing
    code = (state / "last_code.py").read_text()
    assert '\\"-m\\", \\"ccw\\", \\"status\\"' in code
    assert any(c.startswith("exec -s ccw") for c in calls(state))


def test_bootstrap_branch(remote):
    mod, _ = remote
    argv = mod.bootstrap_argv("test/x")
    assert argv[:2] == ["bash", "-c"] and "git fetch -q origin test/x" in argv[2] and "ccw doctor" in argv[2]
    assert "git pull -q --ff-only" in mod.bootstrap_argv(None)[2]


def test_hang_read_only_retries_once(remote, capsys, monkeypatch):
    mod, state = remote
    monkeypatch.setattr(mod, "DEADLINE_S", 2)
    (state / "hang").write_text("1")
    rc = mod.run_remote("ccw", [sys.executable, "-c", "print('{\"ok\": true}')"], retry=True)
    assert rc == 0 and sum(c.startswith("restart-kernel") for c in calls(state)) == 1
    assert capsys.readouterr().out.strip().endswith('{"ok": true}')


def test_hang_on_run_does_not_resubmit(remote, capsys, monkeypatch):
    mod, state = remote
    monkeypatch.setattr(mod, "DEADLINE_S", 2)
    (state / "hang").write_text("1")
    rc = mod.run_remote("ccw", [sys.executable, "-c", "print('submitted')"], retry=False)
    r = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 1 and not r["ok"] and "check `status`" in r["error"]
    assert sum(c.startswith("exec") for c in calls(state)) == 1


def test_colab_error_hides_token(remote, capsys):
    mod, state = remote
    (state / "auth_fail").write_text("")
    rc = mod.run_remote("ccw", ["true"], retry=False)
    r = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 1 and "401" in r["error"] and "SECRET" not in r["error"]
