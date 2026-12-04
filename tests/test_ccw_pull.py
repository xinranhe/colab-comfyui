"""tools/ccw_pull.py against a fake `colab` executable (no network, no Colab account)."""

import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

FAKE = r'''#!{py}
import json, os, shutil, sys
from pathlib import Path
state = Path(os.environ["FAKE_COLAB_STATE"])
log = state / "calls.log"
with log.open("a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
cmd = sys.argv[1]
if cmd == "sessions":
    print("[ccw-l4] gpu-l4-x | Hardware: L4 | Shape: Standard | Variant: GPU")
elif cmd == "exec":
    sys.stdin.read()
    hang = state / "hang_once"
    if hang.exists():
        hang.unlink()
        import time; time.sleep(30)
    print("pip noise")
    print(json.dumps({{"ok": True, "outputs": json.loads((state / "outputs.json").read_text())}}))
elif cmd == "restart-kernel":
    pass
elif cmd == "download":
    remote, local = sys.argv[-2], sys.argv[-1]
    shutil.copy(state / "remote" / Path(remote).name, local)
    print(f"[colab] Downloaded '{{remote}}' to '{{local}}'")
'''


@pytest.fixture
def pull(tmp_path, monkeypatch):
    bindir, state = tmp_path / "bin", tmp_path / "state"
    bindir.mkdir(); (state / "remote").mkdir(parents=True)
    exe = bindir / "colab"
    exe.write_text(FAKE.format(py=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_COLAB_STATE", str(state))
    (state / "remote" / "video_00001_.mp4").write_bytes(b"v" * 10)
    (state / "remote" / "image_00001_.png").write_bytes(b"i" * 20)
    (state / "outputs.json").write_text(json.dumps([
        {"job": "r-1", "path": "/content/ComfyUI/output/ccw/r-1/video_00001_.mp4", "bytes": 10},
        {"job": "r-2", "path": "/content/ComfyUI/output/ccw/r-2/image_00001_.png", "bytes": 20}]))
    spec = importlib.util.spec_from_file_location("ccw_pull", REPO / "tools" / "ccw_pull.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, state, tmp_path / "out"


def last_json(capsys):
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_pulls_new_then_skips(pull, capsys):
    mod, state, dest = pull
    assert mod.main(["--dest", str(dest)]) == 0
    r = last_json(capsys)
    assert r["session"] == "ccw-l4" and len(r["downloaded"]) == 2 and r["skipped"] == 0
    assert (dest / "r-1" / "video_00001_.mp4").read_bytes() == b"v" * 10
    assert mod.main(["--dest", str(dest)]) == 0
    r = last_json(capsys)
    assert r["downloaded"] == [] and r["skipped"] == 2


def test_job_filter(pull, capsys):
    mod, state, dest = pull
    mod.main(["--dest", str(dest), "-s", "ccw", "r-2"])
    r = last_json(capsys)
    assert [Path(p).parent.name for p in r["downloaded"]] == ["r-2"]
    assert "exec -s ccw" in (state / "calls.log").read_text()


def test_hung_exec_restarts_kernel_once(pull, capsys, monkeypatch):
    mod, state, dest = pull
    monkeypatch.setattr(mod, "LIST_TIMEOUT_S", 2)
    (state / "hang_once").write_text("")
    assert mod.main(["--dest", str(dest)]) == 0
    calls = (state / "calls.log").read_text()
    assert calls.count("restart-kernel") == 1 and len(last_json(capsys)["downloaded"]) == 2


def test_pick_session_ignores_cli_messages(pull, monkeypatch):
    import subprocess
    mod, _, _ = pull
    outs = {"none": "[colab] No active sessions found on server.\n",
            "one": "[colab] note\n[ccw-l4] gpu-l4-x | Hardware: L4 | Shape: Standard\n",
            "two": "[a] x | Hardware: L4\n[b] y | Hardware: CPU\n"}
    for key, text in outs.items():
        monkeypatch.setattr(mod, "colab", lambda *a, _t=text, **k: subprocess.CompletedProcess(a, 0, _t, ""))
        if key == "one":
            assert mod.pick_session(None) == "ccw-l4"
        else:
            with pytest.raises(SystemExit, match="no active" if key == "none" else "several"):
                mod.pick_session(None)
