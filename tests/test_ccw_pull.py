"""tools/ccw_pull.py: real ccw job records, served through the fake `colab`."""

import json

from conftest import colab_calls
from test_ccw_remote import load_tool

from ccw import colab_cli, jobs


def _job(env, jid, name, data):
    p = env["comfy_root"] / "output" / "ccw" / jid / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    jobs.save({"job": jid, "kind": "render", "workflow": "minimax-h3/t2v", "status": "success",
               "created": 1.0, "outputs": [{"path": str(p), "type": "output", "bytes": len(data)}]})


def last_json(capsys):
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_pulls_new_then_skips(env, fake_colab, capsys, tmp_path):
    _job(env, "r-1", "video_00001_.mp4", b"v" * 10)
    _job(env, "r-2", "image_00001_.png", b"i" * 20)
    mod, dest = load_tool("ccw_pull"), tmp_path / "out"
    assert mod.main(["--dest", str(dest)]) == 0
    r = last_json(capsys)
    assert r["session"] == "ccw" and len(r["downloaded"]) == 2 and r["skipped"] == 0
    assert (dest / "r-1" / "video_00001_.mp4").read_bytes() == b"v" * 10
    assert mod.main(["--dest", str(dest)]) == 0
    r = last_json(capsys)
    assert r["downloaded"] == [] and r["skipped"] == 2


def test_job_filter(env, fake_colab, capsys, tmp_path):
    _job(env, "r-1", "video_00001_.mp4", b"v")
    _job(env, "r-2", "image_00001_.png", b"i")
    load_tool("ccw_pull").main(["--dest", str(tmp_path / "o"), "-s", "ccw", "r-2"])
    assert [p.split("/")[-2] for p in last_json(capsys)["downloaded"]] == ["r-2"]


def test_hung_listing_restarts_kernel_once(env, fake_colab, capsys, tmp_path, monkeypatch):
    _job(env, "r-1", "video_00001_.mp4", b"v")
    mod = load_tool("ccw_pull")
    monkeypatch.setattr(mod, "LIST_DEADLINE_S", 2)
    (fake_colab / "hang").write_text("1")
    assert mod.main(["--dest", str(tmp_path / "o")]) == 0
    assert sum(c.startswith("restart-kernel") for c in colab_calls(fake_colab)) == 1


def test_no_session(env, fake_colab, capsys):
    colab_cli.stop("ccw")
    assert load_tool("ccw_pull").main([]) == 1
    assert "colab new" in last_json(capsys)["error"]
