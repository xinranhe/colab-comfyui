"""The background setup worker, with install/download/start stubbed (no git, pip or network)."""

import threading
import time

import pytest

from ccw import jobs, models, runtime


@pytest.fixture
def stubbed(env, fake_comfy, monkeypatch):
    calls = {"install": 0, "downloads": []}
    lock = threading.Lock()

    def install_comfy(repo, ref, log=print):
        calls["install"] += 1
        calls["ref"] = ref
        time.sleep(0.05)
        return ref

    def download(spec, log=print):
        time.sleep(0.02)  # overlap the threads so step() writes race
        with lock:
            calls["downloads"].append(spec["name"])
        return {"id": spec["id"], "name": spec["name"], "ok": True, "cached": False}

    monkeypatch.setattr(runtime, "install_comfy", install_comfy)
    monkeypatch.setattr(models, "download", download)
    monkeypatch.setattr(runtime, "start_comfy", lambda log=print, **kw: {"url": fake_comfy.url})
    return calls


def _make_job():
    rec = jobs.save({"job": "setup-test", "kind": "setup", "workflows": ["minimax-h3/t2v"], "comfy_ref": None,
                     "start_server": True, "created": time.time(), "status": "running", "steps": {},
                     "log": "/dev/null"})
    return rec["job"]


def test_worker_records_every_step(stubbed):
    job = _make_job()
    jobs.run_setup_worker(job)
    rec = jobs.load(job)
    assert rec["status"] == "done", rec.get("error")
    assert stubbed["install"] == 1 and len(stubbed["downloads"]) == 5
    assert stubbed["ref"] == models.load_registry()["comfyui"]["ref"]
    model_steps = {k: v for k, v in rec["steps"].items() if k.startswith("model:")}
    assert len(model_steps) == 5 and all(v["state"] == "done" for v in model_steps.values())
    assert rec["steps"]["comfyui"]["state"] == "done" and rec["steps"]["server"]["state"] == "done"


def test_worker_reports_missing_nodes(stubbed, fake_comfy):
    del fake_comfy.object_info["MiniMaxH3ImageToVideo"]
    job = _make_job()
    with pytest.raises(RuntimeError):
        jobs.run_setup_worker(job)
    rec = jobs.load(job)
    assert rec["status"] == "failed" and "MiniMaxH3ImageToVideo" in rec["error"]
