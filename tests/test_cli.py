"""CLI end-to-end against a fake ComfyUI server (no GPU, no network)."""

import json

from ccw.cli import main


def run_cli(capsys, *argv):
    code = main(list(argv))
    lines = capsys.readouterr().out.strip().splitlines()
    return code, json.loads(lines[-1])


def test_run_wait_outputs(fake_comfy, capsys):
    code, r = run_cli(capsys, "run", "minimax-h3/t2v", "--set", "prompt=a cat purring", "--set", "seed=5")
    assert code == 0 and r["ok"], r
    job = r["jobs"][0]
    graph = next(iter(fake_comfy.prompts.values()))
    assert graph["6"]["inputs"]["prompt"] == "a cat purring"
    assert graph["1"]["inputs"]["unet_name"].endswith("int8_convrot.safetensors")  # CUDA 13 facts

    code, r = run_cli(capsys, "wait", job, "--timeout", "10")
    assert r["done"] and r["jobs"][0]["status"] == "success", r
    out = r["jobs"][0]["outputs"][0]
    assert out["path"].endswith(f"ccw/{job}/video_00001_.mp4") and out["bytes"] == 1234
    assert r["jobs"][0]["render_s"] == 234.5

    code, r = run_cli(capsys, "outputs")
    assert r["outputs"][0]["job"] == job

    # state is on disk: a fresh process / reconnect sees the same finished job
    code, r = run_cli(capsys, "status", job)
    assert r["status"] == "success"


def test_examples_batch(fake_comfy, capsys):
    code, r = run_cli(capsys, "run", "minimax-h3/t2v", "--example", "all", "--set", "steps=4", "--wait", "20")
    assert r["ok"] and len(r["jobs"]) == 3 and r["done"], r
    assert all(g["16"]["inputs"]["steps"] == 4 for g in fake_comfy.prompts.values())


def test_bad_param_is_json_error(fake_comfy, capsys):
    code, r = run_cli(capsys, "run", "minimax-h3/t2v", "--set", "prompt=x", "--set", "cfg=3")
    assert code == 1 and not r["ok"] and "unknown param" in r["error"]


def test_comfy_down(env, monkeypatch, capsys):
    monkeypatch.setenv("CCW_COMFY_URL", "http://127.0.0.1:9")
    code, r = run_cli(capsys, "run", "minimax-h3/t2v", "--set", "prompt=x")
    assert not r["ok"] and "setup" in r["error"]


def test_setup_refuses_without_gpu(env, capsys):
    (env["home"] / "facts.json").write_text(json.dumps({"gpu": None, "cuda": None}))
    code, r = run_cli(capsys, "setup", "minimax-h3/t2v")
    assert not r["ok"] and "L4" in r["problems"][0]


def test_setup_refuses_t4(env, capsys):
    (env["home"] / "facts.json").write_text(json.dumps(
        {"gpu": "Tesla T4", "gpu_cc": 7.5, "vram_gb": 15.0, "cuda": "12.4"}))
    code, r = run_cli(capsys, "setup", "minimax-h3/t2v")
    assert not r["ok"] and any("compute capability" in p for p in r["problems"])


def test_workflows_describe(env, capsys):
    code, r = run_cli(capsys, "workflows", "minimax-h3/t2v")
    assert r["params"]["prompt"]["required"] is True and "h3.dit" in r["models"]


def test_wait_prints_heartbeat_then_json(fake_comfy, capsys, monkeypatch):
    """Long waits print `[ccw] …` lines (remote runners drop silent connections); last line is JSON."""
    monkeypatch.setenv("CCW_HEARTBEAT_S", "0.01")
    fake_comfy.polls_until_done = 8
    main(["run", "minimax-h3/t2v", "--set", "prompt=x", "--wait", "10"])
    lines = capsys.readouterr().out.strip().splitlines()
    beats = [ln for ln in lines if ln.startswith("[ccw] ")]
    assert beats and "running" in beats[-1] + beats[0] or "queued" in beats[0], lines
    r = json.loads(lines[-1])
    assert r["ok"] and r["done"]
