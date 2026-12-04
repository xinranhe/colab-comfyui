"""Every ported workflow: examples render, file inputs upload, optional inputs prune, chaining, concat."""

import json
import shutil
from pathlib import Path

import pytest

from ccw import jobs, models
from ccw.cli import main
from ccw.workflow import FILE_TYPES, list_ids, load, prune, validate

from conftest import REPO, object_info_for

L4_CU13 = {"gpu": "NVIDIA L4", "gpu_cc": 8.9, "vram_gb": 22.5, "cuda": "13.0"}
L4_CU12 = {**L4_CU13, "cuda": "12.4"}
ALL = ["minimax-h3/t2v", "minimax-h3/i2v", "minimax-h3/flf2v", "minimax-h3/ref2va",
       "minimax-h3-image/t2i", "minimax-h3-image/edit"]


def run_cli(capsys, *argv):
    main(list(argv))
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _examples(wid):
    """Example param sets without their "name" (the CLI uses it as the job note)."""
    ex = json.loads((REPO / "workflows" / wid / "examples.json").read_text())
    return [{k: v for k, v in e.items() if k != "name"} for e in ex]


def test_all_workflows_present(env):
    assert set(ALL) <= set(list_ids())


@pytest.mark.parametrize("wid", ALL)
@pytest.mark.parametrize("facts", [L4_CU13, L4_CU12], ids=["cu13", "cu12"])
def test_examples_render_and_validate(env, wid, facts):
    wf = load(wid)
    reg = models.load_registry()
    for ex in _examples(wid):
        for name, spec in wf.params.items():  # sample inputs exist and are the right kind
            if spec.get("type") in FILE_TYPES and name in ex:
                p = jobs.resolve_input(ex[name], spec["type"])
                assert p.is_relative_to(REPO / "assets" / "inputs"), p
        uploaded = []
        g = wf.render(wf.coerce_params(ex), facts, "ccw/r-x",
                      upload=lambda v, kind: uploaded.append(v) or f"up_{Path(v).name}", registry=reg)
        info = object_info_for(g)  # self-consistent: every remaining link points at a node that exists
        for nid, node in g.items():
            for k, v in node["inputs"].items():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                    assert v[0] in g, (wid, nid, k, v)
        validate(g, info)
        files = [n for n, s in wf.params.items() if s.get("type") in FILE_TYPES and n in ex]
        assert sorted(uploaded) == sorted(ex[n] for n in files)
        for n in files:
            spec = wf.params[n]
            assert g[str(spec["node"])]["inputs"][spec["input"]] == f"up_{Path(ex[n]).name}"
        out_node = next(iter(wf.manifest["outputs"].values()))["node"]
        assert g[str(out_node)]["inputs"]["filename_prefix"].startswith("ccw/r-x/")
        for m in wf.manifest["models"].values():
            assert g[str(m["bind"]["node"])]["inputs"][m["bind"]["input"]] == \
                models.resolve(m["id"], facts, reg)["name"]


def test_ref2va_optional_refs_are_pruned(env):
    wf = load("minimax-h3/ref2va")
    up = lambda v, kind: Path(v).name  # noqa: E731
    full = wf.render(wf.coerce_params(_examples("minimax-h3/ref2va")[0]), L4_CU13, "p", upload=up)
    assert {"20", "21", "22", "23"} <= set(full)
    assert {k for k in full["6"]["inputs"] if "." in k} == {
        "ref_images.ref_image_0", "ref_videos.ref_video_0", "ref_video_audios.ref_video_audio_0",
        "ref_audios.ref_audio_0"}
    only = wf.render(wf.coerce_params({"prompt": "x", "ref_image": "assets/inputs/subject.png"}),
                     L4_CU13, "p", upload=up)
    assert "20" in only and not {"21", "22", "23"} & set(only)
    assert {k for k in only["6"]["inputs"] if "." in k} == {"ref_images.ref_image_0"}
    assert "6" in only and "9" in only  # the sampler chain survives


def test_edit_second_image_optional(env):
    wf = load("minimax-h3-image/edit")
    g = wf.render(wf.coerce_params(_examples("minimax-h3-image/edit")[0]), L4_CU13, "p",
                  upload=lambda v, k: Path(v).name)
    assert "11" not in g and "images.image_2" not in g["4"]["inputs"]
    assert g["4"]["inputs"]["images.image_1"] == ["10", 0] and g["10"]["inputs"]["image"] == "pavilion.png"


def test_prune_cascades_through_plain_inputs():
    g = {"a": {"class_type": "L", "inputs": {}},
         "b": {"class_type": "M", "inputs": {"x": ["a", 0]}},
         "c": {"class_type": "N", "inputs": {"opt.item_0": ["b", 0], "keep": ["d", 0]}},
         "d": {"class_type": "L", "inputs": {}}}
    prune(g, ["a"])
    assert set(g) == {"c", "d"} and g["c"]["inputs"] == {"keep": ["d", 0]}


def test_validate_keeps_dynamic_inputs_and_accepts_uploads():
    g = {"1": {"class_type": "LoadImage", "inputs": {"image": "new_abc.png"}},
         "2": {"class_type": "Cond", "inputs": {"images.image_1": ["1", 0]}}}
    info = {"LoadImage": {"input": {"required": {"image": [["old.png"]]}}},
            "Cond": {"input": {"required": {}, "optional": {}}}}
    with pytest.raises(Exception, match="not available"):
        validate(g, info)
    out, warnings = validate(g, info, uploaded={"new_abc.png"})
    assert out["2"]["inputs"] == {"images.image_1": ["1", 0]} and not warnings


def test_resolve_input_errors(env):
    with pytest.raises(Exception, match="not found"):
        jobs.resolve_input("assets/inputs/nope.png", "image")
    with pytest.raises(Exception, match="not a image"):
        jobs.resolve_input("assets/inputs/pulse.flac", "image")
    assert jobs.resolve_input("assets/inputs/motion_24fps.mp4", "video").name == "motion_24fps.mp4"


@pytest.mark.parametrize("wid", ALL)
def test_cli_runs_every_example(fake_comfy, capsys, wid):
    r = run_cli(capsys, "run", wid, "--example", "all", "--wait", "20")
    assert r["ok"] and r["done"], r
    assert all(j["status"] == "success" and j["outputs"] for j in r["jobs_state"]), r
    files = {n for n, s in load(wid).params.items() if s.get("type") in FILE_TYPES}
    if files:
        # uploads are content-named, so a different file with the same name never collides
        assert fake_comfy.uploads and all("_" in u for u in fake_comfy.uploads)
        for graph in fake_comfy.prompts.values():
            loaders = [n["inputs"] for n in graph.values() if n["class_type"] in ("LoadImage", "LoadVideo", "LoadAudio")]
            assert loaders and all(next(iter(i.values())) in fake_comfy.uploads for i in loaders)


def _finished_video_job(env, video: Path) -> str:
    dest = env["comfy_root"] / "output" / "ccw" / "r-done" / "video_00001_.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(video, dest)
    jobs.save({"job": "r-done", "kind": "render", "workflow": "minimax-h3/t2v", "status": "success",
               "outputs": [{"path": str(dest), "type": "output"}]})
    return "r-done"


def test_job_chaining_extracts_frames(env):
    pytest.importorskip("av")
    jid = _finished_video_job(env, REPO / "assets" / "inputs" / "motion_24fps.mp4")
    from PIL import Image
    last = jobs.resolve_input(f"job:{jid}", "image")
    first = jobs.resolve_input(f"job:{jid}:first", "image")
    assert last.suffix == ".png" and last != first
    with Image.open(last) as a, Image.open(first) as b:
        assert a.size == (960, 544) and a.tobytes() != b.tobytes()
    assert jobs.resolve_input(f"job:{jid}", "video").suffix == ".mp4"  # video param: the file itself
    jobs.save({"job": "r-running", "kind": "render", "status": "running"})
    with pytest.raises(Exception, match="wait for it"):
        jobs.resolve_input("job:r-running", "image")


def test_chained_run_uploads_last_frame(fake_comfy, env, capsys):
    pytest.importorskip("av")
    jid = _finished_video_job(env, REPO / "assets" / "inputs" / "motion_24fps.mp4")
    r = run_cli(capsys, "run", "minimax-h3/i2v", "--set", "prompt=next shot", "--set", f"image=job:{jid}")
    assert r["ok"], r
    assert fake_comfy.uploads[-1].startswith(f"{jid}_last_") and fake_comfy.uploads[-1].endswith(".png")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_concat_two_clips(env, capsys):
    pytest.importorskip("av")
    jid = _finished_video_job(env, REPO / "assets" / "inputs" / "motion_24fps.mp4")
    out = env["tmp"] / "joined.mp4"
    r = run_cli(capsys, "concat", jid, str(REPO / "assets" / "inputs" / "motion_24fps.mp4"), "--out", str(out))
    assert r["ok"], r
    assert r["video"]["width"] == 960 and r["audio"]["sample_rate"] == 32000 and r["audio"]["channels"] == 2
    assert 10.0 < r["duration_s"] < 10.6, r
    r = run_cli(capsys, "concat", "r-missing")
    assert not r["ok"]
