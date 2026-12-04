"""Every ported workflow: examples render, file inputs upload, optional inputs prune, chaining, concat."""

import json
import shutil
from pathlib import Path

import pytest

from ccw import jobs, models
from ccw.cli import main
from ccw.workflow import FILE_TYPES, WorkflowError, list_ids, load, prune, validate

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
        def as_list(v):
            return v if isinstance(v, list) else [v]
        for name, spec in wf.params.items():  # sample inputs exist and are the right kind
            if spec.get("type") in FILE_TYPES and name in ex:
                for item in as_list(ex[name]):
                    p = jobs.resolve_input(item, spec["type"])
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
        assert sorted(uploaded) == sorted(item for n in files for item in as_list(ex[n]))
        for n in files:
            spec = wf.params[n]
            if spec.get("list"):  # each item: its own loader holding that file, wired to the i-th slot
                for i, item in enumerate(ex[n]):
                    c = spec["connect"][0]
                    src = g[str(c["to"])]["inputs"][c["input"].format(i=spec["list"]["start"] + i)][0]
                    loader = src if "from" not in c else next(
                        k for k, v in g.items() if v["class_type"] == wf.graph[str(spec["node"])]["class_type"]
                        and v["inputs"].get(spec["input"]) == f"up_{Path(item).name}")
                    assert g[loader]["inputs"][spec["input"]] == f"up_{Path(item).name}"
            else:
                assert g[str(spec["node"])]["inputs"][spec["input"]] == f"up_{Path(ex[n]).name}"
        out_node = next(iter(wf.manifest["outputs"].values()))["node"]
        assert g[str(out_node)]["inputs"]["filename_prefix"].startswith("ccw/r-x/")
        for m in wf.manifest["models"].values():
            assert g[str(m["bind"]["node"])]["inputs"][m["bind"]["input"]] == \
                models.resolve(m["id"], facts, reg)["name"]


def test_ref2va_lists(env):
    wf = load("minimax-h3/ref2va")
    up = lambda v, kind: Path(v).name  # noqa: E731
    dyn = lambda g: sorted(k for k in g["6"]["inputs"] if "." in k)  # noqa: E731
    g = wf.render(wf.coerce_params({
        "prompt": "x", "ref_images": ["assets/inputs/subject.png", "assets/inputs/watch.png", "assets/inputs/pavilion.png"],
        "ref_videos": ["assets/inputs/motion_24fps.mp4", "assets/inputs/motion_24fps.mp4"],
        "ref_audios": "assets/inputs/pulse.flac"}), L4_CU13, "p", upload=up)
    assert dyn(g) == ["ref_audios.ref_audio_0", "ref_images.ref_image_0", "ref_images.ref_image_1",
                      "ref_images.ref_image_2", "ref_video_audios.ref_video_audio_0",
                      "ref_video_audios.ref_video_audio_1", "ref_videos.ref_video_0", "ref_videos.ref_video_1"]
    assert not {"20", "21", "22", "23"} & set(g)  # templates replaced by per-item copies
    imgs = [g[g["6"]["inputs"][f"ref_images.ref_image_{i}"][0]]["inputs"]["image"] for i in range(3)]
    assert imgs == ["subject.png", "watch.png", "pavilion.png"]
    for i in range(2):  # each video: its own LoadVideo → GetVideoComponents pair, frames and sound from it
        frames, sound = g["6"]["inputs"][f"ref_videos.ref_video_{i}"], g["6"]["inputs"][f"ref_video_audios.ref_video_audio_{i}"]
        assert frames[0] == sound[0] and (frames[1], sound[1]) == (0, 1)
        comp = g[frames[0]]
        assert comp["class_type"] == "GetVideoComponents" and g[comp["inputs"]["video"][0]]["class_type"] == "LoadVideo"
    validate(g, object_info_for(g))
    only = wf.render(wf.coerce_params({"prompt": "x", "ref_images": "assets/inputs/subject.png"}), L4_CU13, "p", upload=up)
    assert dyn(only) == ["ref_images.ref_image_0"] and "9" in only  # the sampler chain survives
    none = wf.render(wf.coerce_params({"prompt": "x"}), L4_CU13, "p", upload=up)
    assert dyn(none) == [] and not {"20", "21", "22", "23"} & set(none)
    with pytest.raises(WorkflowError, match="takes 0..9 items"):
        wf.coerce_params({"prompt": "x", "ref_images": ["a.png"] * 10})


def test_edit_references(env):
    wf = load("minimax-h3-image/edit")
    up = lambda v, k: Path(v).name  # noqa: E731
    g = wf.render(wf.coerce_params(_examples("minimax-h3-image/edit")[0]), L4_CU13, "p", upload=up)
    assert "11" not in g and sorted(k for k in g["4"]["inputs"] if "." in k) == ["images.image_1"]
    assert g["4"]["inputs"]["images.image_1"] == ["10", 0] and g["10"]["inputs"]["image"] == "pavilion.png"
    g = wf.render(wf.coerce_params({"prompt": "x", "image": "assets/inputs/pavilion.png",
                                    "references": "assets/inputs/watch.png, assets/inputs/subject.png"}),
                  L4_CU13, "p", upload=up)
    refs = [g[g["4"]["inputs"][f"images.image_{i}"][0]]["inputs"]["image"] for i in (1, 2, 3)]
    assert refs == ["pavilion.png", "watch.png", "subject.png"]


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
