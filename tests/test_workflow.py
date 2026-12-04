import json
import struct

import pytest

from ccw import models
from ccw.workflow import TRANSFORMS, WorkflowError, list_ids, load, validate

L4_CU13 = {"gpu": "NVIDIA L4", "gpu_cc": 8.9, "vram_gb": 22.5, "cuda": "13.0"}
L4_CU12 = {**L4_CU13, "cuda": "12.4"}


def test_align_17k_plus_5():
    f = TRANSFORMS["align_17k_plus_5"]
    assert f(124) == 124
    assert f(100) == 107
    assert f(1) == 5
    assert all((f(n) - 5) % 17 == 0 for n in range(1, 400))


def test_every_workflow_loads_and_binds(env):
    ids = list_ids()
    assert "minimax-h3/t2v" in ids
    reg = models.load_registry()
    for wid in ids:
        wf = load(wid)
        for key, m in wf.manifest["models"].items():
            assert str(m["bind"]["node"]) in wf.graph, (wid, key)
            models.resolve(m["id"], L4_CU13, reg)
        for name, p in wf.params.items():
            assert str(p["node"]) in wf.graph, (wid, name)
            assert p["input"] in wf.graph[str(p["node"])]["inputs"], (wid, name)


@pytest.mark.parametrize("facts,expect", [
    (L4_CU13, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    (L4_CU12, "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"),
    ({"cuda": None}, "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"),
])
def test_variant_by_cuda(env, facts, expect):
    assert models.resolve("h3.dit", facts)["name"] == expect


def test_coerce_params(env):
    wf = load("minimax-h3/t2v")
    v = wf.coerce_params({"prompt": "x", "length": "100", "width": "960"})
    assert v["length"] == 107 and v["width"] == 960 and isinstance(v["seed"], int)
    with pytest.raises(WorkflowError, match="required"):
        wf.coerce_params({})
    with pytest.raises(WorkflowError, match="unknown param"):
        wf.coerce_params({"prompt": "x", "cfg": 3})
    with pytest.raises(WorkflowError, match="multiple of 32"):
        wf.coerce_params({"prompt": "x", "width": 1000})


def test_render_binds_models_params_prefix(env):
    wf = load("minimax-h3/t2v")
    g = wf.render(wf.coerce_params({"prompt": "hello", "seed": 7}), L4_CU12, "ccw/r-1")
    assert g["1"]["inputs"]["unet_name"].endswith("fp8_scaled.safetensors")
    assert g["4"]["inputs"]["vae_name"] == "minimax_h3_video_vae_fp16.safetensors"
    assert g["6"]["inputs"]["prompt"] == "hello"
    assert g["14"]["inputs"]["noise_seed"] == 7
    assert g["9"]["inputs"]["filename_prefix"] == "ccw/r-1/video"
    assert wf.graph["6"]["inputs"]["prompt"] != "hello"  # template untouched


def test_validate(env):
    graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "a.safetensors", "extra": 1}},
             "2": {"class_type": "Foo", "inputs": {}}}
    info = {"UNETLoader": {"input": {"required": {"unet_name": [["a.safetensors"]]}}}}
    with pytest.raises(WorkflowError, match="'Foo' is not registered"):
        validate(graph, info)
    del graph["2"]
    g, warnings = validate(graph, info)
    assert "extra" not in g["1"]["inputs"] and warnings
    graph["1"]["inputs"]["unet_name"] = "missing.safetensors"
    with pytest.raises(WorkflowError, match="not available"):
        validate(graph, info)
    # new-style COMBO spec
    info["UNETLoader"]["input"]["required"]["unet_name"] = ["COMBO", {"options": ["a.safetensors"]}]
    with pytest.raises(WorkflowError, match="not available"):
        validate(graph, info)


def _safetensors(path, n=16):
    header = json.dumps({"t": {"dtype": "U8", "shape": [n], "data_offsets": [0, n]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x01" * n)
    return path.stat().st_size


def test_verify_safetensors(tmp_path):
    p = tmp_path / "m.safetensors"
    size = _safetensors(p)
    assert models.verify(p, size)
    assert not models.verify(p, size + 1)
    p.write_bytes(p.read_bytes()[:-3])  # truncated
    assert not models.verify(p, None)
    assert not models.verify(tmp_path / "missing.safetensors", None)


def test_progress_from_log():
    from ccw.jobs import progress_from_log
    prev = "100%|██████████| 8/8 [02:21<00:00, 17.6s/it]\nPrompt executed in 285.79 seconds\ngot prompt\n"
    assert progress_from_log(prev) == {"last_log": "got prompt"}
    sampling = prev + "Requested to load MiniMaxH3\n 50%|█████     | 4/8 [01:10<01:11, 17.79s/it]\n"
    p = progress_from_log(sampling)
    assert p["step"] == 4 and p["steps"] == 8 and p["phase"] == "sampling"
    decoding = sampling + "100%|██████████| 8/8 [02:21<00:00, 17.6s/it]\n[INFO] Requested to load MiniMaxH3VideoVAE\n"
    p = progress_from_log(decoding)
    assert p["phase"] == "decoding" and p["last_log"] == "Requested to load MiniMaxH3VideoVAE"
