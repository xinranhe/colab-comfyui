"""Test fixtures: isolated CCW_HOME / ComfyUI root, and a fake ComfyUI HTTP server."""

from __future__ import annotations

import json
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def object_info_for(*graphs: dict) -> dict:
    """Fake /object_info for the classes in `graphs`: literal inputs required (enums for *_name), linked
    inputs optional (they differ between e.g. t2v and i2v), dotted dynamic inputs not listed."""
    info: dict = {}
    for node in (n for g in graphs for n in g.values()):
        spec = info.setdefault(node["class_type"], {"input": {"required": {}, "optional": {}}})["input"]
        req = spec["required"]
        for k, v in node["inputs"].items():
            if "." in k:
                continue
            if isinstance(v, list):
                spec["optional"][k] = ["*"]
            elif k.endswith("_name") and k != "sampler_name":
                req.setdefault(k, [[]])
                if v not in req[k][0]:
                    req[k][0].append(v)
            else:
                req[k] = ["*"]
    return info


class FakeComfy:
    def __init__(self, root: Path, object_info: dict, polls_until_done: int = 2):
        self.root = root
        self.object_info = object_info
        self.polls_until_done = polls_until_done
        self.prompts: dict[str, dict] = {}
        self.polls: dict[str, int] = {}
        self.uploads: list[str] = []
        self.interrupted = False
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj, code=200):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/system_stats":
                    return self._send({"devices": [{"vram_total": 24 * 1024**3, "vram_free": 20 * 1024**3}]})
                if self.path == "/object_info":
                    return self._send(fake.object_info)
                if self.path == "/queue":
                    running = [[0, pid] for pid, n in fake.polls.items() if 0 < n < fake.polls_until_done]
                    pending = [[1, pid] for pid, n in fake.polls.items() if n == 0]
                    return self._send({"queue_running": running, "queue_pending": pending})
                m = re.match(r"/history/(.+)", self.path)
                if m:
                    pid = m.group(1)
                    if pid not in fake.prompts:
                        return self._send({})
                    fake.polls[pid] += 1
                    if fake.polls[pid] < fake.polls_until_done:
                        return self._send({})
                    return self._send({pid: fake.history(pid)})
                self._send({"error": "nope"}, 404)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path == "/prompt":
                    graph = json.loads(body)["prompt"]
                    pid = str(uuid.uuid4())
                    fake.prompts[pid] = graph
                    fake.polls[pid] = 0
                    return self._send({"prompt_id": pid, "number": len(fake.prompts), "node_errors": {}})
                if self.path == "/upload/image":
                    name = re.search(rb'filename="([^"]+)"', body).group(1).decode()
                    fake.uploads.append(name)
                    return self._send({"name": name, "subfolder": "", "type": "input"})
                if self.path == "/interrupt":
                    fake.interrupted = True
                    return self._send({})
                if self.path == "/queue":
                    return self._send({})
                self._send({"error": "nope"}, 404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def history(self, pid: str) -> dict:
        """Write a fake output for every SaveVideo/SaveImage node and report success."""
        outputs = {}
        for nid, node in self.prompts[pid].items():
            if node["class_type"] in ("SaveVideo", "SaveImage"):
                prefix = node["inputs"]["filename_prefix"]
                sub, base = prefix.rsplit("/", 1)
                ext = "mp4" if node["class_type"] == "SaveVideo" else "png"
                fn = f"{base}_00001_.{ext}"
                p = self.root / "output" / sub / fn
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"\x00" * 1234)
                outputs[nid] = {"images": [{"filename": fn, "subfolder": sub, "type": "output"}],
                                "animated": [True]}
        return {"outputs": outputs, "status": {"status_str": "success", "completed": True, "messages": [
            ["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 235500}]]}}

    def close(self):
        self.server.shutdown()


@pytest.fixture
def env(tmp_path, monkeypatch):
    home, comfy_root = tmp_path / "ccw", tmp_path / "ComfyUI"
    (comfy_root / "output").mkdir(parents=True)
    monkeypatch.setenv("CCW_HOME", str(home))
    monkeypatch.setenv("CCW_COMFY_ROOT", str(comfy_root))
    monkeypatch.setenv("CCW_REPO", str(REPO))
    monkeypatch.setenv("CCW_POLL_S", "0.05")
    home.mkdir()
    (home / "facts.json").write_text(json.dumps(
        {"gpu": "NVIDIA L4", "gpu_cc": 8.9, "vram_gb": 22.5, "cuda": "13.0", "torch": "2.14.1+cu130"}))
    return {"home": home, "comfy_root": comfy_root, "tmp": tmp_path}


@pytest.fixture
def fake_comfy(env, monkeypatch):
    from ccw import models
    from ccw.workflow import list_ids, load
    info = object_info_for(*(load(w).graph for w in list_ids()))
    # the registry may bind other (CUDA-specific) filenames than the vendored graphs: offer every variant
    loaders = {"diffusion_models": ("UNETLoader", "unet_name"), "text_encoders": ("CLIPLoader", "clip_name"),
               "vae": ("VAELoader", "vae_name"), "loras": ("LoraLoaderModelOnly", "lora_name")}
    for m in models.load_registry()["models"].values():
        cls, inp = loaders[m["subdir"]]
        opts = info[cls]["input"]["required"][inp][0]
        opts += [v["file"].rsplit("/", 1)[-1] for v in m["variants"] if v["file"].rsplit("/", 1)[-1] not in opts]
    fake = FakeComfy(env["comfy_root"], info)
    monkeypatch.setenv("CCW_COMFY_URL", fake.url)
    yield fake
    fake.close()
