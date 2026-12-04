"""Minimal stdlib client for the ComfyUI HTTP API."""

from __future__ import annotations

import json
import mimetypes
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from . import paths


class ComfyError(RuntimeError):
    pass


class Client:
    def __init__(self, url: str | None = None, client_id: str = "ccw"):
        self.url = (url or paths.comfy_url()).rstrip("/")
        self.client_id = client_id
        self._object_info: dict | None = None

    # -- transport
    def _request(self, path: str, data: bytes | None = None, headers: dict | None = None,
                 timeout: float = 30):
        req = urllib.request.Request(self.url + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read().decode()
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            try:
                detail = json.loads(body)
            except ValueError:
                detail = body[:2000]
            raise ComfyError(json.dumps({"http": e.code, "path": path, "detail": detail})) from None
        return json.loads(body) if body.strip() else {}

    def get(self, path: str, timeout: float = 30):
        return self._request(path, timeout=timeout)

    def post(self, path: str, payload: dict | None = None, timeout: float = 30):
        return self._request(path, json.dumps(payload or {}).encode(),
                             {"Content-Type": "application/json"}, timeout)

    # -- API
    def ready(self) -> bool:
        try:
            return "devices" in self.get("/system_stats", timeout=3)
        except (OSError, ComfyError, ValueError):
            return False

    def system_stats(self) -> dict:
        return self.get("/system_stats")

    def object_info(self, refresh: bool = False) -> dict:
        if self._object_info is None or refresh:
            self._object_info = self.get("/object_info", timeout=120)
        return self._object_info

    def submit(self, graph: dict) -> str:
        r = self.post("/prompt", {"prompt": graph, "client_id": self.client_id})
        if r.get("node_errors"):
            raise ComfyError(json.dumps({"node_errors": r["node_errors"]}))
        return r["prompt_id"]

    def history(self, prompt_id: str) -> dict | None:
        return self.get(f"/history/{prompt_id}").get(prompt_id)

    def queue(self) -> dict:
        q = self.get("/queue")
        return {"running": [i[1] for i in q.get("queue_running", [])],
                "pending": [i[1] for i in q.get("queue_pending", [])]}

    def interrupt(self) -> None:
        self.post("/interrupt")

    def delete_pending(self, prompt_ids: list[str]) -> None:
        self.post("/queue", {"delete": prompt_ids})

    def upload_image(self, path: Path, overwrite: bool = True, content_name: bool = False) -> str:
        """Upload a file (image, video or audio) into ComfyUI's input/ folder; returns the name to put in
        LoadImage / LoadVideo / LoadAudio. content_name=True names it <stem>_<sha1[:10]><ext>, so two
        different files with the same name never overwrite each other."""
        path = Path(path)
        data = path.read_bytes()
        name = path.name
        if content_name:
            import hashlib
            name = f"{path.stem}_{hashlib.sha1(data).hexdigest()[:10]}{path.suffix.lower()}"
        boundary = uuid.uuid4().hex
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\n"
            f"{'true' if overwrite else 'false'}\r\n".encode(),
            (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
             f"Content-Type: {ctype}\r\n\r\n").encode() + data + b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
        r = self._request("/upload/image", b"".join(parts),
                          {"Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=120)
        return f"{r['subfolder']}/{r['name']}" if r.get("subfolder") else r["name"]


def output_files(history: dict) -> list[dict]:
    """Files a finished prompt wrote, as {node, path, kind}. Handles images/videos/gifs/audio keys."""
    files = []
    for node_id, out in (history.get("outputs") or {}).items():
        for key, items in out.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict) or "filename" not in it:
                    continue
                base = {"output": "output", "temp": "temp", "input": "input"}.get(it.get("type", "output"), "output")
                p = paths.comfy_root() / base / it.get("subfolder", "") / it["filename"]
                files.append({"node": node_id, "path": str(p), "kind": key, "type": it.get("type", "output")})
    return files


def status_summary(history: dict) -> dict:
    """success / error + timing and the error message (trimmed) from a history entry."""
    st = history.get("status") or {}
    msgs = st.get("messages") or []
    ts = {m[0]: m[1].get("timestamp") for m in msgs if isinstance(m, list) and len(m) == 2}
    out = {"status": st.get("status_str") or ("success" if st.get("completed") else "unknown")}
    if ts.get("execution_start") and (ts.get("execution_success") or ts.get("execution_error")):
        end = ts.get("execution_success") or ts.get("execution_error")
        out["render_s"] = round((end - ts["execution_start"]) / 1000, 1)
    for m in msgs:
        if isinstance(m, list) and m[0] in ("execution_error", "execution_interrupted"):
            d = m[1]
            out["error"] = {k: d.get(k) for k in ("node_id", "node_type", "exception_type", "exception_message")
                            if d.get(k) is not None}
            if isinstance(out["error"].get("exception_message"), str):
                out["error"]["exception_message"] = out["error"]["exception_message"][:1500]
            if m[0] == "execution_interrupted":
                out["status"] = "interrupted"
    return out
