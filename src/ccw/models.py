"""Model registry: resolve variants for this runtime, verify files, download from Hugging Face."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import time
from pathlib import Path

import yaml

from . import paths


def load_registry(path: Path | None = None) -> dict:
    return yaml.safe_load(Path(path or paths.registry_path()).read_text())


def _version_tuple(v) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", str(v))[:3]) or (0,)


def _compare(actual, spec: str) -> bool:
    """`spec` like ">=13", "<12.4", "==12.6", or a bare value meaning ==."""
    m = re.match(r"\s*(>=|<=|==|!=|>|<)?\s*(.+)", str(spec))
    op, want = m.group(1) or "==", m.group(2)
    a, b = _version_tuple(actual), _version_tuple(want)
    n = max(len(a), len(b)) if op in ("==", "!=") else len(b)
    a, b = (a + (0,) * 3)[:n], (b + (0,) * 3)[:n]
    return {">=": a >= b, "<=": a <= b, "==": a == b, "!=": a != b, ">": a > b, "<": a < b}[op]


def matches(when: dict | None, facts: dict) -> bool:
    for key, spec in (when or {}).items():
        actual = facts.get({"min_vram_gb": "vram_gb", "min_cc": "gpu_cc"}.get(key, key))
        if actual is None:
            return False
        if key in ("min_vram_gb", "min_cc"):
            if float(actual) < float(spec):
                return False
        elif not _compare(actual, spec):
            return False
    return True


def resolve(model_id: str, facts: dict, registry: dict | None = None) -> dict:
    """Pick the variant of `model_id` for this runtime -> {id, repo, file, size, subdir, name, local}."""
    registry = registry or load_registry()
    entry = (registry.get("models") or {}).get(model_id)
    if entry is None:
        raise KeyError(f"model id {model_id!r} not in models/registry.yaml")
    for v in entry["variants"]:
        if matches(v.get("when"), facts):
            name = v.get("name") or Path(v["file"]).name
            local = paths.comfy_root() / "models" / entry["subdir"] / name
            return {"id": model_id, "repo": entry["repo"], "file": v["file"], "size": v.get("size"),
                    "subdir": entry["subdir"], "name": name, "local": str(local)}
    raise LookupError(f"no variant of {model_id!r} matches runtime {facts}")


def verify(path: Path, size: int | None) -> bool:
    """Exact size + safetensors header covers the whole file (catches truncated downloads)."""
    path = Path(path)
    if not path.is_file():
        return False
    actual = path.stat().st_size
    if size is not None and actual != size:
        return False
    if path.suffix != ".safetensors":
        return actual > 0
    try:
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hlen))
        end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
        return 8 + hlen + end == actual
    except (OSError, ValueError, KeyError, struct.error):
        return False


def download(spec: dict, log=print) -> dict:
    """Fetch one resolved model into ComfyUI's models/ folder. Idempotent; verified."""
    local = Path(spec["local"])
    if verify(local, spec["size"]):
        return {"id": spec["id"], "name": spec["name"], "ok": True, "cached": True}
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    log(f"downloading {spec['repo']}/{spec['file']} ({(spec['size'] or 0) / 1024**3:.1f} GiB)")
    stage = paths.comfy_root() / "models" / ".ccw_download"
    got = Path(hf_hub_download(repo_id=spec["repo"], filename=spec["file"], local_dir=str(stage)))
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.is_symlink() or local.exists():
        local.unlink()
    shutil.move(str(got), str(local))
    ok = verify(local, spec["size"])
    if not ok:
        local.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded {spec['name']} failed size/header verification")
    return {"id": spec["id"], "name": spec["name"], "ok": True, "cached": False,
            "seconds": round(time.time() - t0, 1)}


def status(model_ids: list[str], facts: dict, registry: dict | None = None) -> list[dict]:
    registry = registry or load_registry()
    out = []
    for mid in model_ids:
        spec = resolve(mid, facts, registry)
        local = Path(spec["local"])
        partial = local.stat().st_size if local.exists() else 0
        out.append({"id": mid, "name": spec["name"], "ok": verify(local, spec["size"]),
                    "gib": round((spec["size"] or partial) / 1024**3, 2)})
    return out
