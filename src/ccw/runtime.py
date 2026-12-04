"""Runtime facts (GPU, CUDA, disk) and ComfyUI install / start / stop."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import paths
from .comfy import Client


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def gpu_facts() -> dict:
    """GPU name, compute capability, VRAM, CUDA (from torch), free disk. Never raises."""
    facts: dict = {"gpu": None, "gpu_cc": None, "vram_gb": None, "cuda": None, "torch": None}
    try:
        out = _run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total",
                    "--format=csv,noheader,nounits"]).stdout.strip().splitlines()
        if out:
            name, cc, mem = [x.strip() for x in out[0].split(",")]
            facts.update(gpu=name, gpu_cc=float(cc), vram_gb=round(float(mem) / 1024, 1))
    except (FileNotFoundError, ValueError):
        pass
    # torch import is slow (~3 s) and may not exist locally: ask a subprocess.
    r = _run([sys.executable, "-c",
              "import json,torch;print(json.dumps([torch.__version__, torch.version.cuda]))"])
    if r.returncode == 0:
        try:
            facts["torch"], facts["cuda"] = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            pass
    root = paths.comfy_root().parent if paths.comfy_root().parent.exists() else Path("/")
    facts["disk_free_gb"] = round(shutil.disk_usage(root).free / 1024**3, 1)
    return facts


def gpu_problems(facts: dict, req: dict | None) -> list[str]:
    """Why this runtime can't run a workflow with GPU requirements `req` (empty list = fine)."""
    req = req or {}
    problems = []
    if not facts.get("gpu"):
        problems.append("no GPU: switch the Colab runtime type to L4 (Runtime > Change runtime type)")
        return problems
    if req.get("min_cc") and (facts.get("gpu_cc") or 0) < req["min_cc"]:
        problems.append(f"{facts['gpu']} has compute capability {facts['gpu_cc']}, "
                        f"needs >= {req['min_cc']} (T4 is too old; use L4 or A100)")
    if req.get("min_vram_gb") and (facts.get("vram_gb") or 0) < req["min_vram_gb"]:
        problems.append(f"{facts['gpu']} has {facts['vram_gb']} GB VRAM, needs >= {req['min_vram_gb']}")
    return problems


# ---------------------------------------------------------------- ComfyUI

def comfy_installed() -> bool:
    return (paths.comfy_root() / "main.py").exists()


def comfy_commit() -> str | None:
    if not comfy_installed():
        return None
    r = _run(["git", "-C", str(paths.comfy_root()), "rev-parse", "HEAD"])
    return r.stdout.strip() or None


def install_comfy(repo: str, ref: str | None, log=print) -> str:
    """Clone ComfyUI at `ref` (branch, tag or full sha) and pip-install its requirements. Idempotent."""
    root = paths.comfy_root()
    if not (root / ".git").exists():
        root.mkdir(parents=True, exist_ok=True)
        log(f"cloning ComfyUI into {root}")
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "remote", "add", "origin", repo], check=True)
    if ref and comfy_commit() != ref:
        log(f"checking out ComfyUI {ref}")
        subprocess.run(["git", "-C", str(root), "fetch", "-q", "--depth", "1", "origin", ref], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "FETCH_HEAD"], check=True)
    elif not ref and not (root / "main.py").exists():
        subprocess.run(["git", "-C", str(root), "fetch", "-q", "--depth", "1", "origin", "HEAD"], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "FETCH_HEAD"], check=True)
    stamp = paths.home() / "comfy_requirements.done"
    commit = comfy_commit()
    if not stamp.exists() or stamp.read_text().strip() != commit:
        log("pip installing ComfyUI requirements + av")
        r = _run([sys.executable, "-m", "pip", "install", "-q", "-r", str(root / "requirements.txt"), "av"])
        if r.returncode != 0:
            raise RuntimeError("pip install failed:\n" + r.stderr[-2000:])
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(commit or "")
    return commit or ""


def comfy_log_path() -> Path:
    return paths.logs_dir() / "comfyui.log"


def start_comfy(extra_args: list[str] | None = None, timeout: float = 180, log=print) -> dict:
    """Start ComfyUI headless in its own session (survives the cell / kernel). Idempotent."""
    client = Client()
    if client.ready():
        return {"started": False, "url": paths.comfy_url()}
    paths.ensure_dirs()
    subprocess.run(["pkill", "-9", "-f", f"main.py.*--port {paths.comfy_port()}"], check=False)
    args = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(paths.comfy_port())]
    args += extra_args if extra_args is not None else ["--lowvram"]
    log("starting ComfyUI: " + " ".join(args[1:]))
    proc = subprocess.Popen(args, cwd=str(paths.comfy_root()), stdout=open(comfy_log_path(), "w"),
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    (paths.home() / "comfyui.pid").write_text(str(proc.pid))
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("ComfyUI exited early:\n" + tail(comfy_log_path(), 30))
        if client.ready():
            return {"started": True, "pid": proc.pid, "url": paths.comfy_url(),
                    "startup_s": round(time.time() - t0, 1)}
        time.sleep(2)
    raise RuntimeError(f"ComfyUI not ready after {timeout}s:\n" + tail(comfy_log_path(), 30))


def stop_comfy() -> bool:
    pid_file = paths.home() / "comfyui.pid"
    stopped = False
    if pid_file.exists():
        try:
            os.killpg(int(pid_file.read_text()), 15)
            stopped = True
        except (ProcessLookupError, ValueError, PermissionError):
            pass
        pid_file.unlink(missing_ok=True)
    subprocess.run(["pkill", "-f", f"main.py.*--port {paths.comfy_port()}"], check=False)
    return stopped


def tail(path: Path, n: int = 10) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(errors="replace").splitlines()
    # strip ANSI colour codes, they waste agent tokens
    import re
    return "\n".join(re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in lines[-n:])
