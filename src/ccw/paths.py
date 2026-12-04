"""Filesystem layout. Everything is overridable by env vars so tests can run anywhere."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Repo checkout holding workflows/ and models/ (src/ccw/ -> repo root)."""
    env = os.environ.get("CCW_REPO")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def home() -> Path:
    """Runtime state: jobs, logs, setup status. Survives notebook reconnects (lives on disk)."""
    return Path(os.environ.get("CCW_HOME", "/content/ccw"))


def comfy_root() -> Path:
    return Path(os.environ.get("CCW_COMFY_ROOT", "/content/ComfyUI"))


def comfy_url() -> str:
    return os.environ.get("CCW_COMFY_URL", "http://127.0.0.1:8188")


def comfy_port() -> int:
    return int(comfy_url().rsplit(":", 1)[-1].split("/")[0])


def jobs_dir() -> Path:
    return home() / "jobs"


def logs_dir() -> Path:
    return home() / "logs"


def workflows_dir() -> Path:
    return repo_root() / "workflows"


def registry_path() -> Path:
    return repo_root() / "models" / "registry.yaml"


def ensure_dirs() -> None:
    for d in (jobs_dir(), logs_dir()):
        d.mkdir(parents=True, exist_ok=True)
