"""ccw: run reusable ComfyUI workflows on a Colab GPU runtime, driven by coding agents.

Python API for notebook users (agents use the CLI, `python -m ccw ...`):

    from ccw import run, wait, preview
    job = run("minimax-h3/t2v", prompt="...", seed=1)
    wait([job["job"]])
    preview(job["job"])
"""

__version__ = "0.1.0"


def run(workflow: str, **params):
    from .jobs import submit_render
    return submit_render(workflow, params)


def wait(job_ids, timeout: float = 270):
    from .jobs import wait_jobs
    return wait_jobs(job_ids, timeout)


def preview(job_or_path: str, width: int = 640):
    from .media import preview as _preview
    return _preview(job_or_path, width)
