"""`python -m ccw <command>` — every command prints exactly one JSON object as its last line."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from . import __version__, comfy, jobs, models, paths, runtime
from .workflow import WorkflowError, list_ids, load as load_workflow


def emit(obj: dict) -> None:
    print(json.dumps(obj, ensure_ascii=False, default=str), flush=True)


def _kv(pairs: list[str]) -> dict:
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise WorkflowError(f"--set expects key=value, got {p!r}")
        k, v = p.split("=", 1)
        out[k.strip()] = v
    return out


# ---------------------------------------------------------------- commands

def cmd_doctor(a) -> dict:
    f = jobs.facts(refresh=True)
    client = comfy.Client()
    up = client.ready()
    out = {"ok": True, "ccw": __version__, "repo": str(paths.repo_root()), **f,
           "comfyui": {"installed": runtime.comfy_installed(), "commit": (runtime.comfy_commit() or "")[:10],
                       "running": up, "url": paths.comfy_url()},
           "workflows": {}}
    registry = models.load_registry()
    for wid in list_ids():
        wf = load_workflow(wid)
        problems = runtime.gpu_problems(f, wf.requires.get("gpu"))
        try:
            st = models.status(wf.model_ids, f, registry)
            missing = [m["name"] for m in st if not m["ok"]]
        except LookupError as e:
            missing = [str(e)]
        out["workflows"][wid] = {"gpu_ok": not problems, "models_missing": missing,
                                 **({"problems": problems} if problems else {})}
    if not f.get("gpu"):
        out["next"] = "This runtime has no GPU. Ask the user before replacing it: `colab stop -s <session>`, then `colab new -s ccw --gpu L4`."
    elif not up:
        out["next"] = "Run: python -m ccw setup <workflow>"
    return out


def cmd_workflows(a) -> dict:
    if a.id:
        return {"ok": True, **load_workflow(a.id).describe()}
    return {"ok": True, "workflows": {w: load_workflow(w).manifest.get("title") for w in list_ids()}}


def cmd_setup(a) -> dict:
    r = jobs.submit_setup(a.workflows, comfy_ref=a.comfy_ref, start_server=not a.no_server)
    if r.get("ok") and a.wait:
        return {**r, **jobs.wait_jobs([r["job"]], timeout=a.wait)}
    return r


def _batch_items(a) -> list[dict]:
    items: list[dict] = []
    if a.batch:
        data = json.loads(Path(a.batch).read_text())
        items = data if isinstance(data, list) else [data]
    if a.example:
        wf = load_workflow(a.workflow)
        ex = json.loads((wf.dir / "examples.json").read_text())
        chosen = [e for e in ex if e.get("name") in a.example or "all" in a.example]
        if not chosen:
            raise WorkflowError(f"no example named {a.example}; have {[e.get('name') for e in ex]}")
        items += chosen
    base = {**(json.loads(a.params_json) if a.params_json else {}), **_kv(a.set)}
    if not items:
        return [base]
    return [{**it, **base} for it in items]


def cmd_run(a) -> dict:
    client = comfy.Client()
    submitted = []
    for item in _batch_items(a):
        item = dict(item)
        note = item.pop("name", None)
        r = jobs.submit_render(a.workflow, item, client=client, note=note)
        if not r.get("ok"):
            return {**r, "submitted": submitted}
        submitted.append(r)
    out = {"ok": True, "jobs": [s["job"] for s in submitted], "submitted": submitted}
    if a.wait:
        out.update(jobs.wait_jobs(out["jobs"], timeout=a.wait, client=client))
        out["jobs_state"] = out.pop("jobs")
        out["jobs"] = [s["job"] for s in submitted]
    return out


def cmd_wait(a) -> dict:
    ids = a.jobs or [r["job"] for r in jobs.all_jobs() if r.get("status") not in jobs.TERMINAL]
    if not ids:
        return {"ok": True, "done": True, "jobs": [], "note": "no unfinished jobs"}
    return jobs.wait_jobs(ids, timeout=a.timeout)


def cmd_status(a) -> dict:
    if a.job:
        return {"ok": True, **jobs.state(a.job)}
    client = comfy.Client()
    up = client.ready()
    recent = jobs.all_jobs()[-a.last:]
    views = []
    for r in recent:
        try:
            views.append(jobs.state(r["job"], client, probe=False) if up or r["kind"] == "setup"
                         or r.get("status") in jobs.TERMINAL else
                         {"job": r["job"], "status": r.get("status"), "note": "ComfyUI down"})
        except Exception as e:  # noqa: BLE001
            views.append({"job": r["job"], "error": str(e)[:300]})
    out = {"ok": True, "comfyui_running": up, "jobs": views}
    if up:
        out["queue"] = {k: len(v) for k, v in client.queue().items()}
        try:
            dev = client.system_stats()["devices"][0]
            out["vram_used_gb"] = round((dev["vram_total"] - dev["vram_free"]) / 1024**3, 1)
        except (KeyError, IndexError):
            pass
    return out


def cmd_outputs(a) -> dict:
    rows = []
    for r in jobs.all_jobs():
        if r["kind"] == "render" and r.get("outputs"):
            for o in r["outputs"]:
                rows.append({"job": r["job"], "workflow": r["workflow"], "note": r.get("note"),
                             "path": o["path"], **{k: o[k] for k in ("bytes", "duration_s") if k in o}})
    return {"ok": True, "outputs": rows[-a.last:]}


def cmd_cancel(a) -> dict:
    return jobs.cancel(a.job)


def cmd_thumb(a) -> dict:
    from .media import thumbnail_b64
    target = a.target
    if not Path(target).exists():
        outs = jobs.load(target).get("outputs") or []
        if not outs:
            return {"ok": False, "error": f"job {target} has no outputs"}
        target = outs[0]["path"]
    return {"ok": True, "path": target, **thumbnail_b64(target, max_side=a.max_side, frames=a.frames)}


def cmd_concat(a) -> dict:
    """Join finished video jobs (or files) into one clip, audio crossfaded at the cuts."""
    from . import media, paths
    clips = []
    for t in a.clips:
        if Path(t).exists():
            clips.append(t)
            continue
        rec = jobs.load(t.removeprefix("job:"))
        outs = [o for o in rec.get("outputs") or [] if o.get("type", "output") == "output"]
        if rec.get("status") != "success" or not outs:
            return {"ok": False, "error": f"{t}: job is {rec.get('status')!r} with no outputs; wait for it first"}
        clips.append(outs[0]["path"])
    dest = Path(a.out) if a.out else paths.comfy_root() / "output" / "ccw" / f"{jobs.new_id('c')}.mp4"
    return {"ok": True, "inputs": clips, **media.concat(clips, dest, crossfade_s=a.crossfade)}


def cmd_comfy(a) -> dict:
    if a.action == "start":
        return {"ok": True, **runtime.start_comfy(extra_args=a.args or None)}
    if a.action == "stop":
        return {"ok": True, "stopped": runtime.stop_comfy()}
    if a.action == "restart":
        runtime.stop_comfy()
        time.sleep(2)
        return {"ok": True, **runtime.start_comfy(extra_args=a.args or None)}
    return {"ok": True, "log_tail": runtime.tail(runtime.comfy_log_path(), a.lines)}


def cmd_teardown(a) -> dict:
    stopped = runtime.stop_comfy()
    if a.unassign:
        emit({"ok": True, "comfyui_stopped": stopped, "unassign": True})
        from google.colab import runtime as colab_runtime  # type: ignore
        colab_runtime.unassign()
    return {"ok": True, "comfyui_stopped": stopped, "unassign": False,
            "note": "Runtime still billing; release it in Colab or with --unassign"}


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ccw", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="GPU/CUDA/disk, ComfyUI state, per-workflow readiness")

    s = sub.add_parser("workflows", help="list workflows, or describe one")
    s.add_argument("id", nargs="?")

    s = sub.add_parser("setup", help="install ComfyUI + models for workflows (background job)")
    s.add_argument("workflows", nargs="+")
    s.add_argument("--comfy-ref", help="ComfyUI branch/tag/sha (default: pinned in models/registry.yaml)")
    s.add_argument("--no-server", action="store_true", help="don't start ComfyUI afterwards")
    s.add_argument("--wait", type=float, default=0, help="block up to N seconds")

    s = sub.add_parser("run", help="submit render job(s)")
    s.add_argument("workflow")
    s.add_argument("--set", action="append", metavar="KEY=VALUE", help="param value (repeatable)")
    s.add_argument("--params-json", help="params as a JSON object")
    s.add_argument("--batch", help="JSON file: list of param objects (optional 'name' per item)")
    s.add_argument("--example", action="append", help="use named example(s) from examples.json ('all')")
    s.add_argument("--wait", type=float, default=0, help="block up to N seconds after submitting")

    s = sub.add_parser("wait", help="wait for jobs (default: all unfinished) up to --timeout")
    s.add_argument("jobs", nargs="*")
    s.add_argument("--timeout", type=float, default=270)

    s = sub.add_parser("status", help="one job, or ComfyUI + recent jobs")
    s.add_argument("job", nargs="?")
    s.add_argument("--last", type=int, default=8)

    s = sub.add_parser("outputs", help="files produced by finished jobs")
    s.add_argument("--last", type=int, default=20)

    s = sub.add_parser("cancel", help="cancel a queued or running render")
    s.add_argument("job")

    s = sub.add_parser("thumb", help="tiny base64 JPEG / contact sheet of a job output or file")
    s.add_argument("target")
    s.add_argument("--max-side", type=int, default=256)
    s.add_argument("--frames", type=int, default=4)

    s = sub.add_parser("concat", help="join video jobs/files in order; audio crossfades at the cuts")
    s.add_argument("clips", nargs="+", help="job ids or video paths, in order")
    s.add_argument("--crossfade", type=float, default=0.25, help="audio crossfade seconds (0 = hard cut)")
    s.add_argument("--out", help="output path (default ComfyUI/output/ccw/c-<id>.mp4)")

    s = sub.add_parser("comfy", help="start | stop | restart | log")
    s.add_argument("action", choices=["start", "stop", "restart", "log"])
    s.add_argument("--lines", type=int, default=20)
    s.add_argument("args", nargs="*", help="extra ComfyUI args for start/restart (default --lowvram)")

    s = sub.add_parser("teardown", help="stop ComfyUI; --unassign also releases the Colab runtime")
    s.add_argument("--unassign", action="store_true")

    s = sub.add_parser("_setup-worker")
    s.add_argument("job")
    return p


COMMANDS = {"doctor": cmd_doctor, "workflows": cmd_workflows, "setup": cmd_setup, "run": cmd_run,
            "wait": cmd_wait, "status": cmd_status, "outputs": cmd_outputs, "cancel": cmd_cancel,
            "thumb": cmd_thumb, "concat": cmd_concat, "comfy": cmd_comfy, "teardown": cmd_teardown}


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "_setup-worker":
        jobs.run_setup_worker(a.job)
        return 0
    try:
        emit(COMMANDS[a.cmd](a))
        return 0
    except (WorkflowError, KeyError, LookupError, comfy.ComfyError) as e:
        emit({"ok": False, "error": str(e).strip("'\"")})
    except Exception as e:  # noqa: BLE001
        emit({"ok": False, "error": f"{type(e).__name__}: {e}"[:2000],
              "trace": traceback.format_exc(limit=3)[-1500:]})
    return 1


if __name__ == "__main__":
    sys.exit(main())
