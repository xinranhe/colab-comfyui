"""Inspect outputs without moving bytes to the agent: probe metadata, tiny thumbnails, notebook preview."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path


def probe(path: str | Path) -> dict:
    """Compact facts about a media file. Never raises."""
    p = Path(path)
    if not p.exists():
        return {"exists": False}
    info: dict = {"bytes": p.stat().st_size}
    suffix = p.suffix.lower()
    if suffix in (".png", ".jpg", ".jpeg", ".webp"):
        try:
            from PIL import Image
            with Image.open(p) as im:
                info.update(width=im.width, height=im.height, frames=getattr(im, "n_frames", 1))
        except Exception as e:  # noqa: BLE001
            info["probe_error"] = str(e)[:200]
        return info
    try:
        import av
        with av.open(str(p)) as c:
            if c.duration:
                info["duration_s"] = round(c.duration / 1e6, 2)
            for s in c.streams:
                cc = s.codec_context
                if s.type == "video":
                    info["video"] = {"codec": cc.name, "width": cc.width, "height": cc.height,
                                     "fps": float(s.average_rate) if s.average_rate else None,
                                     "frames": s.frames or None}
                elif s.type == "audio":
                    info["audio"] = {"codec": cc.name, "sample_rate": cc.sample_rate,
                                     "channels": getattr(cc, "channels", None)}
        return info
    except ImportError:
        pass
    except Exception as e:  # noqa: BLE001
        info["probe_error"] = str(e)[:200]
        return info
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "format=duration:stream=codec_type,codec_name,width,height,sample_rate",
                            "-of", "json", str(p)], capture_output=True, text=True, timeout=30)
        info["ffprobe"] = json.loads(r.stdout)
    except Exception as e:  # noqa: BLE001
        info["probe_error"] = str(e)[:200]
    return info


def extract_frame(video: str | Path, which: str, dest: Path) -> Path:
    """Save the first / last / N-th frame of a video as PNG (for image inputs chained from a video job)."""
    import av

    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame = None
    with av.open(str(video)) as c:
        for i, fr in enumerate(c.decode(c.streams.video[0])):
            if which == "first" or (which.isdigit() and i == int(which)):
                frame = fr
                break
            frame = fr  # "last": keep going
    if frame is None:
        raise ValueError(f"{video}: no frame {which!r}")
    frame.to_image().save(dest)
    return dest


def concat(clips: list[str | Path], dest: Path, crossfade_s: float = 0.25) -> dict:
    """Join clips end to end (re-encoded H.264 + AAC). Audio of neighbouring clips crossfades over
    `crossfade_s`; each audio track is padded by the same amount first, so the result stays in sync with
    the hard video cuts (the v5 storyboard approach upstream). Needs ffmpeg."""
    clips = [Path(c) for c in clips]
    if len(clips) < 2:
        raise ValueError("concat needs at least two clips")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-y", "-loglevel", "error"]
    for c in clips:
        args += ["-i", str(c)]
    n = len(clips)
    has_audio = all("audio" in probe(c) for c in clips)
    f = "".join(f"[{i}:v]setpts=PTS-STARTPTS[v{i}];" for i in range(n))
    f += "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    maps = ["-map", "[v]"]
    if has_audio:
        if crossfade_s > 0:
            # pad every clip but the last by the fade length, so cut points stay at the video cuts
            f += ";" + ";".join(f"[{i}:a]apad=pad_dur={crossfade_s}[a{i}]" for i in range(n - 1))
            f += f";[{n - 1}:a]anull[a{n - 1}]"
            last = "a0"
            for i in range(1, n):
                out = f"x{i}"
                f += f";[{last}][a{i}]acrossfade=d={crossfade_s}:c1=tri:c2=tri[{out}]"
                last = out
            f += f";[{last}]apad[a]"  # -shortest then cuts audio at the end of the video
        else:
            f += ";" + "".join(f"[{i}:a]" for i in range(n)) + f"concat=n={n}:v=0:a=1[a]"
        maps += ["-map", "[a]"]
    args += ["-filter_complex", f, *maps, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]
    if has_audio:
        args += ["-c:a", "aac", "-b:a", "192k", "-ar", "32000", "-ac", "2", "-shortest"]
    args += ["-movflags", "+faststart"]
    args += [str(dest)]
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg concat failed: " + r.stderr[-1500:])
    return {"path": str(dest), **probe(dest)}


def thumbnail_b64(path: str | Path, max_side: int = 256, quality: int = 60, frames: int = 4) -> dict:
    """Small JPEG (contact sheet for videos) as base64, for agents that can decode and view images.
    Typically 5-20 KB. Never use this for full-resolution transfer."""
    from PIL import Image

    p = Path(path)
    if p.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv"):
        import av
        with av.open(str(p)) as c:
            stream = c.streams.video[0]
            total = stream.frames or 0
            picks = {int(i * max(total - 1, 1) / max(frames - 1, 1)) for i in range(frames)} if total else None
            imgs = []
            for i, fr in enumerate(c.decode(stream)):
                if picks is None or i in picks:
                    imgs.append(fr.to_image())
                if picks is None and len(imgs) >= frames:
                    break
        for im in imgs:
            im.thumbnail((max_side, max_side))
        w, h = sum(im.width for im in imgs), max(im.height for im in imgs)
        sheet = Image.new("RGB", (w, h))
        x = 0
        for im in imgs:
            sheet.paste(im, (x, 0))
            x += im.width
        img = sheet
    else:
        img = Image.open(p).convert("RGB")
        img.thumbnail((max_side, max_side))
    import io
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return {"width": img.width, "height": img.height, "bytes": buf.tell(),
            "jpeg_b64": base64.b64encode(buf.getvalue()).decode()}


def preview(job_or_path: str, width: int = 640) -> None:
    """Show a job's outputs (or a file) inline in the notebook, for the human. Agents should not run
    it: the base64 payload would land in their context (use tools/ccw_pull.py to fetch files instead)."""
    from IPython.display import HTML, Image as IImage, display

    files = [job_or_path]
    if not Path(job_or_path).exists():
        from .jobs import load
        files = [o["path"] for o in load(job_or_path).get("outputs", [])]
    for f in files:
        p = Path(f)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            display(IImage(filename=str(p), width=width))
        else:
            b64 = base64.b64encode(p.read_bytes()).decode()
            display(HTML(f'<p>{p.name}</p><video width="{width}" controls>'
                         f'<source src="data:video/mp4;base64,{b64}" type="video/mp4"></video>'))
