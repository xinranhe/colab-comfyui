#!/usr/bin/env python3
"""Regenerate the sample inputs in assets/inputs/ (small, synthetic, committed to the repo).

The drawings and the audio/video follow kuhung/minimax-h3-colab-workflow's benchmark inputs
(scripts/colab_mcp_v3_orchestrator.py, build_v5_notebook.py). Needs Pillow and ffmpeg.

    python tools/make_sample_inputs.py [--out assets/inputs]
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

W, H = 960, 544
CX, CY = W // 2, H // 2
DUR = 5.166  # 124 frames at 24 fps


def watch() -> Image.Image:
    im = Image.new("RGB", (W, H), (12, 14, 20))
    d = ImageDraw.Draw(im)
    d.ellipse([CX - 190, CY - 190, CX + 190, CY + 190], fill=(160, 165, 175), outline=(220, 225, 235), width=3)
    d.ellipse([CX - 160, CY - 160, CX + 160, CY + 160], fill=(12, 28, 56), outline=(200, 180, 110), width=2)
    for hr in range(12):
        a = math.radians(hr * 30 - 90)
        d.line([(CX + math.cos(a) * 152, CY + math.sin(a) * 152),
                (CX + math.cos(a) * 138, CY + math.sin(a) * 138)], fill=(235, 205, 120), width=3)
    d.line([(CX, CY), (CX + 70, CY - 40)], fill=(240, 240, 250), width=5)
    d.line([(CX, CY + 20), (CX, CY - 130)], fill=(235, 60, 50), width=2)
    return im


def morph_start() -> Image.Image:
    im = Image.new("RGB", (W, H), (10, 10, 14))
    d = ImageDraw.Draw(im)
    d.polygon([(CX - 240, CY + 140), (CX + 240, CY + 140), (CX + 280, CY + 220), (CX - 280, CY + 220)], fill=(20, 22, 26))
    d.ellipse([CX - 150, CY - 150, CX + 150, CY + 150], outline=(180, 150, 80), width=8)
    return im


def morph_end() -> Image.Image:
    im = Image.new("RGB", (W, H), (8, 12, 22))
    d = ImageDraw.Draw(im)
    d.polygon([(CX - 240, CY + 140), (CX + 240, CY + 140), (CX + 280, CY + 220), (CX - 280, CY + 220)], fill=(16, 20, 32))
    d.ellipse([CX - 160, CY - 112, CX + 160, CY + 112], outline=(0, 210, 255), width=4)
    d.ellipse([CX - 25, CY - 25, CX + 25, CY + 25], fill=(255, 255, 255))
    return im


def subject() -> Image.Image:
    im = Image.new("RGB", (W, H), (14, 16, 22))
    d = ImageDraw.Draw(im)
    d.polygon([(CX - 180, H), (CX - 130, CY + 90), (CX + 130, CY + 90), (CX + 180, H)], fill=(28, 32, 44))
    d.ellipse([CX - 65, CY - 90, CX + 65, CY + 45], fill=(225, 185, 155))
    d.arc([CX - 67, CY - 92, CX + 67, CY + 47], start=120, end=240, fill=(0, 210, 255), width=4)
    return im


def pavilion(size: int = 1024) -> Image.Image:
    """A simple glass pavilion over still water, as the source for the edit example."""
    s = size
    im = Image.new("RGB", (s, s))
    d = ImageDraw.Draw(im)
    for y in range(s // 2):  # dawn sky gradient
        t = y / (s / 2)
        d.line([(0, y), (s, y)], fill=(int(70 + 90 * t), int(90 + 70 * t), int(120 + 40 * t)))
    d.polygon([(0, s * 0.5), (s * 0.25, s * 0.28), (s * 0.45, s * 0.5)], fill=(48, 62, 58))
    d.polygon([(s * 0.55, s * 0.5), (s * 0.8, s * 0.24), (s, s * 0.5)], fill=(40, 54, 52))
    d.rectangle([0, s * 0.5, s, s], fill=(22, 34, 40))  # water
    x0, x1, y0, y1 = s * 0.3, s * 0.7, s * 0.36, s * 0.5
    d.rectangle([x0 - 30, y0 - 14, x1 + 30, y0], fill=(120, 84, 52))  # cedar roof
    d.rectangle([x0, y0, x1, y1], fill=(196, 150, 88), outline=(90, 64, 40), width=4)  # lit glass
    for i in range(1, 6):
        x = x0 + (x1 - x0) * i / 6
        d.line([(x, y0), (x, y1)], fill=(90, 64, 40), width=3)
    refl = im.crop((0, 0, s, s // 2)).transpose(Image.FLIP_TOP_BOTTOM)
    refl = Image.blend(refl, Image.new("RGB", refl.size, (22, 34, 40)), 0.55).filter(ImageFilter.GaussianBlur(3))
    im.paste(refl, (0, s // 2))
    return im


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets" / "inputs")
    out = ap.parse_args(argv).out
    out.mkdir(parents=True, exist_ok=True)
    w = watch()
    images = {
        "watch.png": w,
        "morph_start.png": morph_start(),
        "morph_end.png": morph_end(),
        "subject.png": subject(),
        # storyboard keyframes: one master image; the detail shot is a crop, not new detail
        "watch_detail.png": w.crop((W // 4, H // 4, 3 * W // 4, 3 * H // 4)).resize((W, H), Image.LANCZOS),
        "pavilion.png": pavilion(),
    }
    for name, im in images.items():
        im.save(out / name, optimize=True)
    # 60 Hz + 180 Hz tones, 32 kHz stereo (left/right), FLAC
    ffmpeg("-f", "lavfi", "-i", f"sine=frequency=60:duration={DUR}", "-f", "lavfi", "-i",
           f"sine=frequency=180:duration={DUR}", "-filter_complex",
           "[0:a][1:a]amerge=inputs=2,aformat=sample_rates=32000:channel_layouts=stereo",
           "-c:a", "flac", str(out / "pulse.flac"))
    # test pattern with a cyan box swinging left/right, 24 fps, 110 Hz AAC soundtrack
    vf = (f"testsrc=duration={DUR}:size={W}x{H}:rate=24,"
          "drawbox=x='(iw-160)/2+100*sin(2*PI*t/5)':y='(ih-160)/2':w=160:h=160:color=cyan@0.8:t=fill,"
          "format=yuv420p")
    ffmpeg("-f", "lavfi", "-i", vf, "-f", "lavfi", "-i", f"sine=frequency=110:duration={DUR}",
           "-c:v", "libx264", "-crf", "30", "-r", "24", "-c:a", "aac", "-b:a", "64k", "-ar", "32000",
           "-ac", "2", "-shortest", "-movflags", "+faststart", str(out / "motion_24fps.mp4"))
    for p in sorted(out.iterdir()):
        print(f"{p.name}\t{p.stat().st_size}")


if __name__ == "__main__":
    main()
