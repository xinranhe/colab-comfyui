---
name: colab-comfy
description: Run ComfyUI workflows (MiniMax H3 text-to-video with audio, and others in workflows/) on a Google Colab GPU runtime through the colab-mcp notebook tools. Use when the user wants to generate a video or image on Colab, set up or check the Colab runtime, add or port a ComfyUI workflow, or check render jobs.
---

# colab-comfy

Follow [AGENTS.md](../../../AGENTS.md) in the repo root: it is the single source of truth (hard rules,
bootstrap cell, setup, run, wait, inspect, adding workflows). Short version:

1. `open_colab_browser_connection`, then run the bootstrap cell from AGENTS.md (clone/pull, pip install, `ccw doctor`).
2. No GPU or a T4 → ask the user to switch that Colab tab to an L4 runtime.
3. `!python -m ccw setup <workflow> --wait 270`, then `!python -m ccw wait --timeout 270` until done.
4. `!python -m ccw run <workflow> --set prompt="..."`, then `wait` in ≤270 s slices; check the probe JSON.
5. Never print media bytes or secrets into cells; never release the runtime unless asked.
