---
name: colab-comfy
description: Run ComfyUI workflows (MiniMax H3 text/image/reference-to-video with audio, H3-Image text-to-image and edit, and others in workflows/) on a Google Colab GPU runtime through Google's Colab CLI. Use when the user wants to generate a video or image on Colab, set up or check the Colab runtime, add or port a ComfyUI workflow, or check render jobs.
---

# colab-comfy

Follow [AGENTS.md](../../../AGENTS.md) in the repo root: it is the single source of truth (hard rules,
sign-in, runtime, setup, render, results, adding workflows). Short version, all from the repo root:

1. Once: `uv tool install google-colab-cli`; the human signs in by running `colab sessions` in a terminal
   they can type into (never put the URL or code in chat).
2. With the user's go-ahead: `colab new -s ccw --gpu L4`, then `python3 tools/ccw_remote.py bootstrap`.
3. `python3 tools/ccw_remote.py setup <workflow> --wait 270`, then `… wait --timeout 270` until done.
4. `python3 tools/ccw_remote.py run <workflow> --set prompt="..." --wait 270` (file params: a runtime path,
   `assets/inputs/…`, or `job:<id>` to chain); `wait` in ≤270 s slices; check the probe JSON.
5. `python3 tools/ccw_pull.py` downloads new outputs to `./outputs/<job>/`.
6. Never print media bytes, sign-in codes or tokens; never `colab stop` unless the user asks.
7. The human may also use the local web UI (`ccw-web`, AGENTS.md "Web UI"); it shares the session and queues with you.
