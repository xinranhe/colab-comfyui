---
name: colab-comfy
description: Run ComfyUI workflows (MiniMax H3 text/image/reference-to-video with audio, H3-Image text-to-image and edit, and others in workflows/) on a Google Colab GPU runtime through the colab-mcp notebook tools. Use when the user wants to generate a video or image on Colab, set up or check the Colab runtime, add or port a ComfyUI workflow, or check render jobs.
---

# colab-comfy

Follow [AGENTS.md](../../../AGENTS.md) in the repo root: it is the single source of truth (hard rules,
connecting, bootstrap, setup, run, wait, inspect, adding workflows). Short version:

1. Connect.
   - Preferred when you have a shell: Google's Colab CLI (AGENTS.md 0A): `colab new -s ccw --gpu L4`, then
     pipe the same `!python -m ccw …` lines into `colab exec -s ccw --timeout 120`; `colab upload/download`
     for files; `python3 tools/ccw_pull.py` fetches all new outputs. The human signs in once (`colab sessions`); no tab, no clicks afterwards.
   - Otherwise colab-mcp (AGENTS.md 0B), getting the Colab tab past its dialogs:
     - You can drive a browser signed in to the user's Google account (e.g. Claude in Chrome):
       `python3 tools/colab_mcp_launcher.py --set-browser none`, call `open_colab_browser_connection`, open
       the URL from `--print-url` in your own tab, accept the MCP connect prompt, click *Run anyway* only on
       this repo's runtime notebook, Connect / pick L4 if needed. Ask the human before ending other sessions.
       Restore `--set-browser system` when done.
     - Computer use: same clicks if it can click in the browser; if browsers are read-only, screenshot to
       see the dialog and tell the human which button to press.
     - Neither: ask the human to accept the prompts, click *Run anyway* and Connect, and pick L4 if needed.
2. Run the bootstrap cell from AGENTS.md (clone/pull, pip install, `ccw doctor`).
3. `!python -m ccw setup <workflow> --wait 270`, then `!python -m ccw wait --timeout 270` until done.
4. `!python -m ccw run <workflow> --set prompt="..."` (file params: a runtime path, `assets/inputs/…`, or
   `job:<id>` to chain), then `wait` in ≤270 s slices; check the probe JSON. `ccw concat` joins shots.
5. Never print media bytes, bridge URLs or secrets into cells or chat; never release the runtime unless asked.
