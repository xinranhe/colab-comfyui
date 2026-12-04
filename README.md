# colab-comfyui

Run reusable ComfyUI workflows on a Google Colab GPU, driven by a coding agent (Claude Code, Codex,
Antigravity, …) through Google's [Colab CLI](https://github.com/googlecolab/google-colab-cli): no browser tab
or clicks after a one-time sign-in.

- `src/ccw/`: CLI that runs inside the Colab runtime: installs ComfyUI, fetches models, submits workflows,
  tracks jobs. Every command prints one JSON line.
- `workflows/`: workflow packages (API graph + `workflow.yaml` manifest + examples). MiniMax H3 video with
  32 kHz stereo audio: `minimax-h3/t2v` (~4 min per 5 s clip on an L4), `i2v`, `flf2v`, `ref2va`;
  MiniMax H3-Image: `minimax-h3-image/t2i`, `edit`. `ccw concat` joins shots into a storyboard.
- `assets/inputs/`: small synthetic sample inputs used by the examples (`tools/make_sample_inputs.py`).
- `models/registry.yaml`: shared model catalog with CUDA-dependent variants.
- `tools/ccw_remote.py`: run a `ccw` command on the runtime from your shell; `tools/ccw_pull.py`: download
  new results into `./outputs/<job>/`.
- `src/ccw_web/`: a local web UI (`ccw-web`): runtime start/stop/reuse, workflow forms with file uploads,
  live progress, results in the browser.
- [AGENTS.md](AGENTS.md): how agents use it. [docs/DESIGN.md](docs/DESIGN.md): design.

## Quick start (command line)

From a clone of this repo (the L4 bills ~2.7 compute units/hour until you stop it):

```bash
uv tool install google-colab-cli && colab sessions     # one-time Google sign-in
colab new -s ccw --gpu L4
python3 tools/ccw_remote.py bootstrap
python3 tools/ccw_remote.py setup minimax-h3/t2v --wait 270
python3 tools/ccw_remote.py run minimax-h3/t2v --example espresso --wait 270
python3 tools/ccw_remote.py wait --timeout 270          # repeat until done
python3 tools/ccw_pull.py                               # video lands in ./outputs/<job>/
colab stop -s ccw
```

## Web UI

A local web app for running the workflows without a terminal or an agent. It uses the same Colab CLI
sign-in, the same session (`ccw`) and the same runtime-side `ccw`, so it works alongside agents.

```bash
uv tool install google-colab-cli && colab sessions     # one-time Google sign-in (skip if done)
uv venv .venv && uv pip install --python .venv/bin/python -e '.[web]'
.venv/bin/ccw-web --open                                # http://127.0.0.1:8765
```

Options: `--port N`, `--session NAME` (default `ccw`), `--gpu L4|A100` (default for new runtimes),
`--outputs DIR` (default `./outputs`), `--no-notify` (no macOS notification). It listens on 127.0.0.1 only.

What's on the page:

- **Runtime bar**: hardware, ComfyUI status, queue and VRAM; your compute-unit balance and live rate.
  - *Start runtime* (L4 or A100) asks first and shows that GPU's hourly cost (measured on your account;
    a GPU that hasn't run yet says so). It reuses a running session and only installs `ccw` if needed.
  - *Keep trying* (on by default): when no GPU is free (L4s and A100s have been scarce since late
    November 2026), the start asks Colab again every minute until it gets one; nothing bills while it
    waits. The top bar shows the attempt count and the next try, and you get a notification (macOS
    notification center, or the browser's on other systems) when the runtime is acquired.
  - *Cancel start*: stops the waiting (or the ~3 min of retries inside one `colab new`) and releases
    any runtime the start still created. Runtimes that existed before (e.g. a Colab browser tab) are
    never touched.
  - *Update ccw* (pull the repo on the runtime), *Restart kernel* (unstick a hung call), *Stop runtime*.
  - Other sessions on the account, with *Use* to switch, and an activity log.
- **Workflows**: each marked *ready* or *needs setup*; *Set up models* downloads what's missing.
- **Form**, built from each `workflow.yaml`: prompt, numbers and choices under *Parameters*, and file
  inputs that take an upload from your computer, a path on the runtime, or a finished job's output (a
  video job gives its first or last frame). Inputs that accept several files (ref2va's images, videos
  and audio; edit's references) have *+ Add* / *Remove* rows. *Load an example* fills everything.
- **Jobs**: live progress (sampling step x/N, decoding), the result shown in the page and saved to
  `outputs/<job>/` (git-ignored), download links, *Cancel*, and *Use as input* to chain a result into
  the next job. Jobs started by agents appear here too.

The runtime bills until you stop it, with *Stop runtime* or `colab stop -s ccw`. Closing the web UI
doesn't stop it.

Status: tested offline (fake Colab CLI + fake ComfyUI) and end to end on an L4 (2026-12-04): a keep-trying
start that got its L4 on attempt 9 after 34 min, model setup for `minimax-h3-image/edit` (2 min 36 s),
an edit with two uploaded pictures (184 s, first run), and a second edit chained from it with *Use as
input* (~50 s), both shown in the page and saved to `outputs/`. The video workflows haven't been run
through the UI yet.

## Credits

The H3 graph and setup knowledge come from
[kuhung/minimax-h3-colab-workflow](https://github.com/kuhung/minimax-h3-colab-workflow) (MIT); see
[third_party/NOTICE.md](third_party/NOTICE.md).
