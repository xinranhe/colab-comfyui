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

Quick start from a clone of this repo (the L4 bills ~2.7 compute units/hour until you stop it):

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

Or use the web UI: `uv pip install -e '.[web]'`, then `ccw-web --open`.

Credits: the H3 graph and setup knowledge come from
[kuhung/minimax-h3-colab-workflow](https://github.com/kuhung/minimax-h3-colab-workflow) (MIT); see
[third_party/NOTICE.md](third_party/NOTICE.md).
