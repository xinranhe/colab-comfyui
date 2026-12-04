# colab-comfyui

Run reusable ComfyUI workflows on a Google Colab GPU, driven by a coding agent (Claude Code, Codex,
Antigravity, …) through [colab-mcp](https://github.com/googlecolab/colab-mcp).

- `src/ccw/`: CLI that runs inside the Colab runtime: installs ComfyUI, fetches models, submits workflows,
  tracks jobs. Every command prints one JSON line.
- `workflows/`: workflow packages (API graph + `workflow.yaml` manifest + examples). MiniMax H3 video with
  32 kHz stereo audio: `minimax-h3/t2v` (~4 min per 5 s clip on an L4), `i2v`, `flf2v`, `ref2va`;
  MiniMax H3-Image: `minimax-h3-image/t2i`, `edit`. `ccw concat` joins shots into a storyboard.
- `assets/inputs/`: small synthetic sample inputs used by the examples (`tools/make_sample_inputs.py`).
- `models/registry.yaml`: shared model catalog with CUDA-dependent variants.
- Reaches the runtime through Google's [Colab CLI](https://github.com/googlecolab/google-colab-cli)
  (no browser after a one-time sign-in) or, as a fallback, [colab-mcp](https://github.com/googlecolab/colab-mcp).
- `tools/ccw_pull.py`: download new results from the runtime into `./outputs/<job>/` (Colab CLI).
- [AGENTS.md](AGENTS.md): how agents use it. [docs/DESIGN.md](docs/DESIGN.md): design.

Quick start in a Colab notebook on an **L4** runtime:

```python
!git clone -q https://github.com/xinranhe/colab-comfyui /content/colab-comfyui
!pip install -q -e /content/colab-comfyui
!python -m ccw setup minimax-h3/t2v --wait 270
!python -m ccw run minimax-h3/t2v --example espresso --wait 270
```

Credits: the H3 graph and setup knowledge come from
[kuhung/minimax-h3-colab-workflow](https://github.com/kuhung/minimax-h3-colab-workflow) (MIT); see
[third_party/NOTICE.md](third_party/NOTICE.md).
