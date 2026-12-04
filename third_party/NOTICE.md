# Third-party notices

## kuhung/minimax-h3-colab-workflow (MIT)

https://github.com/kuhung/minimax-h3-colab-workflow @ 9c77d82c546de6c0ff9c97565f273f1279b35bd3

Used here:
- `workflows/minimax-h3/{t2v,i2v,flf2v,ref2va}/workflow.api.json` — copied from
  `workflows/h3_{t2v_pdd8,i2v,flf2v,ref2va}_production.json` (UI-only `upload` keys removed).
- `workflows/minimax-h3-image/{t2i,edit}/workflow.api.json` — written from `build_comfyui_workflow` in
  `scripts/demo_h3_image.py`; image prompts from the same script and its docs.
- Example prompts and seeds in `workflows/*/examples.json`, the storyboard shots (`build_v5_notebook.py`) and
  the audio crossfade in `ccw concat`.
- `tools/make_sample_inputs.py` — the synthetic benchmark inputs of `scripts/colab_mcp_v3_orchestrator.py`.
- Model file list and exact sizes in `models/registry.yaml`, CUDA-based variant rule, 17k+5 frame alignment,
  safetensors header check, and example prompts — adapted from `notebooks/v2.0_minimax_h3_l4_production_mp4.ipynb`.

Copyright (c) kuhung. Licensed under the MIT License.
