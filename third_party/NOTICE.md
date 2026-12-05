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

## MiniMax-AI/MiniMax-H3: `skills/h3-prompt-writing` (MiniMax H3 Community License)

https://github.com/MiniMax-AI/MiniMax-H3 @ 199b7d0e1fd95e7b3eafa8c15eca692534142427

Copied unmodified to `.claude/skills/h3-prompt-writing/` (`SKILL.md`, `agents/openai.yaml`,
`references/base-en.txt`, `references/ref-en.txt`), with the agreement's text as `LICENSE` and the required
`NOTICE`: "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax.
All Rights Reserved." These files are not covered by this repo's license; see that folder's `LICENSE`,
including its territorial restrictions and Acceptable Use Policy.
