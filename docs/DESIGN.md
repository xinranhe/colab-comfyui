# colab-comfyui: design

Goal: any coding agent (Claude Code, Codex, Antigravity, …) can open this repo, connect to a Colab
GPU runtime through `colab-mcp`, and run reusable ComfyUI workflows (MiniMax H3 video/image first,
other ComfyUI workflows later) with a few short, predictable notebook cells.

Status: draft, 2026-12-03. Decisions and remaining checks are listed at the end.

---

## 1. Constraints learned from the smoke test

| Fact | Consequence for the design |
|---|---|
| `colab-mcp` only gives the agent cell tools: add / update / run / get / delete cells. No file upload/download, no shell. | All runtime-side logic must be callable from one-line cells. Everything the agent needs back must be small text. |
| A single `run_code_cell` blocks until the cell ends; first H3 render took 234 s. | Long work runs as background processes on the runtime; the agent submits, then polls with bounded waits (≤ ~4.5 min per call). |
| Reconnecting opens a **new** notebook tab with an empty kernel, but on the **same** runtime (disk + ComfyUI server survived). | Keep no state in kernel globals. State lives on disk (`/content/ccw/state/…`) and in the ComfyUI server. Every command is idempotent and re-discoverable. |
| Cell output goes into the agent's context. A 1.3 MB MP4 as base64 ≈ hundreds of thousands of tokens. | Media bytes never travel through cell output. Use an out-of-band transfer channel (§6). Agents verify results via compact metadata (probe JSON), and optionally a tiny thumbnail. |
| HF download into Colab is fast (39 GiB in ~2 min, no token for `Comfy-Org/MiniMax-H3`). | Don't cache weights on Drive by default (slow FUSE, eats Drive quota). Download per fresh VM; verify size + safetensors header. |
| CUDA version decides weights (`cu130` → `int8_convrot`, `cu12x` → `fp8_scaled` + fp16 VAE). | Model registry supports variants selected by runtime facts. |
| colab-mcp opens a blank scratch notebook whose runtime type the human must pick by hand. Notebook metadata (`accelerator`, `gpuType`, `machine_shape`) is honoured when Colab connects. | `tools/colab_mcp_launcher.py` points colab-mcp at `notebooks/runtime_l4.ipynb`. Tested 2026-12-03: L4 attached with no *Change runtime type*; the only click was *Run anyway* on the "not authored by Google" warning that every GitHub-loaded notebook gets. |
| Upstream image script already has a ComfyUI backend (`MiniMaxH3ImageConditioning`, ComfyUI ≥ 0.45). | One stack (ComfyUI) for both video and image; sd.cpp stays optional. |

## 2. Architecture

```
 ┌─────────────── local machine ────────────────┐        ┌──────────── Colab runtime (L4) ─────────────┐
 │ coding agent (Claude / Codex / agy)          │  cells │  /content/colab-comfyui  (this repo, pip -e) │
 │   reads AGENTS.md + skill recipes            │ ─────► │  python -m ccw <cmd>  → one JSON line       │
 │   tools: colab-mcp (cells), shell            │ ◄───── │  background jobs, logs, state on disk       │
 │                                              │  JSON  │  ComfyUI server :8188 (headless)            │
 │ local helper: `ccw-local pull/push` (rclone) │        │  models on local NVMe                       │
 └───────────────┬──────────────────────────────┘        └──────────────┬──────────────────────────────┘
                 │        transfer channel for media/inputs (§6)        │
                 └──────────────► Drive via rclone (HF/tunnel optional) ◄─────────┘
```

Two halves:

- **Runtime side (`src/ccw/`)**: a small Python package that runs inside Colab. Stdlib + `huggingface_hub`
  + `av`. Every CLI command prints exactly one JSON object as its final line, so agents parse it the same way.
- **Agent side (`AGENTS.md`, skills, `tools/`)**: instructions with copy-paste cell recipes, plus a
  local helper for moving files.

## 3. Repo layout

```
colab-comfyui/
├── AGENTS.md                     # canonical agent guide: connect → bootstrap → run → fetch → teardown
├── CLAUDE.md                     # "@AGENTS.md" (+ Claude-only notes)
├── GEMINI.md                     # pointer to AGENTS.md for Gemini CLI / Antigravity
├── .claude/skills/colab-comfy/SKILL.md   # Claude Code skill = short trigger + recipes (links into AGENTS.md)
├── .mcp.json                     # colab-mcp server
├── pyproject.toml                # package `ccw`, entry points `ccw`, `ccw-local`
├── src/ccw/
│   ├── cli.py         # `python -m ccw <cmd>`; JSON-line output; --wait N for bounded blocking
│   ├── runtime.py     # doctor: GPU/CC/VRAM/CUDA/disk; T4 gate; install/start/stop/health ComfyUI
│   ├── models.py      # registry resolution (variants), HF fetch, size+header verify, optional Drive cache
│   ├── comfy.py       # API client: submit, history, queue, interrupt, /upload/image, object_info
│   ├── workflow.py    # load template, apply params, validate vs object_info, UI→API conversion
│   ├── jobs.py        # background runner, jobs.jsonl state, logs; status survives reconnects
│   ├── media.py       # probe (mp4/png), thumbnails, contact sheet, notebook preview
│   └── transfer.py    # pluggable backends: drive, hf, url, tunnel (see §6)
├── workflows/                    # reusable, versioned workflow packages (see §4)
│   ├── minimax-h3/        t2v/  i2v/  flf2v/  ref2va/
│   └── minimax-h3-image/  t2i/  edit/
├── assets/inputs/                # small synthetic sample inputs for the examples
├── models/registry.yaml          # shared model catalog (id → HF repo/file/size/subdir/variants)
├── notebooks/ccw_bootstrap.ipynb # thin human notebook: same commands as agents, one per cell
├── tools/                        # local-only helpers (import a UI workflow, offline validate)
├── tests/                        # offline tests: param mapping, frame alignment, registry, UI→API
└── third_party/NOTICE.md         # attribution: kuhung/minimax-h3-colab-workflow (MIT)
```

## 4. Workflow package format

Each workflow is a folder that can be copied, forked, or added without touching code:

```
workflows/minimax-h3/t2v/
├── workflow.api.json     # ComfyUI API-format graph (what /prompt accepts)
├── workflow.ui.json      # optional: UI-format graph for humans to open in the ComfyUI editor
├── workflow.yaml         # manifest: params, models, nodes, outputs, expectations
└── examples.json         # optional: sample prompts / batches
```

`workflow.yaml` (sketch):

```yaml
id: minimax-h3/t2v
title: MiniMax H3 text → video + 32 kHz stereo audio
source: kuhung/minimax-h3-colab-workflow@<sha> workflows/h3_t2v_pdd8_production.json
requires:
  gpu: {min_cc: 8.0, min_vram_gb: 22}
  comfyui: ">=0.45"
  nodes: [MiniMaxH3ImageToVideo, BasicGuider, VAEDecodeAudio, CreateVideo, SaveVideo]
  custom_nodes: []                 # [{repo: https://github.com/x/y, ref: <sha>}]
models:                            # ids from models/registry.yaml; bound into the graph below
  diffusion: {id: h3.dit,       bind: {node: "1",  input: unet_name}}
  te:        {id: h3.te,        bind: {node: "2",  input: clip_name}}
  vae_video: {id: h3.vae.video, bind: {node: "4",  input: vae_name}}
  vae_audio: {id: h3.vae.audio, bind: {node: "11", input: vae_name}}
  lora:      {id: h3.lora.turbo8, bind: {node: "10", input: lora_name}}
params:
  prompt: {node: "6",  input: prompt, type: str, required: true}
  width:  {node: "6",  input: width,  type: int, default: 960, multiple_of: 32}
  height: {node: "6",  input: height, type: int, default: 544, multiple_of: 32}
  length: {node: "6",  input: length, type: int, default: 124, transform: align_17k_plus_5}
  seed:   {node: "14", input: noise_seed, type: int, default: random}
  steps:  {node: "16", input: steps, type: int, default: 8}
  # i2v adds:  image: {node: "20", input: image, type: image}   → auto-uploaded via /upload/image
outputs:
  video: {node: "9", kind: video, prefix_input: filename_prefix}
expect: {first_run_s: 240, steady_s: 165, vram_gb: 22}
```

Rules:
- The runner only edits inputs named in `params`/`models`; everything else is the graph as authored.
- Before submit, validate against live `/object_info` (unknown inputs, missing required, enum values such
  as model filenames). Errors come back as JSON pointing at the param name, not the node id.
- `type: image|video|audio` params accept a local runtime path, a transfer URI (`drive:`, `hf:`, `https:`),
  and are uploaded into ComfyUI's `input/` automatically.

`models/registry.yaml` (sketch) — shared by all workflows, so two workflows using the same TE download it once:

```yaml
h3.dit:
  repo: Comfy-Org/MiniMax-H3
  subdir: diffusion_models
  variants:
    - when: {cuda: ">=13"}
      file: diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
      size: 20970379616
    - when: {}
      file: diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors
      size: 20958205608
```

## 5. Command surface (runtime side)

Every command: idempotent, prints one JSON line last, never prints media bytes.

| Command | Does | Blocking |
|---|---|---|
| `ccw doctor` | GPU, CC, VRAM, CUDA, torch, disk, ComfyUI up?, installed workflows/models | instant |
| `ccw setup <workflow…>` | install/upgrade ComfyUI + custom nodes, fetch models in background | returns job id |
| `ccw run <workflow> --set k=v … [--batch file.json]` | validate, upload inputs, submit; returns job ids | instant |
| `ccw wait <job…> [--timeout 270]` | wait up to timeout; returns per-job state + output probes | bounded |
| `ccw status [job]` | queue, progress (step x/N from ComfyUI websocket/log), last log lines | instant |
| `ccw outputs [--since …]` | list outputs with probe info (duration, fps, size, audio rate) | instant |
| `ccw push <path> --to drive:/… \| hf:repo/path` | copy outputs to transfer channel; returns URI | bounded |
| `ccw pull <uri> [--to path]` | fetch inputs onto the runtime | bounded |
| `ccw preview <path>` | show media in the notebook for the human (agent ignores the output) | instant |
| `ccw thumb <path> --max-kb 40` | tiny JPEG/contact sheet, base64, for agents that can view images | instant |
| `ccw import-ui <ui.json> --name x/y` | UI → API graph via live object_info; reports custom nodes + models to map | instant |
| `ccw ui-tunnel start\|stop` | optional: expose ComfyUI editor to the human | instant |
| `ccw teardown [--unassign]` | stop ComfyUI; optionally release the runtime | instant |

Agents run them as `!python -m ccw …` cells. A human uses `notebooks/ccw_bootstrap.ipynb`, which calls the same functions.

## 6. Moving files between local and runtime

Update 2026-12-04: Google's Colab CLI (`colab upload` / `colab download`, AGENTS.md 0A) moves files
directly between the agent's machine and the runtime with no browser and no extra credentials, and it also
replaces the colab-mcp tab for allocating the runtime and running commands. It is now the default path.
Drive through rclone (below) remains the plan for outputs that must outlive a runtime when the agent's
machine is not where the user wants them, and is not built yet.

Cell output can't carry media. Pluggable backends behind `ccw push/pull` (runtime) and `ccw-local push/pull` (local):

| Backend | Runtime side | Local side | Pros | Cons |
|---|---|---|---|---|
| **Google Drive** | `drive.mount` (one browser consent per VM) | Google Drive for desktop sync folder | No tokens; files visible to the human; persists | Consent click per fresh VM; local sync lag; needs Drive desktop for agent to read files |
| **HF private dataset** | `HF_TOKEN` from Colab Secrets | `HF_TOKEN` in env | Works from any machine / cloud agent; versioned; fast | Needs a write token on both sides; files leave Google |
| **Tunnel** (cloudflared) | `ccw ui-tunnel` | `curl` URL | Also gives the human the ComfyUI editor | Ephemeral public URL → needs auth token; third-party relay |
| **Inline base64** | chunked print | decode | Zero setup | Only for tiny files (≤ ~50 KB: prompts, thumbnails) |

**Decision (2026-12-03): Google Drive, with no per-runtime clicks and no browser needed.**
`drive.mount` is ruled out because it asks for consent in the browser on every fresh VM. Instead:

- **rclone with a `drive` remote**, authorized once by the user (`rclone config` on any machine that has a
  browser; scope `drive` or `drive.file`, rooted at a dedicated folder such as `MyDrive/colab-comfyui/`).
  The resulting token (with refresh token) is the only credential.
- **Runtime side**: `ccw` installs rclone and writes the config from a Colab Secret (`RCLONE_CONF`, the
  whole `rclone.conf` text). `ccw push/pull` = `rclone copy` with checksums. No FUSE, no mount.
- **Local side**: the same rclone remote; `ccw-local pull drive:outputs/<job>` lands files in `./outputs/`.
  Works without Google Drive for desktop and from headless or cloud machines.
- Folder convention on Drive: `colab-comfyui/{inputs,outputs/<workflow>/<date>_<job>,cache}`.
- HF dataset and tunnel remain optional backends; inline base64 only for thumbnails/configs.

**To verify on the next runtime:** whether `google.colab.userdata.get()` asks for a one-time "grant
notebook access" click in the scratch notebook that `colab-mcp` opens (a new notebook on every connect).
If it does, the fallback is: the agent writes the credential file into the runtime from a local file in
a cell that it deletes right after running, so nothing is printed or left in the notebook. That exposes
the token to the agent's context, so it stays opt-in.

## 7. How the code reaches the runtime

`ccw bootstrap` cell (the only cell an agent ever pastes verbatim):

```python
!git clone -q https://github.com/xinranhe/colab-comfyui /content/colab-comfyui 2>/dev/null || git -C /content/colab-comfyui pull -q
!pip install -q -e /content/colab-comfyui && python -m ccw doctor
```

**Decision: public GitHub repo** (`xinranhe/colab-comfyui`). Plain anonymous clone, no GitHub token on the
runtime. A ref can be pinned with `git checkout <branch|sha>`. To test uncommitted local changes, the agent
pushes a branch and checks it out on the runtime, or uses `ccw-local sync` (tar → Drive → runtime).

Because the repo is public, it must never contain credentials, Drive folder IDs, personal paths, or
generated outputs. `.gitignore` covers `outputs/`, `*.conf`, `.env*`; rclone config lives only in Colab
Secrets / the user's local rclone config. Upstream material copied in (workflows, prompts) keeps its MIT
attribution in `third_party/NOTICE.md`.

## 8. Agent playbook (lives in AGENTS.md)

1. `open_colab_browser_connection`; run `doctor`. If no GPU / T4 → ask the human to switch to L4; stop.
2. `setup <workflow>`; poll `status` until models + nodes ready.
3. `run` → `wait --timeout 270` in a loop; report progress to the user between waits.
4. Check results through the probe JSON (resolution, frames, duration, audio). Optionally `thumb`.
5. `push` to the transfer channel when the user wants files locally; `ccw-local pull`.
6. Never auto-release the runtime unless asked; always remind the user it is billing (~1.9 CU/h on L4).
7. Never print secrets, never print media bytes, keep each cell under ~4.5 min.

Cross-agent: AGENTS.md is the single source of truth. CLAUDE.md / GEMINI.md and the Claude skill are thin
pointers so instructions don't drift.

## 9. Porting other ComfyUI workflows

1. Human (or agent) gets the workflow JSON (UI export, Civitai/OpenArt download, or "Export (API)").
2. `ccw import-ui` on a running runtime converts UI → API using live `/object_info` (widget order), lists
   unknown node types (→ custom node repos, resolved via ComfyUI-Manager's registry) and model filenames
   (→ registry entries to add).
3. Agent writes `workflow.yaml`: picks the exposed params, binds models, records custom node commits.
4. `ccw run` a smoke case; record `expect` timings. Commit the folder.

## 10. Phases

1. **Core + H3 T2V**: `ccw` package (doctor, setup, run, wait, status, outputs), registry, `minimax-h3/t2v`,
   AGENTS.md + skill. Done when a fresh agent session reproduces today's smoke test from AGENTS.md alone.
2. **More H3 + transfer**: i2v / flf2v / ref2va / image t2i / image edit, file inputs (paths, `job:` chaining),
   `ccw concat` — ported and tested offline 2026-12-03, not yet run on Colab. Still to do: Drive + HF
   transfer backends, `ccw-local`.
3. **Generic workflows**: `import-ui`, custom nodes, tunnel UI, batch files, offline tests in CI.

## 11. Decisions and open items

Decided 2026-12-03:
1. Transfer: Google Drive through rclone with a stored OAuth token; no browser clicks per runtime (§6).
2. Code delivery: public GitHub repo, anonymous clone; the only runtime secret is `RCLONE_CONF` (§6, §7).
3. H3-Image: ComfyUI backend only (`MiniMaxH3ImageConditioning`); no sd.cpp.

Still to verify on a live runtime:
- Whether Colab Secrets need a per-notebook grant click in the `colab-mcp` scratch notebook.
- That `MiniMaxH3ImageConditioning` is registered in current ComfyUI and that 2048² fits on an L4.
