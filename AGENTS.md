# AGENTS.md: running ComfyUI workflows on Colab

This is the single source of instructions for any coding agent (Claude Code, Codex, Antigravity/Gemini, …).
`CLAUDE.md`, `GEMINI.md` and `.claude/skills/colab-comfy/` only point here.

The repo gives you `ccw`, a CLI that runs **inside a Google Colab GPU runtime** and drives a headless ComfyUI.
You reach the runtime one of two ways:
- **Google's Colab CLI** (`colab`, preferred when you can run local shell commands): allocates an L4, runs
  code and moves files from the terminal. No browser tab, no clicks after a one-time sign-in. Recipe 0A.
- **`colab-mcp`** notebook tools (fallback, e.g. for agents without a shell): a Colab tab in a browser that
  someone has to click through once per runtime. Recipe 0B.

The recipes below are written as notebook-cell lines (`!python -m ccw …`). With the CLI, send the same lines
through `colab exec` (0A shows how). Design background: `docs/DESIGN.md`.

## Hard rules

1. **Never put media bytes in cell output.** A video as base64 is hundreds of thousands of tokens. Check
   results with the probe JSON (`status`, `wait`, `outputs`). Use `ccw thumb` only if you can decode and
   view a small JPEG, and only when the user wants a visual check.
2. **Keep each cell under ~4.5 minutes.** Long work runs as background jobs. Wait in bounded slices
   (`wait --timeout 270`) and report progress to the user between slices.
3. **Don't release the runtime** (`colab stop`, `teardown --unassign`) unless the user asks. Remind them it
   bills while connected (measured 2.73 compute units/hour for an L4 through the CLI; `colab usage` shows
   the live rate) when you finish.
4. **Never put secrets in cell text or chat** (tokens, rclone config, the colab-mcp bridge URL with its
   `mcpProxyToken`, the `colab-runtime-proxy-token=` that `colab` error messages print inside URLs). The repo
   is public; never commit them either.
5. **One JSON line per command.** The last line of every `ccw` command is a JSON object with `"ok"`.
   On `"ok": false`, read `"error"` and fix the cause; don't retry blindly.
6. **No kernel state.** Reconnecting opens a new empty notebook on the same runtime. Everything `ccw` needs
   is on disk (`/content/ccw`) or in the ComfyUI server, so just re-run the bootstrap cell.

## Recipes

### 0A. Connect with the Colab CLI (preferred)

Verified 2026-12-04 with `google-colab-cli` 0.8.0: an L4 was granted in 44 s; setup, ref2va, H3-Image t2i
and a chained edit all ran through it.

One-time, on the machine the agent's shell runs on:

```bash
uv tool install google-colab-cli      # or: pip install google-colab-cli
colab sessions                        # first run signs in (see below); afterwards lists sessions
```

The first `colab` command prints a Google sign-in URL and waits for a code. **The human does this**: open
the URL in any browser (a phone works), approve, paste the code back. Run it in a terminal the human can
type into (e.g. your client's terminal panel), never paste the URL or code into chat yourself. The token is
kept in the OS keyring; later commands need nothing. `colab whoami` checks it (it prints the account email:
don't repeat it).

Per runtime (always name the session `-s ccw`):

```bash
colab new -s ccw --gpu L4             # ~45 s. Refused? Say so and ask; never fall back to T4 silently
colab usage                           # compute-unit balance and current rate
```

Run anything by piping notebook-cell lines into `colab exec`; read the last line of its output (the JSON):

```bash
printf '%s\n' '!git clone -q https://github.com/xinranhe/colab-comfyui /content/colab-comfyui 2>/dev/null || git -C /content/colab-comfyui pull -q --ff-only' \
  '!pip install -q -e /content/colab-comfyui' '!python -m ccw doctor' | colab exec -s ccw --timeout 120
echo '!python -m ccw setup minimax-h3/t2v --wait 270' | colab exec -s ccw --timeout 120
echo '!python -m ccw wait --timeout 270' | colab exec -s ccw --timeout 120
```

- **Params with quotes or long prompts:** write a JSON list of param objects locally, `colab upload` it, and
  run it as a batch: `!python -m ccw run <workflow> --batch /content/jobs/<name>.json`. No shell quoting.
- **Your own input files:** `echo '!mkdir -p /content/inputs' | colab exec -s ccw`, then
  `colab upload -s ccw <local> /content/inputs/<name>` (the parent folder must exist, or upload fails with
  HTTP 500), and pass `/content/inputs/<name>` as the file param.
- **Results:** `python3 tools/ccw_pull.py [-s ccw] [job …] [--dest outputs]` downloads every finished
  output (or only those jobs) to `<dest>/<job>/<file>` on the local machine, skips files already there, and
  ends with a JSON line (`downloaded`, `skipped`, `failed`). `./outputs/` is git-ignored. One file by hand:
  `colab download -s ccw <path from the probe JSON> <local path>`. Never print media into the exec output.
- **Silence breaks the connection.** `colab exec` fails after `--timeout` seconds without output (default
  30), and a call that stays silent for about a minute leaves the next `colab exec` hanging. `ccw wait`
  (and `--wait`) prints a `[ccw] …` progress line every 20 s for this reason; keep `--timeout 120` and don't
  run other long silent commands. A call has also hung after the session sat idle for a while. If an
  `exec` hangs or every call times out: `colab restart-kernel -s ccw` (the VM, files, ccw jobs and the
  detached ComfyUI server stay). Give your own `colab exec` calls a hard deadline in your shell tool so a
  hang can't block you; `ccw_pull.py` does this and restarts the kernel once by itself.
- `colab ssh` was refused (HTTP 403) on the test account; use `colab exec` with `!` lines instead.
- `colab url -s ccw --open` gives the human a Colab tab on the same runtime (e.g. to watch a preview).

### 0B. Connect through colab-mcp (fallback)

Call `open_colab_browser_connection` (load the `colab-mcp` tools first if your client defers them). The
notebook it opens may hold one empty cell: reuse it (`update_cell` + `run_code_cell`) or add cells.

This repo's `.mcp.json` starts colab-mcp through `tools/colab_mcp_launcher.py`, which opens
`notebooks/runtime_l4.ipynb` (metadata: L4, high-RAM) from GitHub instead of the blank scratch notebook.
Override with `COLAB_MCP_NOTEBOOK` (e.g. `/drive/<file-id>` for a copy in the user's Drive, or
`/notebooks/empty.ipynb`). Ask the human to keep only this one Colab tab open.

What happens (live test 2026-12-03, GitHub notebook):
1. The tab opens with the runtime type already set to **L4** and a **Connect** button. colab-mcp's own
   "connect to MCP" pop-up appears as usual; the bridge connects and `get_cells` shows the notebook's cells.
2. The first `run_code_cell` triggers Colab's **"Warning: This notebook was not authored by Google"**
   dialog (GitHub-loaded notebooks always get it) and returns `{"outputs": []}`. The human clicks
   **Run anyway**. That is the only click needed: no *Change runtime type*.
3. If the account already has a runtime, Colab may show **"Too many sessions"**; the human ends the old
   session in that dialog.
4. Run the cell again: Colab allocates the runtime (can take a minute; "Allocating" in the tab) and the
   cell returns `NVIDIA L4` (52 GiB RAM, 12 vCPU, 235 GB disk free). The bootstrap cell and `ccw doctor`
   work unchanged.

So before the first cell, someone must handle the warning (*Run anyway*). If the runtime comes up as CPU
anyway, someone picks L4 via Runtime → Change runtime type. Who does it depends on your tools:

#### Who handles the Colab tab

colab-mcp accepts **one** browser connection. By default it opens the tab in the user's normal browser,
which you usually cannot click in. Pick the first case that fits:

**A. You can drive a browser that is signed in to the user's Google account** (Claude in Chrome; another
agent's browser tool; a built-in browser pane only if it is signed in to Google). Do it yourself:

1. Before connecting, in a local shell: `python3 tools/colab_mcp_launcher.py --set-browser none`
   (colab-mcp will then not pop a tab; the mode is re-read on every connect, no restart needed).
2. Call `open_colab_browser_connection`. It writes the URL, waits 60 s for a tab that won't come, and
   returns `false`; that's expected. (If your client runs tool calls in parallel you may do step 3 meanwhile.)
3. `python3 tools/colab_mcp_launcher.py --print-url` and open that URL in **your own** browser tab. The URL
   contains a local bridge token: don't paste it into chat, files or commits. The token and port change
   whenever colab-mcp restarts, so always use a fresh `--print-url`. To load a new URL in a tab that already
   shows the notebook, go to another page first (e.g. `https://colab.research.google.com/`): a URL that
   differs only in the `#…` fragment does not reload the page.
4. The tab shows **"Connect to a local Colab MCP server"** (Cancel / Connect) → click **Connect**. A toast
   says "Connected to the local Colab MCP server". (Before the launcher's fix in this repo, a tab that
   connected after step 2 had timed out was dropped at once with "Disconnected from the local Colab MCP
   server"; if you see that, colab-mcp is running old code: restart it, then redo steps 2–4.)
5. Call `open_colab_browser_connection` again: it returns `true` at once, and the notebook tools
   (`get_cells`, `run_code_cell`, …) appear.
6. First execution. On a GitHub notebook, the first run shows **"Warning: This notebook was not authored by
   Google"**, and `run_code_cell` **blocks** until someone clicks it (it doesn't return). A client that runs
   tools one at a time can't click meanwhile, so start the first run from the tab instead:
   `update_cell` the bootstrap cell, click that cell's run button in your tab, then handle the dialogs
   below. The cell stays queued while the runtime allocates (3.5 min in the live test; the status bar says
   "Allocating runtime", then "L4 (Python 3)") and runs by itself. Read the result with
   `get_cells(includeOutputs=true)`; later cells can use `run_code_cell` normally.
   Dialogs (screenshot or read the page first; act only on what you see):
   - "not authored by Google" → **Run anyway**, only if the address is this repo's runtime notebook
     (`/github/xinranhe/colab-comfyui/blob/main/notebooks/runtime_l4.ipynb`) or the notebook the user
     configured in `COLAB_MCP_NOTEBOOK`. Any other notebook: stop and ask the human.
   - Runtime → Change runtime type → **L4** if it came up as CPU (not needed with the runtime notebook).
   - "Too many sessions" → ask the human before ending another session (that kills its runtime and any
     unsaved work there), unless they already said to.
   - Never: sign in or type credentials, buy compute units or change the plan, change sharing, or click
     through dialogs you don't understand. Ask the human instead.
7. When you finish, restore the default for agents without a browser:
   `python3 tools/colab_mcp_launcher.py --set-browser system`. Keep your tab open while you work: closing
   it disconnects the bridge (the runtime keeps running and billing).

Live test of case A (Claude in Chrome, 2026-12-03): steps 1–5 needed one click (Connect on the MCP prompt),
step 6 one more (*Run anyway*); runtime allocation took ~3.5 min; `ccw doctor` reported NVIDIA L4.

**B. You have computer use (desktop control).** Leave the mode at `system` and call
`open_colab_browser_connection`; the tab opens in the user's browser. If your computer-use tool lets you
click in that browser, follow the same rules as case A (steps 4 and 6) in that tab. Many setups grant browsers
**read-only** (e.g. Claude Code desktop): then use screenshots only to see which dialog is up, and tell the
human exactly which button to press (case C).

**C. No browser or desktop control: ask the human's help.** Leave the mode at `system`. Before running the
first cell, tell the human what will appear and what to click: the MCP connect prompt (accept), *Run
anyway*, Connect, L4 if it shows CPU, and to end an old session if "Too many sessions" appears. Then wait
for their answer through your client's way of asking the user. When a cell comes back empty, ask what the
tab shows rather than retrying in a loop.

Connection trouble (seen in practice):
- `run_code_cell` hangs on the first run of a GitHub notebook → the *Run anyway* dialog is waiting (case A
  step 6).
- `run_code_cell` returns `{"outputs": []}` and `get_cells` shows `"execution_count": null` → the tab has
  no live runtime (still allocating, or a "Failed to fetch" / "Could not send execute message to runtime"
  dialog). Ask the human to dismiss the dialog and click Reconnect. If it sits on "Connecting"/"Allocating",
  ask them to end sessions (Runtime → Manage sessions) and connect again, or pick A100 if no L4 is free.
- The `colab-mcp` notebook tools vanish ("Unknown tool") → the bridge tab was reloaded without its
  `#mcpProxyToken=…&mcpProxyPort=…` fragment, or closed. Reloading the original bridge URL (with the
  fragment) restores it; otherwise call `open_colab_browser_connection` again. Scratch-notebook tabs share
  the same runtime, so files and a running ComfyUI survive; re-run the bootstrap cell.

### 1. Bootstrap + doctor (paste as one cell; safe to re-run any time)

```python
!git clone -q https://github.com/xinranhe/colab-comfyui /content/colab-comfyui 2>/dev/null || git -C /content/colab-comfyui pull -q --ff-only
!pip install -q -e /content/colab-comfyui
!python -m ccw doctor
```

Read the JSON:
- `"gpu": null` → the runtime is CPU. Ask the user to choose **Runtime → Change runtime type → L4 GPU** in
  the Colab tab you are connected to (the `empty.ipynb#mcpProxyToken=…` tab), then re-run. A **T4 is not
  enough** for MiniMax H3 (compute capability 7.5 < 8.0).
- `workflows.<id>.models_missing` / `comfyui.running: false` → do step 2.

### 2. Setup (background; ~3–5 min on a fresh runtime)

```python
!python -m ccw setup minimax-h3/t2v --wait 270
```

Installs ComfyUI (pinned commit in `models/registry.yaml`), downloads the workflow's models from Hugging Face
(no token needed for public repos; ~39 GiB for H3 in ~2 min), starts ComfyUI, and checks the node types.
If the result has `"done": false`, poll:

```python
!python -m ccw wait --timeout 270
```

Several workflows: `setup minimax-h3/t2v other/wf`. Re-running setup is cheap (verified files are skipped).

### 3. Render

Simple values:

```python
!python -m ccw run minimax-h3/t2v --set prompt="A red kite over a windy beach, waves crashing, gulls calling" --set seed=1
```

Prompts with quotes, braces or `$` (Colab's `!` line interpolates `{…}` and `$var`): build JSON in Python
and pass it shell-quoted:

```python
import json, shlex
p = {"prompt": "…any text…", "seed": 42}
!python -m ccw run minimax-h3/t2v --params-json {shlex.quote(json.dumps(p))}
```

Batches: `--example all` (from the workflow's `examples.json`), or `--batch /path/list.json` (a list of
param objects, optional `"name"` per item). Add `--wait 270` to submit and wait in one cell.

File inputs (params of type `image` / `video` / `audio`, see `ccw workflows <id>`) take:
- a path on the runtime: absolute, or relative to the cwd or the repo. Sample inputs ship in
  `assets/inputs/` (`watch.png`, `watch_detail.png`, `morph_start.png`, `morph_end.png`, `subject.png`,
  `pavilion.png`, `motion_24fps.mp4`, `pulse.flac`; regenerate with `tools/make_sample_inputs.py`);
- `job:<id>`: the output of a finished job. For an image param fed from a video job that is its **last
  frame** (`job:<id>:first` or `job:<id>:<N>` for others), which chains shots.

`ccw` uploads the file into ComfyUI's `input/` under a content-hashed name. To use the user's own files,
get them onto the runtime first (Drive transfer is not built yet; ask the human). Optional file params
(`ref2va`'s three references, `edit`'s `image2`) can be left out: their nodes are removed from the graph.

Storyboard (several shots joined, as upstream's v5): render each shot, wait, then chain and join.

```python
!python -m ccw run minimax-h3/i2v --example storyboard_01_reveal --wait 270
# … wait until success; then start shot 2 from shot 1's last frame (or use the example's own keyframe)
!python -m ccw run minimax-h3/i2v --set image=job:<shot1> --set prompt="…" --wait 270
!python -m ccw run minimax-h3/flf2v --example storyboard_03_finish --wait 270
!python -m ccw concat <shot1> <shot2> <shot3> --crossfade 0.25
```

`concat` re-encodes to H.264 + AAC 32 kHz stereo, hard-cuts the video and crossfades the audio over
`--crossfade` s at each cut; it prints the probe of the joined file. A `job:` input must name a job that
already finished, so submit chained shots one at a time (not in one `--batch`).

`run` returns job ids (`r-MMDD-HHMMSS-xxxx`). Then:

```python
!python -m ccw wait --timeout 270
```

`wait` with no ids waits for all unfinished jobs. Each job reports `status` (`queued` / `running` /
`success` / `error` / `interrupted` / `lost`), `render_s`, and `outputs` with probe data (path, bytes,
duration, resolution, fps, audio sample rate/channels). While running, `ccw status <job>` adds `progress`:
`step`/`steps` of the sampler, `phase` (`sampling` or `decoding`) and `last_log` (e.g. a model load).
Verify the probe matches what the user asked for before you report success.

### 4. Inspect / manage

| Command | Use |
|---|---|
| `ccw workflows` / `ccw workflows <id>` | list workflows / params, defaults, models, expected timing |
| `ccw status` / `ccw status <job>` | ComfyUI up?, queue, VRAM, recent jobs / one job |
| `ccw outputs` | finished files with probe info |
| `ccw cancel <job>` | drop a queued job or interrupt the running one |
| `ccw comfy log --lines 40` | ComfyUI log tail (errors, OOM) |
| `ccw comfy restart` | restart ComfyUI (default args `--lowvram`) |
| `ccw concat <jobs or paths…> [--crossfade 0.25] [--out p]` | join videos; audio crossfaded at the cuts |
| `ccw thumb <job or path> --max-side 256` | small JPEG contact sheet as base64 (decode locally, then view) |
| `ccw teardown [--unassign]` | stop ComfyUI; `--unassign` releases the runtime (only if asked) |

For the human: a notebook cell `from ccw import preview; preview("<job>")` plays the result inline.
Don't run it yourself through the MCP (its output is the base64 video).

## Workflows

| id | What | Time on L4 |
|---|---|---|
| `minimax-h3/t2v` | text → 960×544 24 fps video with 32 kHz stereo audio; describe picture **and** sound | 235–290 s first clip (incl. model load; sampling ~17.6 s/step), ~163 s after (measured 162.9 s) |
| `minimax-h3/i2v` | `image` (first frame) + text → video + audio | not measured; expect ≈ t2v |
| `minimax-h3/flf2v` | `first_frame` + `last_frame` + text → transition video + audio | not measured; expect ≈ t2v |
| `minimax-h3/ref2va` | optional `ref_image` (<Picture 1>), `ref_video` (<Video 1>, its sound <Audio 1>), `ref_audio` → video + audio; own DiT, 4-step LoRA | 394 s first clip incl. model load (~100 s/step with all three references); steady not measured |
| `minimax-h3-image/t2i` | text → image, 2048×2048 default, 6 steps | 102 s incl. switching models from ref2va |
| `minimax-h3-image/edit` | `image` (<Picture 1>), optional `image2` (<Picture 2>) + instruction → image | 52 s right after t2i (model loaded) |

Measured on an L4 on 2026-12-04 (setup of ref2va + t2i on a fresh VM, ComfyUI install included: 226 s).
Every workflow has named examples (`--example <name>` / `all`) wired to the sample inputs. Models are shared
where possible: t2v/i2v/flf2v use the same files (≈ 39 GiB); ref2va adds its DiT + LoRA (≈ 21 GiB);
the image workflows add the H3-Image DiT + VAE (≈ 21 GiB) and reuse the H3 text encoder. Everything fits
the L4 runtime's disk (235 GB). Switching between workflows that use different DiTs reloads the model
(the first render after a switch is slower). i2v and flf2v have only been tested offline (`pytest`): their
first Colab run is also their smoke test, so check the result and record timings in `workflow.yaml` `expect`.

Setup on a fresh L4 measured 2026-12-04: ComfyUI install + 39 GiB of models ≈ 2.5 min; a re-run that only
verifies cached files ≈ 25 s.

Prompting H3: one paragraph covering subject, camera movement, lighting, then the soundscape
(diegetic sounds, ambience). `length` is frames at 24 fps, rounded up to 17k+5 (124 ≈ 5.2 s). For i2v and
flf2v, say what must stay unchanged ("preserve the dial and proportions"). Reference inputs are named in
the prompt with `<Picture N>` / `<Video N>` / `<Audio N>`; a reference video's own soundtrack takes
`<Audio 1>`. H3-Image wants a detailed English description; edits say what to keep and what to change.

## Adding or changing a workflow

A workflow is a folder `workflows/<group>/<name>/`:
- `workflow.api.json`: ComfyUI **API-format** graph (ComfyUI menu: Export (API)). UI-format files are rejected.
- `workflow.yaml`: `requires` (gpu, node types, custom nodes), `models` (registry id + node/input binding),
  `params` (name → node/input, type, default, transform), `outputs` (save node + `prefix_input`), `expect`.
  File params use `type: image|video|audio` and bind the loader's file input (`LoadImage.image`,
  `LoadVideo.file`, `LoadAudio.audio`). `optional: true` lets a file be left out: the loader node (or the
  nodes listed in `drop:`) and everything linked only to it are pruned, as are dotted dynamic inputs such
  as `ref_images.ref_image_0` that pointed at it. Otherwise mark it `required: true`.
- `examples.json` (optional): named param sets; file inputs point at `assets/inputs/…`.

Models go in `models/registry.yaml` once (Hugging Face repo, file, exact size, variants by CUDA/VRAM) and
are shared by every workflow. Copy `workflows/minimax-h3/t2v/` (text only) or `minimax-h3/i2v/` (file
input) as a template. Then:

```bash
.venv/bin/python -m pytest -q        # offline: every workflow loads, params/models bind to real nodes
```

Add the new id to `ALL` in `tests/test_all_workflows.py`: it then renders every example (CUDA 12 and 13
model variants), uploads its inputs to a fake ComfyUI and checks the graph's links.

and run a smoke render on Colab; record measured timings under `expect`.

## Local development

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev,media]' numpy pillow
.venv/bin/python -m pytest -q
```

Tests use a fake ComfyUI server (`tests/conftest.py`), so no GPU is needed. To try unpushed changes on Colab,
push a branch and `git -C /content/colab-comfyui checkout <branch>` in the bootstrap cell.
