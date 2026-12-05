# AGENTS.md: running ComfyUI workflows on Colab

This is the single source of instructions for any coding agent (Claude Code, Codex, Antigravity/Gemini, …).
`CLAUDE.md`, `GEMINI.md` and `.claude/skills/colab-comfy/` only point here.

The repo gives you `ccw`, a CLI that runs **inside a Google Colab GPU runtime** and drives a headless ComfyUI.
You reach the runtime from your local shell with Google's Colab CLI (`colab`): it allocates the L4, runs
commands and moves files. No browser tab and no clicks after a one-time sign-in. Two small local scripts wrap
it: `tools/ccw_remote.py` runs a `ccw` command on the runtime, `tools/ccw_pull.py` downloads results.
Design background: `docs/DESIGN.md`.

## Hard rules

1. **Never put media bytes in command output.** A video as base64 is hundreds of thousands of tokens. Check
   results with the probe JSON (`status`, `wait`, `outputs`), and fetch files with `tools/ccw_pull.py`.
   Use `ccw thumb` only if you can decode and view a small JPEG, and only when the user wants a visual check.
2. **Keep each remote call bounded.** Long work runs as background jobs on the runtime. Wait in slices
   (`wait --timeout 270`) and report progress to the user between slices.
3. **Don't release the runtime** (`colab stop`) unless the user asks, and don't create a GPU runtime
   without their go-ahead. It bills while it exists (measured 2.73 compute units/hour for an L4;
   `colab usage` shows the balance and live rate). Remind the user when you finish.
4. **Never put secrets in chat, files or commits**: the sign-in URL and code, tokens, rclone config, and the
   `colab-runtime-proxy-token=` that raw `colab` error messages print inside URLs. The repo is public.
5. **One JSON line per command.** The last line of every `ccw` command is a JSON object with `"ok"`.
   On `"ok": false`, read `"error"` and fix the cause; don't retry blindly.
6. **No kernel state.** Everything `ccw` needs is on disk (`/content/ccw`) or in the ComfyUI server, so a
   kernel restart or a new session on the same runtime loses nothing; re-run `bootstrap` if unsure.

## Recipes

Commands below run in your local shell, from the repo root. `tools/ccw_remote.py <args>` runs
`python -m ccw <args>` on the runtime: arguments travel as an argv list (no shell, no IPython `!` line),
so prompts with quotes, `{}` or `$` need no escaping; output streams back, the last line is ccw's JSON, and
the exit code is the remote one. It uses `-s NAME`, else `$CCW_SESSION`, else the only active session.

### 0. One-time sign-in (the human)

```bash
uv tool install google-colab-cli      # or: pip install google-colab-cli
colab sessions                        # first run signs in; afterwards lists sessions
```

The first `colab` command prints a Google sign-in URL and waits for a code. **The human does this**: run it
in a terminal they can type into (e.g. your client's terminal panel), they open the URL in any browser (a
phone works), approve, and paste the code back. Never put the URL or code in chat. The token is kept in the
OS keyring; later commands need nothing. `colab whoami` checks it (it prints the account email: don't repeat
it). Verified with `google-colab-cli` 0.8.0 on 2026-12-04.

### 1. Runtime + bootstrap

Ask the user before creating a GPU runtime (it bills from now on). Always name it `ccw`:

```bash
colab new -s ccw --gpu L4                # ~45 s. Refused? Say so and ask; never fall back to T4 silently
python3 tools/ccw_remote.py bootstrap    # clone/pull the repo on the runtime, pip install, ccw doctor (~20 s)
colab usage                              # compute-unit balance and current rate
```

`bootstrap --branch <b>` checks out a pushed branch instead of main (to try unpushed work: push a branch).
Read the doctor JSON:
- `"gpu": null` → the runtime is CPU. Ask the user, then `colab stop -s ccw` and `colab new -s ccw --gpu L4`.
  A **T4 is not enough** for MiniMax H3 (compute capability 7.5 < 8.0).
- `workflows.<id>.models_missing` / `comfyui.running: false` → do step 2.

### 2. Setup (background; ~3–5 min on a fresh runtime)

```bash
python3 tools/ccw_remote.py setup minimax-h3/t2v --wait 270
python3 tools/ccw_remote.py wait --timeout 270          # repeat while "done": false
```

Installs ComfyUI (pinned commit in `models/registry.yaml`), downloads the workflows' models from Hugging Face
(no token needed; ~39 GiB for H3 in ~2 min), starts ComfyUI, and checks the node types. Several workflows:
`setup minimax-h3/t2v minimax-h3-image/t2i`. Re-running setup is cheap (verified files are skipped).

### 3. Render

```bash
python3 tools/ccw_remote.py run minimax-h3/t2v --set prompt="A red kite over a windy beach, waves crashing, gulls calling" --set seed=1 --wait 270
python3 tools/ccw_remote.py wait --timeout 270          # until every job is done
```

Other ways to give params: `--params-json '{"prompt": "…"}'`, `--example <name>` / `--example all` (from the
workflow's `examples.json`), or `--batch /content/jobs/<name>.json` (a list of param objects with an
optional `"name"`; write it locally and `colab upload` it first). `--wait 270` submits and waits in one call.

File inputs (params of type `image` / `video` / `audio`, see `ccw workflows <id>`) take:
- a path on the runtime: absolute, or relative to the repo. Sample inputs ship in `assets/inputs/`
  (`watch.png`, `watch_detail.png`, `morph_start.png`, `morph_end.png`, `subject.png`, `pavilion.png`,
  `motion_24fps.mp4`, `pulse.flac`; regenerate with `tools/make_sample_inputs.py`);
- the user's own file: upload it with the Colab CLI, then pass its runtime path. Create the folder first,
  or the upload fails with HTTP 500:
  `colab exec -s ccw <<< '!mkdir -p /content/inputs'`, then `colab upload -s ccw <local> /content/inputs/<name>`,
  and pass `/content/inputs/<name>`;
- `job:<id>`: the output of a finished job. For an image param fed from a video job that is its **last
  frame** (`job:<id>:first` or `job:<id>:<N>` for others), which chains shots.

`ccw` uploads the file into ComfyUI's `input/` under a content-hashed name. Optional file params
can be left out: their nodes are removed from the graph. **List** file params take several files, each
wired to the node's next input: `ref2va`'s `ref_images` (up to 9), `ref_videos` (3) and `ref_audios` (3),
and `edit`'s `references` (15, after `image`). Give a JSON list (`--params-json`, `--batch`, examples) or a
comma-separated `--set ref_images=a.png,b.png`; an empty list is fine.

Storyboard (several shots joined, as upstream's v5): render each shot, wait, then chain and join.

```bash
python3 tools/ccw_remote.py run minimax-h3/i2v --example storyboard_01_reveal --wait 270
# … wait until success; then start shot 2 from shot 1's last frame (or use the example's own keyframe)
python3 tools/ccw_remote.py run minimax-h3/i2v --set image=job:<shot1> --set prompt="…" --wait 270
python3 tools/ccw_remote.py run minimax-h3/flf2v --example storyboard_03_finish --wait 270
python3 tools/ccw_remote.py concat <shot1> <shot2> <shot3> --crossfade 0.25
```

`concat` re-encodes to H.264 + AAC 32 kHz stereo, hard-cuts the video and crossfades the audio over
`--crossfade` s at each cut; it prints the probe of the joined file. A `job:` input must name a job that
already finished, so submit chained shots one at a time (not in one `--batch`).

`run` returns job ids (`r-MMDD-HHMMSS-xxxx`). `wait` with no ids waits for all unfinished jobs, printing a
`[ccw] …` progress line every 20 s. Each job reports `status` (`queued` / `running` / `success` / `error` /
`interrupted` / `lost`), `render_s`, and `outputs` with probe data (path, bytes, duration, resolution, fps,
audio sample rate/channels). While running, `status <job>` adds `progress`: `step`/`steps` of the sampler,
`phase` (`sampling` or `decoding`) and `last_log` (e.g. a model load). Verify the probe matches what the
user asked for before you report success.

### 4. Get the results

```bash
python3 tools/ccw_pull.py                       # every finished output not yet here → ./outputs/<job>/<file>
python3 tools/ccw_pull.py r-1204-060907-a97b    # only these jobs; --dest DIR to put them elsewhere
```

It skips files already downloaded (same size) and ends with a JSON line (`downloaded`, `skipped`,
`failed`). `./outputs/` is git-ignored. One file by hand: `colab download -s ccw <remote path> <local path>`.
For the human to watch in a browser: `colab url -s ccw --open` opens a Colab tab on the same runtime, where
`from ccw import preview; preview("<job>")` plays a result inline (don't run `preview` yourself).

### 5. Inspect / manage

| Command (`python3 tools/ccw_remote.py …`) | Use |
|---|---|
| `workflows` / `workflows <id>` | list workflows / params, defaults, models, expected timing |
| `status` / `status <job>` | ComfyUI up?, queue, VRAM, recent jobs / one job |
| `outputs` | finished files with probe info |
| `cancel <job>` | drop a queued job or interrupt the running one |
| `comfy log --lines 40` | ComfyUI log tail (errors, OOM) |
| `comfy restart` | restart ComfyUI (default args `--lowvram`) |
| `concat <jobs or paths…> [--crossfade 0.25] [--out p]` | join videos; audio crossfaded at the cuts |
| `thumb <job or path> --max-side 256` | small JPEG contact sheet as base64 (decode locally, then view) |
| `teardown` | stop ComfyUI (the runtime keeps billing) |

| Colab CLI | Use |
|---|---|
| `colab sessions` / `colab status -s ccw` | sessions on the account / hardware, idle or busy |
| `colab usage` | compute-unit balance and current rate |
| `colab restart-kernel -s ccw` | unstick a hung `colab exec` (VM, files, jobs and ComfyUI stay) |
| `colab stop -s ccw` | release the runtime (only when the user asks) |

### Web UI (for the human)

`ccw-web` is a local web app over the same pieces: start/stop/reuse the runtime, see compute units, set up a
workflow's models, fill a form built from `workflow.yaml` (text, numbers, file uploads with add/remove rows
for list inputs, examples, a finished job's output as input), watch progress, and view/download results (into `./outputs/<job>/`). It reuses the
running session `ccw` and skips bootstrap when ccw already answers. *Start* keeps asking Colab every minute while no GPU is free (*Keep trying*, on by
default; nothing bills while waiting) and notifies when the runtime is acquired. **Stop** also works while a start is
running (shown as *Cancel start*): it kills `colab new` (which retries a busy GPU pool for ~3 min), then for
60 s releases any runtime that start still created, including an unnamed `[?]` one. It only touches
runtimes that weren't on the account before the start, so one open in a Colab browser tab is safe.

```bash
uv pip install -e '.[web]'          # fastapi, uvicorn, python-multipart
ccw-web --open                      # http://127.0.0.1:8765 (localhost only); --session NAME, --port N
```

Agents can keep working while it runs: every `colab exec` for a session (tools, web UI) takes a machine-wide
lock (`~/.cache/ccw/exec-<session>.lock`), so calls queue instead of colliding. A long `wait` from one side
delays the other's next call by up to 270 s. Jobs submitted by agents show up in the UI too.

### Connection behaviour (seen in practice)

- `colab exec` fails after `--timeout` seconds without output (default 30), and a call that stays silent
  for about a minute, or one made after the session sat idle, can hang. `ccw wait` prints a line every 20 s;
  `ccw_remote.py` uses a 120 s idle timeout and a 360 s hard deadline. On a hang it restarts the kernel and
  retries read-only commands (`doctor`, `status`, `wait`, `outputs`, `workflows`, `thumb`, `bootstrap`)
  once. It does not retry `run`/`setup`/`cancel`/`concat`: check `status` before submitting again.
- `colab ssh` was refused (HTTP 403) on the test account; the scripts use `colab exec`.
- An upload into a folder that doesn't exist fails with HTTP 500: create it first.

## Workflows

| id | What | Time on L4 |
|---|---|---|
| `minimax-h3/t2v` | text → 960×544 24 fps video with 32 kHz stereo audio; describe picture **and** sound | 235–290 s first clip (incl. model load; sampling ~17.6 s/step), ~163 s after (measured 162.9 s) |
| `minimax-h3/i2v` | `image` (first frame) + text → video + audio | not measured; expect ≈ t2v |
| `minimax-h3/flf2v` | `first_frame` + `last_frame` + text → transition video + audio | not measured; expect ≈ t2v |
| `minimax-h3/ref2va` | lists, each optional: `ref_images` (≤9, <Picture N>), `ref_videos` (≤3, <Video N>; their sound is <Audio 1…>), `ref_audios` (≤3, numbered after) → video + audio; own DiT, 4-step LoRA | 394 s first clip incl. model load (~100 s/step with all three references); steady not measured |
| `minimax-h3-image/t2i` | text → image, 2048×2048 default, 6 steps | 102 s incl. switching models from ref2va |
| `minimax-h3-image/edit` | `image` (<Picture 1>) + optional `references` list (≤15, <Picture 2…>) + instruction → image | 52 s right after t2i (model loaded) |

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

For a structured H3 video prompt, use MiniMax's `h3-prompt-writing` skill, copied unmodified into
`.claude/skills/h3-prompt-writing/` (any agent can read it: `SKILL.md`, then `references/base-en.txt` or
`references/ref-en.txt`). Its modes map to the workflows: T2VA → `minimax-h3/t2v`, I2VA → `i2v`,
FL2VA → `flf2v`, Ref2VA → `ref2va` (L2VA, last frame only, has no workflow here). Pass the rewrite it
produces as the `prompt` param; keep its total duration equal to `length` / 24 s. It is under the MiniMax H3
Community License (`LICENSE` and `NOTICE` in that folder), not this repo's license.

## Adding or changing a workflow

A workflow is a folder `workflows/<group>/<name>/`:
- `workflow.api.json`: ComfyUI **API-format** graph (ComfyUI menu: Export (API)). UI-format files are rejected.
- `workflow.yaml`: `requires` (gpu, node types, custom nodes), `models` (registry id + node/input binding),
  `params` (name → node/input, type, default, transform), `outputs` (save node + `prefix_input`), `expect`.
  File params use `type: image|video|audio` and bind the loader's file input (`LoadImage.image`,
  `LoadVideo.file`, `LoadAudio.audio`). `optional: true` lets a file be left out: the loader node (or the
  nodes listed in `drop:`) and everything linked only to it are pruned, as are dotted dynamic inputs such
  as `ref_images.ref_image_0` that pointed at it. Otherwise mark it `required: true`.
  A **list** file param (`list: {max: N, start: S}`) feeds a dynamic (autogrow) input: per item, the nodes
  in `chain:` (default just `node:`) are copied, the file goes into `node.input`, and each `connect:`
  entry links `from` (a chain node, default `node`) output `output` to `to`'s input `input` with `{i}`
  = S + item index. The template nodes are removed, so an empty list leaves nothing behind. See
  `workflows/minimax-h3/ref2va/workflow.yaml` (`ref_videos` clones LoadVideo → GetVideoComponents).
- `examples.json` (optional): named param sets; file inputs point at `assets/inputs/…`.

Models go in `models/registry.yaml` once (Hugging Face repo, file, exact size, variants by CUDA/VRAM) and
are shared by every workflow. Copy `workflows/minimax-h3/t2v/` (text only) or `minimax-h3/i2v/` (file
input) as a template. Then:

```bash
.venv/bin/python -m pytest -q        # offline: every workflow loads, params/models bind to real nodes
```

Add the new id to `ALL` in `tests/test_all_workflows.py`: it then renders every example (CUDA 12 and 13
model variants), uploads its inputs to a fake ComfyUI and checks the graph's links. Then run a smoke render
on Colab and record measured timings under `expect`.

## Local development

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev,media]' numpy pillow
.venv/bin/python -m pytest -q
```

Tests use a fake ComfyUI server (`tests/conftest.py`) and a fake `colab` command, so no GPU or Colab account
is needed. To try changes on Colab, push a branch and run `python3 tools/ccw_remote.py bootstrap --branch <b>`.
