"use strict";
// ccw web UI: runtime controls, workflow forms built from workflow.yaml params, jobs with live progress.

const $ = (sel) => document.querySelector(sel);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "text") n.textContent = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) n.append(kid);
  return n;
};

const ui = { wfs: [], sel: null, S: null, cards: new Map(), wfSig: "" };
const FILE_TYPES = ["image", "video", "audio"];
const ACCEPT = { image: "image/*", video: "video/*", audio: "audio/*" };
const MAIN_TEXT = ["prompt"];

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let data = {};
  try { data = await r.json(); } catch (_) { /* non-JSON */ }
  if (!r.ok || data.ok === false) throw new Error(data.error || data.detail || `HTTP ${r.status}`);
  return data;
}
const post = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}),
});

function confirmBox(text, okLabel = "OK") {
  const d = $("#confirm");
  $("#confirm-text").textContent = text;
  $("#confirm-ok").textContent = okLabel;
  d.showModal();
  return new Promise((res) => d.addEventListener("close", () => res(d.returnValue === "ok"), { once: true }));
}

const ago = (t) => {
  if (!t) return "";
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 60) return `${Math.round(s)}s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(t * 1000).toLocaleDateString();
};
const dur = (s) => (s == null ? "" : s < 90 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);

// ------------------------------------------------------------------------------------------- runtime

function runtimeReady(S) {
  return S && S.runtime.exists && S.runtime.bootstrapped;
}

function renderTop(S) {
  const rt = S.runtime;
  const dot = $("#rt-dot");
  let label;
  const startOp = S.starting ? S.ops.find((o) => o.kind === "start" && o.status === "running") : null;
  if (!rt.exists && startOp) {
    dot.className = "dot mid";
    const gpu = (startOp.title.match(/Start (\w+)/) || [])[1] || "GPU";
    const next = startOp.next_try ? Math.max(0, Math.round(startOp.next_try - Date.now() / 1000)) : null;
    label = `Waiting for ${gpu} · attempt ${startOp.attempt || 1}` +
      (next != null ? ` · next try in ${next} s` : " · asking Colab…");
  } else if (!rt.exists) { dot.className = "dot off"; label = `No runtime (session '${S.session}')`; }
  else if (!rt.bootstrapped) { dot.className = "dot mid"; label = `${rt.hardware || "?"} · ${rt.bootstrapped === false ? "ccw not installed" : "checking…"}`; }
  else {
    dot.className = "dot on";
    const comfy = rt.comfyui_running ? "ComfyUI up" : "ComfyUI not running";
    const q = rt.queue ? ` · queue ${rt.queue.running || 0}+${rt.queue.pending || 0}` : "";
    const vram = rt.vram_used_gb != null ? ` · VRAM ${rt.vram_used_gb}/${rt.vram_gb ?? "?"} GB` : "";
    label = `${rt.gpu || rt.hardware} · ${comfy}${q}${vram}`;
  }
  $("#rt-label").textContent = label;
  const u = S.usage || {};
  $("#usage").textContent = u.balance != null
    ? `${u.balance.toFixed(1)} compute units · ${u.rate_per_hour != null ? u.rate_per_hour.toFixed(2) : "?"} CU/h` : "";
  $("#btn-start").disabled = rt.exists || S.busy;
  const cancelling = S.ops.some((o) => o.cancelling);
  const stop = $("#btn-stop");
  stop.textContent = S.starting && !rt.exists ? (cancelling ? "Cancelling…" : "Cancel start") : "Stop runtime";
  stop.disabled = cancelling || !(rt.exists || S.starting) || (S.busy && !S.starting);
  $("#btn-bootstrap").disabled = !rt.exists || S.busy;
  $("#btn-kernel").disabled = !rt.exists;
  $("#gpu-select").disabled = rt.exists;
  $("#keep-trying").disabled = rt.exists || S.starting;
  notifyAcquired(S);
  const b = $("#banner");
  b.textContent = S.error || "";
  b.classList.toggle("hidden", !S.error);

  const ul = $("#sessions");
  ul.replaceChildren(...(S.sessions.length ? S.sessions.map((s) => el("li", {},
    el("span", { class: s.name === S.session ? "cur" : "", text: `${s.name} · ${s.hardware || "?"}` }),
    s.name === S.session ? el("span", { class: "badge ok", text: "in use" })
      : el("button", { class: "small", text: "Use", onclick: () => post("/api/runtime/use", { session: s.name }).then(tick) }),
  )) : [el("li", { class: "muted", text: "none" })]));

  $("#ops").replaceChildren(...S.ops.map((o) => el("li", {},
    el("div", { class: "t" }, el("span", { text: o.title }),
      el("span", { class: `badge ${o.status}`, text: o.cancelling ? "cancelling" : o.status })),
    (o.status !== "done" || o === S.ops[0]) && o.log.length ? el("pre", { text: o.log.slice(-8).join("\n") }) : null,
  )));
}

// A start that got its runtime: tell the user once (macOS notification from the backend when available,
// else a browser notification), and mark the tab title until they look at it.
const notified = new Set(JSON.parse(localStorage.getItem("ccw-notified") || "[]"));
function notifyAcquired(S) {
  for (const o of S.ops) {
    if (o.kind !== "start" || !o.acquired || notified.has(o.id)) continue;
    notified.add(o.id);
    localStorage.setItem("ccw-notified", JSON.stringify([...notified].slice(-30)));
    if (Date.now() / 1000 - (o.finished || Date.now() / 1000) > 600) continue;  // old news on page load
    const msg = `${o.acquired} runtime acquired after ${o.attempt} attempt(s). It bills from now.`;
    flash(msg, "ok");
    if (!S.native_notify && "Notification" in window && Notification.permission === "granted")
      new Notification("ccw: GPU acquired", { body: msg });
    if (document.hidden) {
      document.title = "● GPU ready · ccw";
      document.addEventListener("visibilitychange", () => { document.title = "ccw · ComfyUI on Colab"; }, { once: true });
    }
  }
}

async function startRuntime() {
  const gpu = $("#gpu-select").value;
  const retry = $("#keep-trying").checked;
  const rate = (ui.S.rates || {})[gpu];
  const cost = rate ? `about ${rate.toFixed(2)} compute units/hour (measured for ${gpu} on your account)`
    : `a rate not measured yet for ${gpu} on your account; the top bar shows the live rate once it's up`;
  const wait = retry
    ? `If no ${gpu} is free, it tries again every minute until Colab grants one or you press Cancel start ` +
      "(nothing bills while waiting); you get a notification when it's acquired. "
    : "";
  const ok = await confirmBox(`Create an ${gpu} runtime? It bills from when it's granted until you stop it: ` +
    `${cost}. ${wait}An existing session is reused instead.`, `Start ${gpu}`);
  if (!ok) return;
  if (retry && !ui.S.native_notify && "Notification" in window && Notification.permission === "default")
    Notification.requestPermission();
  await act(() => post("/api/runtime/start", { gpu, retry }));
}
async function stopRuntime() {
  const S = ui.S;
  const ok = S.starting && !S.runtime.exists
    ? await confirmBox("Cancel the runtime start? If Colab grants the runtime anyway in the next minute, " +
        "it is released right away, so nothing keeps billing.", "Cancel start")
    : await confirmBox(`Stop the runtime '${S.session}'? Its files, installed models and any running job are lost; ` +
        "downloaded results in outputs/ stay.", "Stop runtime");
  if (ok) await act(() => post("/api/runtime/stop"));
}
async function act(fn) {
  try { await fn(); } catch (e) { flash(e.message, "bad"); }
  tick();
}

// ------------------------------------------------------------------------------------------- workflows

function renderWorkflowList() {
  const list = $("#wf-list");
  const groups = {};
  for (const w of ui.wfs) (groups[w.id.split("/")[0]] ||= []).push(w);
  list.replaceChildren(...Object.entries(groups).flatMap(([g, ws]) => [
    el("li", { class: "wf-group", text: g }),
    ...ws.map((w) => el("li", { class: `wf-item ${ui.sel === w.id ? "sel" : ""}`, onclick: () => selectWorkflow(w.id) },
      el("span", { text: w.id.split("/").slice(1).join("/") }),
      readyBadge(w))),
  ]));
}
function readyBadge(w) {
  if (w.ready === true) return el("span", { class: "badge ok", text: "ready" });
  if (w.ready === false) return el("span", { class: "badge warn", text: "needs setup" });
  return el("span", { class: "badge", text: "–" });
}

function currentWf() { return ui.wfs.find((w) => w.id === ui.sel); }

function selectWorkflow(id) {
  ui.sel = id;
  const w = currentWf();
  renderWorkflowList();
  $("#wf-empty").classList.add("hidden");
  $("#wf-form").classList.remove("hidden");
  $("#wf-title").textContent = w.title || w.id;
  $("#wf-id").textContent = w.id;
  $("#wf-desc").textContent = w.description || "";
  const ex = $("#wf-example");
  ex.replaceChildren(el("option", { value: "", text: w.examples.length ? "Load an example…" : "No examples" }),
    ...w.examples.map((e, i) => el("option", { value: String(i), text: e.name || `example ${i + 1}` })));
  const e = w.expect || {};
  $("#wf-expect").textContent = e.steady_s ? `~${dur(e.steady_s)} per run (first run ~${dur(e.first_run_s)})` : "";
  buildFields(w);
  updateReady();
  flash("");
}

function updateReady() {
  const w = currentWf();
  if (!w) return;
  const badge = $("#wf-ready");
  badge.replaceWith(Object.assign(readyBadge(w), { id: "wf-ready" }));
  const ready = runtimeReady(ui.S);
  $("#btn-setup").disabled = !ready || ui.S.busy || w.ready === true;
  const run = $("#btn-run");
  run.disabled = !ready || w.ready === false;
  run.title = !ready ? "Start the runtime first" : w.ready === false ? "Set up this workflow's models first" : "";
}

function buildFields(w) {
  const main = $("#wf-fields"), adv = $("#wf-adv");
  main.replaceChildren(); adv.replaceChildren();
  for (const [name, p] of Object.entries(w.params)) {
    if (FILE_TYPES.includes(p.type)) main.append(fileField(name, p));
    else if (MAIN_TEXT.includes(name)) main.append(textArea(name, p));
    else adv.append(scalarField(name, p));
  }
  $("#wf-adv-box").classList.toggle("hidden", !adv.children.length);
}

const labelFor = (name, p) => el("label", { for: `f-${name}` }, name,
  p.required ? el("span", { class: "req", text: "*" }) : null,
  p.optional ? el("span", { class: "opt", text: "optional" }) : null);

function textArea(name, p) {
  return el("div", { class: "field" }, labelFor(name, p),
    el("textarea", { id: `f-${name}`, "data-param": name, placeholder: p.help || "" }),
    p.help ? el("div", { class: "help", text: p.help }) : null);
}

function scalarField(name, p) {
  let input;
  if (p.choices) {
    input = el("select", { id: `f-${name}`, "data-param": name },
      ...p.choices.map((c) => el("option", { value: c, text: c, selected: c === p.default })));
  } else if (p.type === "bool") {
    input = el("input", { id: `f-${name}`, "data-param": name, type: "checkbox", checked: !!p.default });
  } else if (name === "seed") {
    input = el("input", { id: `f-${name}`, "data-param": name, type: "text", placeholder: "random" });
  } else {
    const num = p.type === "int" || p.type === "float";
    input = el("input", { id: `f-${name}`, "data-param": name, type: num ? "number" : "text",
      step: p.type === "float" ? "any" : p.multiple_of || 1, placeholder: p.default != null ? String(p.default) : "" });
  }
  return el("div", { class: "field" }, labelFor(name, p), input,
    p.help ? el("div", { class: "help", text: p.help }) : null);
}

// A file input: one row (single) or a list of rows with Add/Remove. Each row takes an upload, a runtime
// path / job:<id>, or a finished job's output; the submit maps uploads to "@upload:<k>".
function fileField(name, p) {
  const rows = el("div", { class: "file-rows" });
  const max = p.list ? p.list.max : 1;
  const box = el("div", { class: "file-field", "data-filefield": name, "data-type": p.type });
  const add = p.list ? el("button", { type: "button", class: "small", text: `+ Add ${p.type}`,
    onclick: () => { addFileRow(box, p); syncAdd(box, max); } }) : null;
  box.append(...[rows, add].filter(Boolean));
  addFileRow(box, p);
  const hint = p.list ? `${p.type} list, up to ${max}` : p.type;
  return el("div", { class: "field" }, labelFor(name, p), box,
    el("div", { class: "help", text: p.help ? `${hint}: ${p.help}` : hint }));
}

function addFileRow(box, p, value = "") {
  const rows = box.querySelector(".file-rows");
  const preview = el("div", { class: "preview" });
  const fileIn = el("input", { type: "file", accept: ACCEPT[p.type], "data-rowfile": "1",
    onchange: () => { textIn.value = ""; jobSel.value = ""; showPreview(preview, p.type, fileIn.files[0] && URL.createObjectURL(fileIn.files[0])); } });
  const textIn = el("input", { type: "text", "data-rowtext": "1", placeholder: "or a runtime path / job:<id>",
    oninput: () => { fileIn.value = ""; jobSel.value = ""; showPreview(preview, p.type, assetUrl(textIn.value)); } });
  const jobSel = el("select", { "data-jobsel": p.type, onchange: () => {
    fileIn.value = ""; textIn.value = jobSel.value;
    const opt = jobSel.selectedOptions[0];
    showPreview(preview, opt && opt.dataset.kind === p.type ? p.type : "image", opt && opt.dataset.url);
  } });
  fillJobSelect(jobSel, p.type);
  const remove = p.list ? el("button", { type: "button", class: "small", text: "Remove", onclick: () => {
    row.remove(); syncAdd(box, p.list.max);
  } }) : null;
  const row = el("div", { class: "file-row" },
    el("div", { class: "row" }, fileIn, jobSel, remove), el("div", { class: "row" }, textIn), preview);
  rows.append(row);
  if (value) { textIn.value = value; textIn.dispatchEvent(new Event("input")); }
  return row;
}

function syncAdd(box, max) {
  const add = box.querySelector(":scope > button");
  if (add) add.disabled = box.querySelectorAll(".file-row").length >= max;
}

function setFileValues(name, values) {
  const box = document.querySelector(`[data-filefield="${CSS.escape(name)}"]`);
  if (!box) return;
  const p = currentWf().params[name];
  box.querySelector(".file-rows").replaceChildren();
  const list = (Array.isArray(values) ? values : [values]).filter(Boolean);
  if (!list.length) addFileRow(box, p);
  for (const v of list.slice(0, p.list ? p.list.max : 1)) addFileRow(box, p, String(v));
  syncAdd(box, p.list ? p.list.max : 1);
}

function fillJobSelect(sel, type) {
  const keep = sel.value;
  const opts = [el("option", { value: "", text: "or a finished job's output…" })];
  for (const j of (ui.S ? ui.S.jobs : [])) {
    if (j.status !== "success" || !j.files || !j.files.length) continue;
    const f = j.files[0];
    const label = `${j.note || j.workflow} · ${j.job}`;
    if (f.kind === type) opts.push(el("option", { value: `job:${j.job}`, "data-url": f.url, "data-kind": f.kind, text: label }));
    if (type === "image" && f.kind === "video") {
      opts.push(el("option", { value: `job:${j.job}`, "data-url": "", "data-kind": "video", text: `${label} (last frame)` }));
      opts.push(el("option", { value: `job:${j.job}:first`, "data-url": "", "data-kind": "video", text: `${label} (first frame)` }));
    }
  }
  sel.replaceChildren(...opts);
  sel.value = keep;
}

const assetUrl = (v) => (v && v.startsWith("assets/inputs/") ? `/${v}` : null);

function showPreview(box, type, url) {
  box.replaceChildren();
  if (!url) return;
  if (type === "image") box.append(el("img", { src: url }));
  else if (type === "video") box.append(el("video", { src: url, controls: true, muted: true }));
  else box.append(el("audio", { src: url, controls: true }));
}

function loadExample() {
  const w = currentWf();
  const i = $("#wf-example").value;
  if (!w || i === "") return;
  const ex = w.examples[Number(i)];
  buildFields(w);
  for (const [k, v] of Object.entries(ex)) {
    if (k === "name") { $("#wf-note").value = v; continue; }
    if (w.params[k] && FILE_TYPES.includes(w.params[k].type)) { setFileValues(k, v); continue; }
    const input = document.querySelector(`[data-param="${CSS.escape(k)}"]`);
    if (!input) continue;
    if (input.type === "checkbox") input.checked = !!v;
    else input.value = String(v);
  }
}

async function setupWorkflow() {
  const w = currentWf();
  const ok = await confirmBox(`Download the models for ${w.id} onto the runtime (${w.models.join(", ")})? ` +
    "Shared files are reused; a fresh setup takes about 3–5 minutes.", "Set up");
  if (ok) await act(() => post("/api/setup", { workflows: [w.id] }));
}

async function submitForm(ev) {
  ev.preventDefault();
  const w = currentWf();
  const fd = new FormData();
  const params = {};
  for (const input of document.querySelectorAll("#wf-form [data-param]")) {
    const name = input.dataset.param;
    if (input.type === "checkbox") params[name] = input.checked;
    else if (input.value.trim() !== "") params[name] = input.value.trim();
  }
  let uploading = false;
  for (const box of document.querySelectorAll("#wf-form [data-filefield]")) {
    const name = box.dataset.filefield;
    const values = [];
    let k = 0;
    for (const row of box.querySelectorAll(".file-row")) {
      const f = row.querySelector("[data-rowfile]").files[0];
      const t = row.querySelector("[data-rowtext]").value.trim();
      if (f) { fd.append(`file:${name}`, f); values.push(`@upload:${k++}`); uploading = true; }
      else if (t) values.push(t);
    }
    if (values.length) params[name] = w.params[name].list ? values : values[0];
  }
  const missing = Object.entries(w.params).filter(([n, p]) => p.required && !(n in params)).map(([n]) => n);
  if (missing.length) return flash(`Missing: ${missing.join(", ")}`, "bad");
  fd.append("workflow", w.id);
  fd.append("params", JSON.stringify(params));
  fd.append("note", $("#wf-note").value);
  const btn = $("#btn-run");
  btn.disabled = true;
  flash(uploading ? "Uploading inputs and submitting…" : "Submitting…");
  try {
    const r = await api("/api/jobs", { method: "POST", body: fd });
    flash(`Submitted ${r.job}`, "ok");
  } catch (e) { flash(e.message, "bad"); }
  btn.disabled = false;
  tick();
}

function flash(text, cls = "") {
  const m = $("#form-msg");
  m.textContent = text;
  m.className = `form-msg ${cls}`;
}

// ------------------------------------------------------------------------------------------- jobs

function jobProgress(j) {
  if (j.kind === "setup") {
    const steps = j.steps ? Object.values(j.steps) : [];
    const done = steps.filter((s) => s === "done").length;
    return { pct: steps.length ? (100 * done) / steps.length : null,
      text: steps.length ? `${done}/${steps.length} setup steps` : "" };
  }
  const p = j.progress || {};
  if (j.status === "queued") return { pct: null, text: j.queue_position ? `queued, position ${j.queue_position}` : "queued" };
  if (p.step && p.steps) {
    const base = (100 * p.step) / p.steps;
    return { pct: p.phase === "decoding" ? 100 : base, text: `${p.phase || "sampling"} · step ${p.step}/${p.steps}` };
  }
  return { pct: null, text: p.phase || p.last_log || "starting" };
}

function renderJobs(S) {
  const box = $("#jobs");
  const seen = new Set();
  if (!S.jobs.length) {
    box.replaceChildren(el("div", { class: "empty", text: "No jobs yet." }));
    ui.cards.clear();
    return;
  }
  if (box.querySelector(".empty")) box.replaceChildren();
  S.jobs.forEach((j, idx) => {
    seen.add(j.job);
    let c = ui.cards.get(j.job);
    if (!c) {
      c = makeCard();
      ui.cards.set(j.job, c);
    }
    updateCard(c, j);
    if (box.children[idx] !== c.root) box.insertBefore(c.root, box.children[idx] || null);
  });
  for (const [id, c] of ui.cards) if (!seen.has(id)) { c.root.remove(); ui.cards.delete(id); }
}

function makeCard() {
  const c = {};
  c.name = el("span", { class: "name" });
  c.badge = el("span", { class: "badge" });
  c.acts = el("div", { class: "acts" });
  c.meta = el("div", { class: "meta" });
  c.prompt = el("div", { class: "prompt" });
  c.barIn = el("div");
  c.bar = el("div", { class: "bar" }, c.barIn);
  c.prog = el("div", { class: "prog" });
  c.err = el("div", { class: "err" });
  c.result = el("div", { class: "result" });
  c.links = el("div", { class: "links" });
  c.root = el("div", { class: "job" },
    el("div", { class: "top" }, c.name, el("div", { class: "acts" }, c.badge, c.acts)),
    c.meta, c.prompt, c.bar, c.prog, c.err, c.result, c.links);
  c.sig = "";
  return c;
}

function updateCard(c, j) {
  const running = !["success", "error", "interrupted", "lost", "done", "failed"].includes(j.status);
  c.name.textContent = j.kind === "setup" ? `Setup · ${(j.workflows || []).join(", ")}` : (j.note || j.workflow || j.job);
  c.badge.textContent = j.status;
  c.badge.className = `badge ${j.status}`;
  const when = running ? `running ${dur(j.elapsed_s)}` : j.render_s ? `rendered in ${dur(j.render_s)}` :
    j.elapsed_s ? `took ${dur(j.elapsed_s)}` : "";
  c.meta.textContent = `${j.job} · ${j.kind === "setup" ? "" : (j.workflow || "") + " · "}${ago(j.created)}${when ? " · " + when : ""}`;
  const pr = j.params && j.params.prompt;
  c.prompt.textContent = pr || "";
  c.prompt.classList.toggle("hidden", !pr);
  const prog = running ? jobProgress(j) : null;
  c.bar.classList.toggle("hidden", !running);
  c.prog.classList.toggle("hidden", !running);
  if (prog) {
    c.bar.classList.toggle("indet", prog.pct == null);
    c.barIn.style.width = `${prog.pct ?? 30}%`;
    c.prog.textContent = prog.text;
  }
  const err = j.error ? (typeof j.error === "string" ? j.error : JSON.stringify(j.error)) : "";
  c.err.textContent = err;
  c.err.classList.toggle("hidden", !err);
  const actsSig = `${j.kind}|${running}|${(j.files || []).length}`;
  if (c.actsSig !== actsSig) {
    c.actsSig = actsSig;
    c.acts.replaceChildren(...(j.kind === "render" && running
      ? [el("button", { class: "small", text: "Cancel", onclick: () => cancelJob(j.job) })] : []));
  }
  const files = j.files || [];
  const sig = files.map((f) => `${f.name}:${f.bytes}`).join("|");
  if (sig !== c.sig) {
    c.sig = sig;
    c.result.replaceChildren(...files.slice(0, 1).map((f) =>
      f.kind === "image" ? el("a", { href: f.url, target: "_blank" }, el("img", { src: f.url, loading: "lazy" }))
        : f.kind === "video" ? el("video", { src: f.url, controls: true, preload: "metadata" })
          : f.kind === "audio" ? el("audio", { src: f.url, controls: true }) : null));
    c.links.replaceChildren(...files.map((f) => el("a", { href: f.url, download: f.name, text: `Download ${f.name}` })),
      files.length ? el("a", { href: "#", text: "Use as input", onclick: (e) => { e.preventDefault(); useAsInput(j, files[0]); } }) : null);
  }
  if (j.status === "success" && !files.length) c.links.replaceChildren(el("span", { class: "prog", text: "downloading result…" }));
}

function useAsInput(j, f) {
  if (!currentWf() && ui.wfs.some((x) => x.id === j.workflow)) selectWorkflow(j.workflow);
  const w = currentWf();
  if (!w) return flash("Pick a workflow first", "bad");
  const fileParams = Object.entries(w.params).filter(([, p]) => FILE_TYPES.includes(p.type));
  const target = fileParams.find(([, p]) => p.type === f.kind) || fileParams.find(([, p]) => p.type === "image" && f.kind === "video");
  if (!target) return flash(`${w.id} has no ${f.kind} input`, "bad");
  const [name, p] = target;
  const box = document.querySelector(`[data-filefield="${CSS.escape(name)}"]`);
  const rows = [...box.querySelectorAll(".file-row")];
  const empty = rows.find((r) => !r.querySelector("[data-rowfile]").files[0] && !r.querySelector("[data-rowtext]").value.trim());
  let row = empty || (p.list && rows.length < p.list.max ? addFileRow(box, p) : rows[rows.length - 1]);
  const text = row.querySelector("[data-rowtext]");
  row.querySelector("[data-rowfile]").value = "";
  text.value = `job:${j.job}`;
  showPreview(row.querySelector(".preview"), f.kind === p.type ? f.kind : "video", f.url);
  syncAdd(box, p.list ? p.list.max : 1);
  flash(`${name} ← ${j.job}${f.kind !== p.type ? " (last frame)" : ""}`, "ok");
}

async function cancelJob(id) {
  if (await confirmBox(`Cancel ${id}?`, "Cancel job")) await act(() => post(`/api/jobs/${id}/cancel`));
}

// ------------------------------------------------------------------------------------------- loop

async function loadWorkflows() {
  try {
    const r = await api("/api/workflows");
    const sig = JSON.stringify(r.workflows.map((w) => [w.id, w.ready]));
    ui.wfs = r.workflows;
    if (sig !== ui.wfSig) { ui.wfSig = sig; renderWorkflowList(); updateReady(); }
  } catch (e) { /* shown via state */ }
}

async function tick() {
  try {
    const S = await api("/api/state");
    ui.S = S;
    renderTop(S);
    renderJobs(S);
    updateReady();
    for (const sel of document.querySelectorAll("[data-jobsel]")) fillJobSelect(sel, sel.dataset.jobsel);
  } catch (e) {
    $("#banner").textContent = `Web UI backend unreachable: ${e.message}`;
    $("#banner").classList.remove("hidden");
  }
}

$("#btn-start").onclick = startRuntime;
$("#keep-trying").checked = localStorage.getItem("ccw-keep-trying") !== "0";
$("#keep-trying").onchange = (e) => localStorage.setItem("ccw-keep-trying", e.target.checked ? "1" : "0");
$("#btn-stop").onclick = stopRuntime;
$("#btn-bootstrap").onclick = () => act(() => post("/api/runtime/bootstrap"));
$("#btn-kernel").onclick = () => act(() => post("/api/runtime/restart-kernel"));
$("#btn-setup").onclick = setupWorkflow;
$("#wf-example").onchange = loadExample;
$("#wf-form").onsubmit = submitForm;

loadWorkflows().then(tick);
setInterval(tick, 3000);
setInterval(loadWorkflows, 10000);
