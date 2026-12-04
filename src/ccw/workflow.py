"""Workflow packages: workflows/<group>/<name>/{workflow.api.json, workflow.yaml}."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from . import models, paths


class WorkflowError(ValueError):
    pass


TRANSFORMS: dict[str, Callable] = {
    # MiniMax H3 latent grid: frame counts must be 17k + 5
    "align_17k_plus_5": lambda n: max(5, int(n)) + (5 - max(5, int(n)) % 17) % 17,
}

_TYPES = {"str": str, "int": int, "float": float, "bool": lambda v: str(v).lower() in ("1", "true", "yes"),
          "image": str, "video": str, "audio": str}
FILE_TYPES = ("image", "video", "audio")


@dataclass
class Workflow:
    id: str
    dir: Path
    manifest: dict
    graph: dict = field(repr=False)

    @property
    def params(self) -> dict:
        return self.manifest.get("params") or {}

    @property
    def model_ids(self) -> list[str]:
        return [m["id"] for m in (self.manifest.get("models") or {}).values()]

    @property
    def requires(self) -> dict:
        return self.manifest.get("requires") or {}

    def describe(self) -> dict:
        return {
            "id": self.id,
            "title": self.manifest.get("title"),
            "description": (self.manifest.get("description") or "").strip(),
            "params": {k: {x: v[x] for x in ("type", "default", "required", "optional", "help", "list") if x in v}
                       for k, v in self.params.items()},
            "models": self.model_ids,
            "outputs": list((self.manifest.get("outputs") or {}).keys()),
            "expect": self.manifest.get("expect"),
        }

    # ------------------------------------------------------------------ render
    def coerce_params(self, given: dict) -> dict:
        """Validate names/types, apply defaults and transforms. Returns final values (seed resolved)."""
        unknown = sorted(set(given) - set(self.params))
        if unknown:
            raise WorkflowError(f"unknown param(s) {unknown} for {self.id}; valid: {sorted(self.params)}")
        values = {}
        for name, spec in self.params.items():
            if name in given and given[name] is not None:
                raw = given[name]
            elif "default" in spec:
                raw = spec["default"]
            elif spec.get("required"):
                raise WorkflowError(f"param {name!r} is required for {self.id}")
            else:
                continue
            if spec.get("list"):
                values[name] = self._coerce_list(name, spec, raw)
                continue
            if raw == "random" and spec.get("type") == "int":
                raw = random.randint(0, 2**31 - 1)
            try:
                val = _TYPES[spec.get("type", "str")](raw)
            except (TypeError, ValueError):
                raise WorkflowError(f"param {name!r}: cannot convert {raw!r} to {spec.get('type')}") from None
            if spec.get("multiple_of") and int(val) % int(spec["multiple_of"]):
                raise WorkflowError(f"param {name!r}={val} must be a multiple of {spec['multiple_of']}")
            if spec.get("choices") and val not in spec["choices"]:
                raise WorkflowError(f"param {name!r}={val!r} not in {spec['choices']}")
            if spec.get("transform"):
                val = TRANSFORMS[spec["transform"]](val)
            values[name] = val
        return values

    def _coerce_list(self, name: str, spec: dict, raw) -> list[str]:
        """A list param: a list, or a comma-separated string (CLI `--set refs=a.png,b.png`)."""
        items = raw if isinstance(raw, list) else [x for x in str(raw).split(",")]
        items = [str(x).strip() for x in items if str(x).strip()]
        lo = 1 if spec.get("required") else int(spec["list"].get("min", 0))
        hi = int(spec["list"]["max"])
        if not lo <= len(items) <= hi:
            raise WorkflowError(f"param {name!r} takes {lo}..{hi} items, got {len(items)}")
        return items

    def render(self, values: dict, facts: dict, output_prefix: str,
               upload: Callable[[str], str] | None = None, registry: dict | None = None) -> dict:
        """Build the API graph: bind model files for this runtime, set params, set output prefixes."""
        g = copy.deepcopy(self.graph)

        def set_input(node: str, inp: str, val, what: str):
            if node not in g:
                raise WorkflowError(f"{self.id}: {what} binds node {node!r}, which is not in the graph")
            g[node].setdefault("inputs", {})[inp] = val

        for key, m in (self.manifest.get("models") or {}).items():
            spec = models.resolve(m["id"], facts, registry)
            set_input(str(m["bind"]["node"]), m["bind"]["input"], spec["name"], f"model {key}")
        for name, val in values.items():
            spec = self.params[name]
            if spec.get("list"):
                continue  # wired below, after the scalar params
            if spec.get("type") in FILE_TYPES:
                if upload is None:
                    raise WorkflowError(f"param {name!r} is a file but no uploader was given")
                val = upload(val, spec["type"])
            for target in spec.get("targets") or [{"node": spec["node"], "input": spec["input"]}]:
                set_input(str(target["node"]), target["input"], val, f"param {name}")
        for name, spec in self.params.items():
            if spec.get("list"):
                self._wire_list(g, name, spec, values.get(name) or [], upload)
        # Optional file inputs left out: remove their loader node(s) and everything wired only to them
        dropped = [str(n) for name, spec in self.params.items() if spec.get("optional") and
                   not spec.get("list") and name not in values for n in spec.get("drop", [spec["node"]])]
        if dropped:
            prune(g, dropped)
        for out_name, o in (self.manifest.get("outputs") or {}).items():
            if o.get("prefix_input"):
                set_input(str(o["node"]), o["prefix_input"], f"{output_prefix}/{out_name}", f"output {out_name}")
        return g


    def _wire_list(self, g: dict, name: str, spec: dict, items: list[str], upload) -> None:
        """One copy of the template chain (loader + helpers, e.g. LoadVideo → GetVideoComponents) per item,
        wired into the next dynamic slot (`connect[].input` with {i} = list.start + index). The template
        nodes themselves are removed, so an empty list leaves no loader behind."""
        node, chain = str(spec["node"]), [str(n) for n in spec.get("chain") or [spec["node"]]]
        missing = [n for n in chain if n not in g]
        if missing:
            raise WorkflowError(f"{self.id}: list param {name!r} uses nodes {missing} not in the graph")
        templates = {n: copy.deepcopy(g[n]) for n in chain}
        prune(g, chain)
        if items and upload is None:
            raise WorkflowError(f"param {name!r} is a file list but no uploader was given")
        next_id = max((int(k) for k in g if str(k).isdigit()), default=0) + 1
        start = int(spec["list"].get("start", 0))
        for i, item in enumerate(items):
            ids = {}
            for n in chain:
                ids[n], next_id = str(next_id), next_id + 1
            for n in chain:
                clone = copy.deepcopy(templates[n])
                for k, v in (clone.get("inputs") or {}).items():
                    if isinstance(v, list) and len(v) == 2 and str(v[0]) in ids:
                        clone["inputs"][k] = [ids[str(v[0])], v[1]]
                g[ids[n]] = clone
            g[ids[node]].setdefault("inputs", {})[spec["input"]] = upload(item, spec["type"])
            for c in spec["connect"]:
                to = str(c["to"])
                if to not in g:
                    raise WorkflowError(f"{self.id}: list param {name!r} connects to missing node {to!r}")
                g[to]["inputs"][c["input"].format(i=start + i)] = [ids[str(c.get("from", node))], c.get("output", 0)]


def prune(g: dict, node_ids: list[str]) -> None:
    """Delete nodes, then any link to them. A dotted (dynamic, optional) input that loses its link is
    removed; a node that loses a plain input can't run, so it is deleted too (cascading)."""
    gone = [n for n in node_ids if n in g]
    while gone:
        for n in gone:
            g.pop(n, None)
        gone_set, gone = set(gone), []
        for nid, node in list(g.items()):
            for k, v in list((node.get("inputs") or {}).items()):
                if isinstance(v, list) and len(v) == 2 and str(v[0]) in gone_set:
                    if "." in k:
                        del node["inputs"][k]
                    elif nid not in gone:
                        gone.append(nid)


def load(workflow_id: str) -> Workflow:
    d = paths.workflows_dir() / workflow_id
    if not (d / "workflow.yaml").exists():
        raise WorkflowError(f"workflow {workflow_id!r} not found; available: {[w for w in list_ids()]}")
    manifest = yaml.safe_load((d / "workflow.yaml").read_text())
    graph = json.loads((d / "workflow.api.json").read_text())
    if "nodes" in graph and "links" in graph:
        raise WorkflowError(f"{d}/workflow.api.json is UI format; export it with 'Export (API)'")
    return Workflow(id=workflow_id, dir=d, manifest=manifest, graph=graph)


def list_ids() -> list[str]:
    root = paths.workflows_dir()
    return sorted(str(p.parent.relative_to(root)) for p in root.rglob("workflow.yaml"))


# ---------------------------------------------------------------- validation against a live server

def _enum_options(spec) -> list | None:
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options")
    return None


def validate(graph: dict, object_info: dict, uploaded: set[str] | frozenset = frozenset()) -> tuple[dict, list[str]]:
    """Check a graph against /object_info. Returns (cleaned graph, warnings); raises on hard errors.

    - unknown node class        -> error (missing custom node or too-old ComfyUI)
    - input the node doesn't take -> dropped with a warning (version drift)
    - missing required input    -> error
    - enum value not offered    -> error (e.g. model file not present in models/); values in `uploaded`
                                   (files just put in input/) are accepted, /object_info may predate them
    """
    g = copy.deepcopy(graph)
    errors, warnings = [], []
    for nid, node in g.items():
        ctype = node.get("class_type")
        info = object_info.get(ctype)
        if info is None:
            errors.append(f"node {nid}: class {ctype!r} is not registered (custom node missing?)")
            continue
        spec_in = info.get("input") or {}
        req, opt = spec_in.get("required") or {}, spec_in.get("optional") or {}
        hidden = spec_in.get("hidden") or {}
        inputs = node.get("inputs") or {}
        for k in list(inputs):
            # "group.name_N" keys are dynamic (autogrow) inputs, e.g. ref_images.ref_image_0 or
            # images.image_1: /object_info doesn't list them individually, so never drop them.
            if "." in k:
                continue
            if k not in req and k not in opt and k not in hidden:
                warnings.append(f"node {nid} ({ctype}): dropped input {k!r} not accepted by this ComfyUI")
                del inputs[k]
        for k, spec in req.items():
            if k not in inputs:
                errors.append(f"node {nid} ({ctype}): missing required input {k!r}")
                continue
            opts = _enum_options(spec)
            v = inputs[k]
            if opts is not None and not isinstance(v, list) and v not in opts and v not in uploaded:
                shown = opts if len(opts) <= 12 else opts[:12] + ["..."]
                errors.append(f"node {nid} ({ctype}): {k}={v!r} not available; options: {shown}")
    if errors:
        raise WorkflowError("; ".join(errors))
    return g, warnings
