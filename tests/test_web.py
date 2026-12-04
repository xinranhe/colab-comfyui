"""Local web UI backend, end to end: HTTP API → Manager → colab_cli → fake `colab` → real ccw → fake ComfyUI."""

import io
import json
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from conftest import colab_calls  # noqa: E402

from ccw import colab_cli  # noqa: E402
from ccw_web.app import create_app  # noqa: E402
from ccw_web.manager import Manager, Op  # noqa: E402

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4"
       b"\x89\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82")


@pytest.fixture
def web(env, fake_comfy, fake_colab, tmp_path, monkeypatch):
    # bootstrap would clone GitHub: on the fake runtime, ccw is already importable, so just run doctor
    monkeypatch.setattr(colab_cli, "bootstrap_argv", lambda branch=None: ["python", "-m", "ccw", "doctor"])
    m = Manager(tmp_path / "outputs", session="ccw", poll_s=0.05, start_poller=False)
    client = TestClient(create_app(m))
    yield m, client, fake_colab
    m.close()


def state(client):
    r = client.get("/api/state")
    assert r.status_code == 200
    return r.json()


def test_reuses_running_session_and_reads_doctor(web):
    m, client, fc = web
    m.tick()
    s = state(client)
    assert s["runtime"]["exists"] and s["runtime"]["bootstrapped"] is True and s["runtime"]["hardware"] == "L4"
    assert s["usage"]["balance"] == 780.5
    op = m.start(wait=True)  # session exists → reuse, ccw answers → no bootstrap
    assert op.status == "done" and any("reusing" in ln for ln in op.log) and any("skipping" in ln for ln in op.log)
    assert not any(c.startswith("new ") for c in colab_calls(fc))


def test_start_creates_and_bootstraps_when_none(web):
    m, client, fc = web
    colab_cli.stop("ccw")
    m.refresh_sessions()
    assert not state(client)["runtime"]["exists"]
    op = m.start("L4", wait=True)
    assert op.status == "done", op.log
    assert any(c.startswith("new -s ccw --gpu L4") for c in colab_calls(fc))
    assert state(client)["runtime"]["bootstrapped"] is True


def test_start_refused_is_reported(web):
    m, client, fc = web
    colab_cli.stop("ccw")
    (fc / "refuse_new").write_text("")
    op = m.start("L4", wait=True)
    assert op.status == "failed" and "Allocation refused" in op.error


def test_start_keeps_trying_until_a_gpu_is_free(web):
    m, client, fc = web
    colab_cli.stop("ccw")
    (fc / "unavailable_new").write_text("2")
    m.retry_wait_s = 0.05
    op = m.start("L4", wait=True)
    assert op.status == "done", op.log
    assert op.attempt == 3 and op.acquired == "L4" and op.view()["acquired"] == "L4"
    assert sum("no L4 available right now" in ln for ln in op.log) == 2
    assert sum(c.startswith("new -s ccw --gpu L4") for c in colab_calls(fc)) == 3


def test_start_without_retry_fails_on_no_gpu(web):
    m, client, fc = web
    colab_cli.stop("ccw")
    (fc / "unavailable_new").write_text("1")
    op = m.start("L4", wait=True, retry=False)
    assert op.status == "failed" and "no L4 available" in op.error and op.attempt == 1


def test_stop_cancels_a_start_waiting_between_attempts(web):
    m, client, fc = web
    colab_cli.stop("ccw")
    (fc / "unavailable_new").write_text("99")
    m.retry_wait_s = 30
    start = m.start("L4")
    for _ in range(200):
        if start.next_try:
            break
        time.sleep(0.05)
    assert start.next_try, start.log
    t = time.time()
    stop = m.stop(wait=True)
    for _ in range(100):
        if start.status != "running":
            break
        time.sleep(0.05)
    assert start.status == "cancelled" and stop.status == "done", (start.log, stop.log)
    assert time.time() - t < 10 and any("no session" in ln for ln in stop.log)


def test_api_start_passes_retry(web, monkeypatch):
    m, client, _ = web
    seen = {}
    monkeypatch.setattr(m, "start", lambda gpu, retry=True: seen.update(gpu=gpu, retry=retry) or Op("start", "x"))
    assert client.post("/api/runtime/start", json={"gpu": "A100", "retry": False}).status_code == 200
    assert seen == {"gpu": "A100", "retry": False}
    client.post("/api/runtime/start", json={"gpu": "L4"})
    assert seen["retry"] is True


def test_busy_operation_conflicts(web):
    m, client, _ = web
    m.op_lock.acquire()
    try:
        r = client.post("/api/runtime/start", json={"gpu": "L4"})
        assert r.status_code == 409 and "busy" in r.json()["error"]
    finally:
        m.op_lock.release()


def test_workflows_listing_with_readiness(web):
    m, client, _ = web
    m.tick()
    wfs = {w["id"]: w for w in client.get("/api/workflows").json()["workflows"]}
    assert {"minimax-h3/t2v", "minimax-h3/ref2va", "minimax-h3-image/edit"} <= set(wfs)
    ref = wfs["minimax-h3/ref2va"]
    assert ref["params"]["ref_videos"]["type"] == "video" and ref["params"]["ref_videos"]["list"]["max"] == 3
    assert ref["examples"] and ref["ready"] is False and ref["models_missing"]


def test_submit_with_upload_progress_download(web):
    m, client, fc = web
    m.tick()
    r = client.post("/api/jobs", data={"workflow": "minimax-h3/i2v", "note": "my shot",
                                       "params": json.dumps({"prompt": "a 'kite' {x} $y", "seed": "7"})},
                    files={"file:image": ("my photo.png", io.BytesIO(PNG), "image/png")})
    assert r.status_code == 200, r.text
    job = r.json()["job"]
    uploaded = list((fc / "content" / "inputs").iterdir())
    assert len(uploaded) == 1 and uploaded[0].name.endswith("_my_photo.png")
    for _ in range(6):
        m.poll_jobs()
    j = next(j for j in state(client)["jobs"] if j["job"] == job)
    assert j["status"] == "success" and j["note"] == "my shot" and j["params"]["prompt"] == "a 'kite' {x} $y"
    assert j["files"] and j["files"][0]["kind"] == "video"
    got = client.get(j["files"][0]["url"])
    assert got.status_code == 200 and len(got.content) == 1234


def test_submit_reaches_comfy_with_exact_prompt(web, fake_comfy):
    m, client, _ = web
    m.tick()
    prompt = """Quotes "a" 'b', braces {c}, dollars $HOME, backticks `ls`"""
    r = client.post("/api/jobs", data={"workflow": "minimax-h3/t2v", "params": json.dumps({"prompt": prompt})})
    assert r.status_code == 200, r.text
    graph = list(fake_comfy.prompts.values())[-1]
    assert graph["6"]["inputs"]["prompt"] == prompt


def test_submit_errors(web):
    m, client, _ = web
    m.tick()
    r = client.post("/api/jobs", data={"workflow": "minimax-h3/t2v", "params": json.dumps({"cfg": 3})})
    assert r.status_code == 400 and "unknown param" in r.json()["error"]
    colab_cli.stop("ccw"); m.refresh_sessions()
    r = client.post("/api/jobs", data={"workflow": "minimax-h3/t2v", "params": json.dumps({"prompt": "x"})})
    assert r.status_code == 409 and "not ready" in r.json()["error"]


def test_stop_and_setup_validation(web):
    m, client, _ = web
    m.tick()
    assert client.post("/api/setup", json={"workflows": ["nope/x"]}).status_code == 400
    op = m.stop(wait=True)
    assert op.status == "done" and not state(client)["runtime"]["exists"]


def test_files_route_rejects_traversal(web):
    _, client, _ = web
    assert client.get("/files/..%2F..%2Fetc/passwd").status_code in (400, 404)
    assert client.get("/files/r-1/..%2F..%2Fsecret").status_code in (400, 404)
    assert client.get("/assets/inputs/watch.png").status_code == 200
    assert client.get("/assets/inputs/..%2F..%2Fpyproject.toml").status_code == 404


def test_index_served(web):
    _, client, _ = web
    r = client.get("/")
    assert r.status_code == 200 and "ccw" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_submit_list_input_mixes_uploads_and_paths(web, fake_comfy):
    m, client, fc = web
    m.tick()
    params = {"prompt": "<Picture 1> meets <Picture 2> and <Picture 3>",
              "ref_images": ["@upload:0", "assets/inputs/watch.png", "@upload:1"]}
    r = client.post("/api/jobs", data={"workflow": "minimax-h3/ref2va", "params": json.dumps(params)},
                    files=[("file:ref_images", ("a.png", io.BytesIO(PNG), "image/png")),
                           ("file:ref_images", ("b.png", io.BytesIO(PNG + b"x"), "image/png"))])
    assert r.status_code == 200, r.text
    g = list(fake_comfy.prompts.values())[-1]
    names = [g[g["6"]["inputs"][f"ref_images.ref_image_{i}"][0]]["inputs"]["image"] for i in range(3)]
    assert names[0].startswith("a_") or "_a" in names[0]
    assert "watch" in names[1] and ("_b" in names[2] or names[2].startswith("b_"))
    assert not any(k.startswith("ref_videos.") for k in g["6"]["inputs"])
    bad = client.post("/api/jobs", data={"workflow": "minimax-h3/ref2va",
                                         "params": json.dumps({"prompt": "x", "ref_images": ["@upload:5"]})})
    assert bad.status_code == 400 and "no uploaded file #5" in bad.json()["error"]


# ---------------------------------------------------------------- Stop while a start is still running

def _start_and_cancel(m, fc, mode, monkeypatch, released):
    import time
    colab_cli.stop("ccw"); m.refresh_sessions()
    (fc / "sessions.json").write_text(json.dumps([{"name": "?", "gpu": "L4", "id": "browser-tab-runtime"}]))
    (fc / "slow_new").write_text(mode)
    monkeypatch.setattr(m, "release_window_s", 3)
    monkeypatch.setattr(colab_cli, "release_endpoint", lambda ep: released.append(ep) or _drop(fc, ep))
    start = m.start("L4")
    for _ in range(100):  # until `colab new` is running
        if start.proc is not None:
            break
        time.sleep(0.05)
    time.sleep(0.5)
    stop = m.stop()
    for _ in range(200):
        if stop.status != "running" and start.status != "running":
            break
        time.sleep(0.05)
    return start, stop


def _drop(fc, endpoint):
    sess = [s for s in json.loads((fc / "sessions.json").read_text()) if s.get("id") != endpoint]
    (fc / "sessions.json").write_text(json.dumps(sess))


def test_stop_cancels_start_nothing_created(web, monkeypatch):
    m, client, fc = web
    released = []
    start, stop = _start_and_cancel(m, fc, "plain", monkeypatch, released)
    assert start.status == "cancelled" and stop.status == "done", (start.log, stop.log)
    assert "no runtime was created" in stop.log and released == []
    assert [a["id"] for a in colab_cli.assignments()] == ["browser-tab-runtime"]  # untouched


def test_stop_cancels_start_releases_unnamed_runtime(web, monkeypatch):
    m, client, fc = web
    released = []
    start, stop = _start_and_cancel(m, fc, "orphan", monkeypatch, released)
    assert start.status == "cancelled" and stop.status == "done", stop.log
    assert released == ["id-new-1"]  # the one the start created, not the browser tab's runtime
    assert [a["id"] for a in colab_cli.assignments()] == ["browser-tab-runtime"]


def test_stop_cancels_start_stops_named_runtime(web, monkeypatch):
    m, client, fc = web
    released = []
    start, stop = _start_and_cancel(m, fc, "named", monkeypatch, released)
    assert start.status == "cancelled" and stop.status == "done", stop.log
    assert any(ln.startswith("colab stop -s ccw") for ln in stop.log) and released == []
    assert [a["id"] for a in colab_cli.assignments()] == ["browser-tab-runtime"]


def test_state_reports_starting(web, monkeypatch):
    import time
    m, client, fc = web
    colab_cli.stop("ccw"); m.refresh_sessions()
    (fc / "slow_new").write_text("plain")
    monkeypatch.setattr(m, "release_window_s", 1)
    m.start("L4")
    time.sleep(0.5)
    s = state(client)
    assert s["starting"] and not s["runtime"]["exists"]
    r = client.post("/api/runtime/stop")
    assert r.status_code == 200 and r.json()["op"]["title"].startswith("Cancel start")
    for _ in range(100):
        if not state(client)["busy"]:
            break
        time.sleep(0.05)
    assert [o["status"] for o in state(client)["ops"][:2]] == ["done", "cancelled"]


def test_only_supported_gpus(web):
    _, client, _ = web
    for gpu in ("H100", "CPU", "T4"):
        r = client.post("/api/runtime/start", json={"gpu": gpu})
        assert r.status_code == 400 and "unsupported GPU" in r.json()["error"]
    assert ">H100<" not in client.get("/").text


def test_rates_known_and_learned(web):
    m, client, fc = web
    assert state(client)["rates"] == {"L4": 2.73}
    (fc / "sessions.json").write_text(json.dumps([{"name": "ccw", "gpu": "A100"}]))
    m.refresh_sessions()  # fake usage reports 2.73/h while a session runs
    assert state(client)["rates"]["A100"] == 2.73
    m2 = Manager(m.outputs, start_poller=False)  # saved across restarts
    assert m2.rates["A100"] == 2.73


def test_frontend_is_not_cached(web):
    _, client, _ = web
    for url in ("/", "/static/app.js"):
        assert client.get(url).headers["cache-control"] == "no-cache"
