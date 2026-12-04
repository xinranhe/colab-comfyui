import base64
import io

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from ccw.media import probe, thumbnail_b64  # noqa: E402


@pytest.fixture
def mp4(tmp_path):
    p = tmp_path / "clip.mp4"
    with av.open(str(p), "w") as c:
        v = c.add_stream("libx264", rate=24)
        v.width, v.height, v.pix_fmt = 96, 64, "yuv420p"
        a = c.add_stream("aac", rate=32000, layout="stereo")
        for i in range(24):
            frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), i * 10, np.uint8), format="rgb24")
            for pkt in v.encode(frame):
                c.mux(pkt)
        for pkt in v.encode():
            c.mux(pkt)
        samples = np.zeros((2, 1024), np.float32)
        for _ in range(32):
            af = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
            af.sample_rate = 32000
            for pkt in a.encode(af):
                c.mux(pkt)
        for pkt in a.encode():
            c.mux(pkt)
    return p


def test_probe_video(mp4):
    info = probe(mp4)
    assert info["video"]["width"] == 96 and info["video"]["fps"] == 24
    assert info["audio"]["sample_rate"] == 32000 and info["audio"]["channels"] == 2
    assert 0.9 < info["duration_s"] < 1.2


def test_thumbnail_is_small_jpeg(mp4):
    t = thumbnail_b64(mp4, max_side=64, frames=3)
    img = Image.open(io.BytesIO(base64.b64decode(t["jpeg_b64"])))
    assert img.format == "JPEG" and img.width == 3 * 64 and t["bytes"] < 20_000


def test_probe_missing(tmp_path):
    assert probe(tmp_path / "nope.mp4") == {"exists": False}
