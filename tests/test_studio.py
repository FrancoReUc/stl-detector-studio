import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

import server
from studio import synth
from tests import make_gear


@pytest.fixture
def gear_stl(tmp_path, monkeypatch):
    path = tmp_path / "gear.stl"
    monkeypatch.setattr("sys.argv", ["make_gear", str(path)])
    make_gear.main()
    return path


def test_gear_normalizes_to_centred_unit_size(gear_stl, tmp_path):
    target = tmp_path / "object.stl"
    synth.normalize_stl(gear_stl, target)
    tris = synth.read_stl(target)
    low, high = tris.min(axis=(0, 1)), tris.max(axis=(0, 1))
    assert len(tris) == len(synth.read_stl(gear_stl)) == len(make_gear.gear())
    assert (high - low).max() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(low + high, 0.0, atol=1e-6)


def test_normalize_rejects_a_non_stl_file(tmp_path):
    source = tmp_path / "notes.stl"
    source.write_text("this is not a mesh")
    with pytest.raises(ValueError):
        synth.normalize_stl(source, tmp_path / "object.stl")
    assert not (tmp_path / "object.stl").exists()


def test_polygon_label_of_a_square_mask():
    mask = np.zeros((synth.SIZE, synth.SIZE), dtype=bool)
    mask[64:321, 128:385] = True
    cls, *values = synth.polygon_label(mask).split()
    points = np.array(values, dtype=float).reshape(-1, 2)
    assert cls == "0"
    np.testing.assert_allclose(points.min(axis=0), (0.2, 0.1))
    np.testing.assert_allclose(points.max(axis=0), (0.6, 0.5))


def test_polygon_label_ignores_tiny_masks():
    mask = np.zeros((synth.SIZE, synth.SIZE), dtype=bool)
    mask[10:15, 10:15] = True
    assert synth.polygon_label(mask) == ""


@pytest.mark.parametrize("value, expected", [("50", 100), ("500", 500), ("999999", 20000), ("x", 3000), (None, 3000)])
def test_clamp(value, expected):
    assert server.clamp(value, 100, 20000, 3000) == expected


def test_upload_clamps_settings_and_name(gear_stl, tmp_path, monkeypatch):
    class NoTraining:
        def __init__(self, *args, **kwargs):
            pass

        def poll(self):
            return 0

    monkeypatch.setattr(server, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(server, "running", None)
    monkeypatch.setattr(server.subprocess, "Popen", NoTraining)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        connection = HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
        connection.request("POST", "/train?name=../My%20Gear&images=1&epochs=9999", gear_stl.read_bytes(),
                           {"X-Studio": "1"})
        job = json.loads(connection.getresponse().read())["job"]
    finally:
        httpd.shutdown()
        httpd.server_close()
    status = json.loads((tmp_path / "jobs" / job / "status.json").read_text())
    assert (status["name"], status["images"], status["epochs"]) == ("my_gear", 100, 200)


def test_data_yaml_uses_relative_paths(tmp_path, monkeypatch):
    class NoRendering:
        def Pool(self, workers):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def imap_unordered(self, function, jobs):
            return [job[4] for job in jobs]

    monkeypatch.setattr(synth, "get_context", lambda method: NoRendering())
    text = synth.make_dataset(tmp_path, "gear", 100, 20, False).read_text()
    assert "train: images/train\n" in text and "val: images/val\n" in text
    assert "path:" not in text and str(tmp_path) not in text
