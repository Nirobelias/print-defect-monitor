import csv
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import requests
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from fake_octoprint import make_app  # noqa: E402
from monitor.detect import Box, letterbox, nms  # noqa: E402
from monitor.octoprint import OctoPrint  # noqa: E402
from monitor.synth import KINDS, sample  # noqa: E402
from monitor.watch import DefectFinder, Watcher  # noqa: E402


@pytest.fixture
def printer():
    app = make_app()
    srv = make_server("127.0.0.1", 0, app)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield OctoPrint(f"http://127.0.0.1:{srv.port}", "test"), app.config["S"]
    srv.shutdown()


class Script:
    """A finder that returns a fixed list of scores."""

    def __init__(self, *scores):
        self.scores = list(scores)

    def __call__(self, img):
        s = self.scores.pop(0)
        return [Box(10, 10, 60, 60, s)] if s else []


def start(printer, tmp_path):
    g = tmp_path / "part.gcode"
    g.write_text("G28\n")
    printer.upload(g, start=True)


def test_upload_starts_the_print(printer, tmp_path):
    p, s = printer
    start(p, tmp_path)
    assert p.status()[0] == "Printing" and p.status()[2] == "part.gcode"


def test_wrong_key_is_refused(printer):
    with pytest.raises(requests.HTTPError):
        OctoPrint(printer[0].url, "wrong").status()


def test_camera_never_gets_the_key(printer):
    p, s = printer
    assert p.snapshot().shape[2] == 3
    assert "X-Api-Key" not in s["camera_headers"]


def test_one_bad_picture_is_not_enough(printer, tmp_path):
    p, s = printer
    start(p, tmp_path)
    w = Watcher(p, Script(0, .9, 0, 0, .8, .7), "pause", need=2, window=3, folder=tmp_path / "w")
    assert [w.check() for _ in range(6)] == ["", "", "", "", "", "pause"]
    assert s["calls"] == ["pause"]


def test_paper_rule_cancels_at_once_and_cools_down(printer, tmp_path):
    p, s = printer
    start(p, tmp_path)
    w = Watcher(p, Script(.31), "cancel", need=1, window=1, folder=tmp_path / "w")
    assert w.check() == "cancel"
    assert s["calls"] == ["cancel", "tool", "bed"]


def test_nothing_happens_when_not_printing(printer, tmp_path):
    p, s = printer
    w = Watcher(p, Script(), "cancel", folder=tmp_path / "w")
    assert w.check() == "" and s["calls"] == []


def test_log(printer, tmp_path):
    p, _ = printer
    start(p, tmp_path)
    w = Watcher(p, Script(.9), "notify", need=1, window=1, folder=tmp_path / "w")
    w.check()
    rows = list(csv.DictReader(open(w.log)))
    assert rows[0]["action"] == "notify" and float(rows[0]["score"]) == .9
    assert len(list((tmp_path / "w").glob("*.jpg"))) == 1


def test_real_model_stops_a_failing_print(printer, tmp_path):
    p, s = printer
    start(p, tmp_path)
    w = Watcher(p, DefectFinder(), "pause", need=2, window=3, folder=tmp_path / "w")
    acts = [w.check() for _ in range(5)]
    assert acts == ["", "", "", "", "pause"]     # three good pictures, then two bad ones


def test_background_removal_ignores_what_was_there_before():
    rng = np.random.default_rng(3)
    img, _ = sample(rng, ["over-extrusion"])
    assert DefectFinder(conf=.05)(img)
    assert DefectFinder(conf=.05, empty=img)(img) == []


def test_samples_are_labelled():
    rng = np.random.default_rng(0)
    assert len(sample(rng, [])[1]) == 0
    for i, k in enumerate(KINDS):
        got = [sample(rng, [k])[1] for _ in range(10)]
        assert sum(len(b) for b in got) >= 8 and all((b[:, 0] == i).all() for b in got)


def test_nms_and_letterbox():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert nms(b, np.array([.5, .9, .4]), .4) == [1, 2]
    out, s, dx, dy = letterbox(np.zeros((100, 200, 3), np.uint8), (256, 256))
    assert out.shape == (256, 256, 3) and s == pytest.approx(1.28) and dx == 0 and dy == 64
