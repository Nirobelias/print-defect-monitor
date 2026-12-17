"""A stand-in OctoPrint for tests and for trying the watcher without a printer.

    python tests/fake_octoprint.py      # then: OCTOPRINT_KEY=test python watch.py --url http://127.0.0.1:5000
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from monitor.synth import sample  # noqa: E402


def make_app(key="test", bad_after=3, kind="over-extrusion"):
    """The print looks fine for `bad_after` pictures, then shows a defect."""
    app, s = Flask(__name__), dict(state="Operational", shots=0, calls=[], file=None, camera_headers=None)
    app.config["S"] = s

    @app.before_request
    def auth():
        if request.path.startswith("/api") and request.headers.get("X-Api-Key") != key:
            abort(403)

    @app.post("/api/files/local")
    def upload():
        s["file"] = request.files["file"].filename
        if request.form.get("print") == "true":
            s["state"] = "Printing"
        return jsonify(done=True), 201

    @app.get("/api/job")
    def job():
        return jsonify(state=s["state"], progress={"completion": min(100, 4.0 * s["shots"])}, job={"file": {"name": s["file"]}})

    @app.post("/api/job")
    def command():
        c = request.json["command"]
        s["calls"].append(c)
        s["state"] = {"pause": "Paused", "cancel": "Operational", "start": "Printing"}[c]
        return "", 204

    @app.post("/api/printer/<part>")
    def printer(part):
        s["calls"].append(part)
        return "", 204

    @app.get("/webcam/")
    def webcam():
        s["camera_headers"] = dict(request.headers)
        img, _ = sample(np.random.default_rng(11), [kind] if s["shots"] >= bad_after else [])
        s["shots"] += 1
        return cv2.imencode(".jpg", img)[1].tobytes(), 200, {"Content-Type": "image/jpeg"}

    return app


if __name__ == "__main__":
    app = make_app()
    app.config["S"].update(state="Printing", file="demo.gcode")
    app.run(port=5000)
