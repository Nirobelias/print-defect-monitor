"""The few OctoPrint REST calls this project needs. https://docs.octoprint.org/en/master/api/"""
from pathlib import Path

import cv2
import numpy as np
import requests


class OctoPrint:
    def __init__(self, url, key, snapshot_url=None, timeout=10):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.snapshot_url = snapshot_url or f"{self.url}/webcam/?action=snapshot"
        self.http = requests.Session()
        self.http.headers["X-Api-Key"] = key
        self.camera = requests.Session()                 # the key is never sent to the camera address

    def _post(self, path, **body):
        r = self.http.post(self.url + path, json=body, timeout=self.timeout)
        r.raise_for_status()

    def upload(self, gcode, start=False):
        """Send a G-code file, and optionally print it."""
        with open(gcode, "rb") as f:
            r = self.http.post(f"{self.url}/api/files/local", files={"file": (Path(gcode).name, f)},
                               data={"select": str(start).lower(), "print": str(start).lower()}, timeout=120)
        r.raise_for_status()
        return r.json()

    def status(self):
        """(state text, percent done or None, file name or None)"""
        r = self.http.get(f"{self.url}/api/job", timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        return j.get("state", ""), (j.get("progress") or {}).get("completion"), ((j.get("job") or {}).get("file") or {}).get("name")

    def pause(self):
        self._post("/api/job", command="pause", action="pause")

    def cancel(self):
        self._post("/api/job", command="cancel")

    def cool_down(self):
        self._post("/api/printer/tool", command="target", targets={"tool0": 0})
        self._post("/api/printer/bed", command="target", target=0)

    def snapshot(self):
        r = self.camera.get(self.snapshot_url, timeout=self.timeout)
        r.raise_for_status()
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("The camera did not return a picture")
        return img
