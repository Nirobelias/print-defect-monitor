"""The loop in figure 2.2 of the paper: take a picture, look for a defect, stop the print if the score is over 0.3."""
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .detect import Detector

MODEL = Path(__file__).resolve().parent.parent / "models" / "defect.onnx"


class DefectFinder:
    """Optional background removal: pass a picture of the empty printer and unchanged areas are ignored."""

    def __init__(self, model=MODEL, conf=.5, empty=None, diff=22):
        self.net, self.empty, self.diff = Detector(model, conf, iou=.3), empty, diff

    def moved(self, img):
        d = cv2.absdiff(cv2.GaussianBlur(img, (5, 5), 0), cv2.GaussianBlur(self.empty, (5, 5), 0)).max(2)
        return cv2.dilate((d > self.diff).astype(np.uint8), np.ones((9, 9), np.uint8))

    def __call__(self, img):
        found = self.net(img)
        if self.empty is not None and self.empty.shape == img.shape:
            m = self.moved(img)
            found = [b for b in found if m[int(b.y1):int(b.y2) + 1, int(b.x1):int(b.x2) + 1].mean() > .2]
        return sorted(found, key=lambda b: -b.score)


def annotate(img, found):
    out = img.copy()
    for b in found:
        cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 0, 255), 2)
        cv2.putText(out, f"defective {b.score:.2f}", (int(b.x1), max(14, int(b.y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
    return out


class Watcher:
    """`need` of the last `window` pictures must show a defect. need=1, window=1 is the paper's rule."""

    def __init__(self, printer, finder, action="pause", need=2, window=3, folder="watch"):
        if action not in ("pause", "cancel", "notify"):
            raise ValueError(action)
        if not 1 <= need <= window:
            raise ValueError("need must be between 1 and window")
        self.printer, self.finder, self.action, self.need = printer, finder, action, need
        self.recent, self.folder, self.acted = deque(maxlen=window), Path(folder), False
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = self.folder / "log.csv"
        if not self.log.exists():
            self._row("time", "file", "percent", "score", "action")

    def _row(self, *row):
        with open(self.log, "a", newline="") as f:
            csv.writer(f).writerow(row)

    def check(self):
        """One round. Returns the action taken: '', 'pause', 'cancel' or 'notify'."""
        state, done, name = self.printer.status()
        if not state.startswith("Printing"):
            self.recent.clear(); self.acted = False
            return ""
        img = self.printer.snapshot()
        found = self.finder(img)
        self.recent.append(bool(found))
        act = ""
        if sum(self.recent) >= self.need and not self.acted:
            act, self.acted = self.action, True
            if act == "pause":
                self.printer.pause()
            elif act == "cancel":
                self.printer.cancel()
                self.printer.cool_down()
        if found:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            cv2.imwrite(str(self.folder / f"{stamp}.jpg"), annotate(img, found))
        self._row(datetime.now().isoformat(timespec="seconds"), name, "" if done is None else round(done, 1), round(found[0].score, 3) if found else 0, act)
        return act

    def run(self, every_s=5.0):
        while True:
            try:
                act = self.check()
                if act:
                    print(f"{datetime.now():%H:%M:%S}  Defect seen. Action: {act}. Pictures are in {self.folder}/", flush=True)
            except Exception as e:               # a dropped connection must not end the watch
                print(f"{datetime.now():%H:%M:%S}  {type(e).__name__}: {e}. Trying again.", flush=True)
            time.sleep(every_s)
