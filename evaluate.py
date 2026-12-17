"""Measure the detector on generated pictures it was not trained on. Writes docs/results.json."""
import json
from pathlib import Path

import numpy as np

from monitor.detect import iou_matrix
from monitor.synth import KINDS, sample
from monitor.watch import DefectFinder


def picture_level(finder, thrs=(.1, .2, .3, .4, .5, .6, .7), n=400):
    """Does the printer stop? One picture, one decision."""
    rng = np.random.default_rng(777001)
    top = lambda img: max([b.score for b in finder(img)], default=0)
    good = np.array([top(sample(rng, [])[0]) for _ in range(n)])
    bad = {}
    for k in KINDS:
        s = []
        while len(s) < n // 2:
            img, b = sample(rng, [k])
            if len(b):
                s.append(top(img))
        bad[k] = np.array(s)
    every = np.concatenate(list(bad.values()))
    return dict(good_prints=n, defective_prints=len(every),
                by_threshold=[dict(threshold=t, defects_caught=float((every > t).mean()), good_prints_stopped=float((good > t).mean())) for t in thrs],
                caught_by_kind_at_0_3={k: float((v > .3).mean()) for k, v in bad.items()})


def box_level(finder, n=600):
    rng = np.random.default_rng(777002)
    tp = fp = total = 0
    for _ in range(n):
        img, gt = sample(rng)
        free = set(range(len(gt))); total += len(gt)
        for b in finder(img):
            if b.score <= .3:
                continue
            m = iou_matrix(np.array([[b.x1, b.y1, b.x2, b.y2]]), gt[:, 1:])[0] if len(gt) else []
            j = max(free, key=lambda j: m[j], default=None)
            if j is not None and m[j] > .3:
                free.discard(j); tp += 1
            else:
                fp += 1
    return dict(pictures=n, defects=total, precision=tp / max(1, tp + fp), recall=tp / total, iou_needed=.3)


if __name__ == "__main__":
    f = DefectFinder(conf=.05)
    res = dict(note="Generated pictures only. Not measured on real prints.", pictures=picture_level(f), boxes_at_0_3=box_level(f))
    Path("docs").mkdir(exist_ok=True)
    Path("docs/results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
