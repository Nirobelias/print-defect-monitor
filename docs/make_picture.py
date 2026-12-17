"""Draws docs/examples.jpg: one generated picture of each defect, with what the detector found."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from monitor.synth import KINDS, sample  # noqa: E402
from monitor.watch import DefectFinder, annotate  # noqa: E402

rng, finder, row = np.random.default_rng(21), DefectFinder(), []
for kinds in [[]] + [[k] for k in KINDS]:
    img, _ = sample(rng, kinds)
    out = annotate(img, finder(img))
    bar = np.full((26, 256, 3), 255, np.uint8)
    cv2.putText(bar, kinds[0] if kinds else "good print", (4, 19), cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 30, 30), 1, cv2.LINE_AA)
    row += [np.vstack([bar, out]), np.full((282, 8, 3), 255, np.uint8)]
cv2.imwrite(str(Path(__file__).with_name("examples.jpg")), np.vstack([np.hstack(row[:5]), np.hstack(row[6:11])]), [1, 90])
