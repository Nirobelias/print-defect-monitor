"""Check a photo, or watch a printer through OctoPrint.

    python watch.py photo.jpg
    python watch.py --url http://octopi.local --action pause
    python watch.py --url http://octopi.local --upload part.gcode --start

The API key is read from the OCTOPRINT_KEY environment variable.
"""
import argparse
import os

import cv2

from monitor.octoprint import OctoPrint
from monitor.watch import DefectFinder, Watcher, annotate

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", nargs="?")
    ap.add_argument("--save", default="checked.jpg", help="where to write the marked photo")
    ap.add_argument("--url"); ap.add_argument("--camera", help="snapshot address, if not OctoPrint's default")
    ap.add_argument("--upload", help="G-code file to send first"); ap.add_argument("--start", action="store_true", help="print it")
    ap.add_argument("--action", choices=["pause", "cancel", "notify"], default="pause")
    ap.add_argument("--conf", type=float, default=.5, help="the paper used 0.3"); ap.add_argument("--every", type=float, default=5)
    ap.add_argument("--need", type=int, default=2); ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--empty", help="picture of the empty printer, for background removal")
    a = ap.parse_args()
    finder = DefectFinder(conf=a.conf, empty=cv2.imread(a.empty) if a.empty else None)
    if a.photo:
        img = cv2.imread(a.photo)
        if img is None:
            raise SystemExit(f"Could not open {a.photo}")
        found = finder(img)
        print("\n".join(f"defective  {b.score:.2f}  at {b.x1:.0f},{b.y1:.0f} to {b.x2:.0f},{b.y2:.0f}" for b in found) or "No defect found")
        cv2.imwrite(a.save, annotate(img, found))
    elif a.url:
        key = os.environ.get("OCTOPRINT_KEY")
        if not key:
            raise SystemExit("Set OCTOPRINT_KEY first. In OctoPrint: Settings, Application Keys.")
        p = OctoPrint(a.url, key, a.camera)
        if a.upload:
            p.upload(a.upload, a.start)
        print(f"Watching {a.url} every {a.every:g} s. Action on a defect: {a.action}. Ctrl+C to stop.")
        Watcher(p, finder, a.action, a.need, a.window).run(a.every)
    else:
        ap.print_help()
