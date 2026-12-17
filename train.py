"""Train the defect detector on generated pictures and export models/defect.onnx.

    python train.py
    python train.py --data my_photos     # mix in real photos, YOLO format, class 0 = defective

my_photos/images/*.jpg and my_photos/labels/*.txt. An image with no label file is a good print.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from monitor.detect import letterbox
from monitor.synth import SIZE, photograph, sample
from monitor.tinydet import TinyDet, detection_loss


class Stream(IterableDataset):
    """Draws `pool` pictures once, then serves them with cheap changes. Drawing them all afresh is too slow on a CPU."""

    def __init__(self, seed, data=None, pool=6000):
        self.seed, self.pool, self.files = seed, pool, sorted(Path(data, "images").glob("*.*")) if data else []

    def real(self, rng):
        f = self.files[rng.integers(len(self.files))]
        img = cv2.imread(str(f)); h, w = img.shape[:2]
        out, s, dx, dy = letterbox(img, (SIZE, SIZE))
        lab = f.parent.parent / "labels" / (f.stem + ".txt")
        r = np.loadtxt(lab, ndmin=2, dtype=np.float32) if lab.exists() and lab.stat().st_size else np.zeros((0, 5), np.float32)
        _, cx, cy, bw, bh = r.T
        b = np.stack([0 * cx, (cx - bw / 2) * w * s + dx, (cy - bh / 2) * h * s + dy, (cx + bw / 2) * w * s + dx, (cy + bh / 2) * h * s + dy], 1)
        return photograph(out.astype(np.float32), b.astype(np.float32), rng)

    def __iter__(self):
        i = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, i.id if i else 0])
        cv2.setNumThreads(1)
        ready = []
        while True:
            if self.files and rng.random() < .5:
                img, b = self.real(rng)
            elif len(ready) < self.pool and (len(ready) < 64 or rng.random() < .5):
                ready.append(sample(rng)); img, b = ready[-1]
            else:
                img, b = change(*ready[rng.integers(len(ready))], rng)
            b = b.copy(); b[:, 0] = 0                    # one class: defective
            yield torch.from_numpy(img[..., ::-1].transpose(2, 0, 1).copy()), torch.from_numpy(b)


def change(img, b, rng):
    """Mirror, flip, recolour, relight and shift by a few pixels."""
    S, b = img.shape[0], b.copy()
    if rng.random() < .5:
        img = img[:, ::-1]; b[:, [1, 3]] = S - b[:, [3, 1]]
    if rng.random() < .3:
        img = img[::-1]; b[:, [2, 4]] = S - b[:, [4, 2]]
    img = img[..., rng.permutation(3)]
    dx, dy = rng.integers(-14, 15, 2)
    img = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (S, S), borderMode=cv2.BORDER_REPLICATE)
    b[:, [1, 3]] = (b[:, [1, 3]] + dx).clip(0, S); b[:, [2, 4]] = (b[:, [2, 4]] + dy).clip(0, S)
    img = cv2.convertScaleAbs(img, alpha=float(rng.uniform(.75, 1.25)), beta=float(rng.uniform(0, 14)))
    return img, b[(b[:, 3] - b[:, 1] > 6) & (b[:, 4] - b[:, 2] > 5)]


def collate(b):
    return torch.stack([x[0] for x in b]).float() / 255, [x[1] for x in b]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=5200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--data")
    ap.add_argument("--resume", help="start from this .pt file")
    a = ap.parse_args()
    torch.manual_seed(0)
    net = TinyDet(1, 12)
    if a.resume:
        net.load_state_dict(torch.load(a.resume, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.1)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.998), use_buffers=True)
    data, t0, avg = iter(DataLoader(Stream(7, a.data), a.batch, collate_fn=collate, num_workers=1)), time.time(), np.zeros(2)
    Path("models").mkdir(exist_ok=True)
    log = open("models/loss.csv", "w"); log.write("step,objectness,box\n")
    for step in range(1, a.steps + 1):
        x, y = next(data)
        o, b, _ = detection_loss(net(x), y)
        opt.zero_grad(); (o + 2 * b).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sched.step(); ema.update_parameters(net)
        avg += [float(o.detach()), float(b.detach())]
        if step % 50 == 0:
            log.write(f"{step},{avg[0] / 50:.4f},{avg[1] / 50:.4f}\n"); log.flush()
            print(f"{step}/{a.steps}  objectness {avg[0] / 50:.3f}  box {avg[1] / 50:.3f}  {time.time() - t0:.0f}s", flush=True); avg[:] = 0
    net = ema.module.eval()
    torch.save(net.state_dict(), "models/defect.pt")
    torch.onnx.export(net, torch.zeros(1, 3, SIZE, SIZE), "models/defect.onnx", input_names=["image"], output_names=["grid"], opset_version=17, dynamo=False)
