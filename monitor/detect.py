"""Run an exported detector with ONNX Runtime. PyTorch is not needed here."""
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

STRIDE = 8


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls: int = 0


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def nms(xyxy, score, thr):
    order, keep = np.argsort(-score), []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        if not len(rest):
            break
        order = rest[iou_matrix(xyxy[i:i + 1], xyxy[rest])[0] <= thr]
    return keep


def decode(out, conf=.4, iou=.4):
    """One network output (5 + nc, h, w) -> list of Box in network pixels."""
    sig = lambda z: 1 / (1 + np.exp(-z))
    obj = sig(out[0])
    gy, gx = np.nonzero(obj > conf)
    if not len(gx):
        return []
    d = np.exp(np.clip(out[1:5, gy, gx], -6, 6)) * STRIDE
    cx, cy = (gx + .5) * STRIDE, (gy + .5) * STRIDE
    xyxy = np.stack([cx - d[0], cy - d[1], cx + d[2], cy + d[3]], 1)
    score, cls = obj[gy, gx], np.zeros(len(gx), int)
    if out.shape[0] > 5:
        z = out[5:, gy, gx]
        z = np.exp(z - z.max(0)); z /= z.sum(0)
        cls = z.argmax(0)
        score = score * z.max(0)
    return [Box(*xyxy[i].tolist(), float(score[i]), int(cls[i])) for i in nms(xyxy, score, iou)]


def letterbox(img, size, fill=114):
    """Resize without distortion into (width, height). Returns image, scale, dx, dy."""
    W, H = size
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    dx, dy = (W - nw) // 2, (H - nh) // 2
    out = np.full((H, W, 3), fill, np.uint8)
    out[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out, s, dx, dy


class Detector:
    def __init__(self, path, conf=.4, iou=.4):
        opt = ort.SessionOptions()
        opt.log_severity_level = 3
        self.net = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0]
        self.H, self.W = self.input.shape[2:]
        self.conf, self.iou = conf, iou

    def __call__(self, bgr):
        img, s, dx, dy = letterbox(bgr, (self.W, self.H))
        x = img[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        h, w = bgr.shape[:2]
        found = decode(self.net.run(None, {self.input.name: x})[0][0], self.conf, self.iou)
        for b in found:
            b.x1, b.x2 = [float(np.clip((v - dx) / s, 0, w)) for v in (b.x1, b.x2)]
            b.y1, b.y2 = [float(np.clip((v - dy) / s, 0, h)) for v in (b.y1, b.y2)]
        return [b for b in found if b.x2 - b.x1 > 1 and b.y2 - b.y1 > 1]
