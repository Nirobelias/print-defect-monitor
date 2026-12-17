"""A small single-scale object detector in the YOLO style.

The paper uses YOLOv5. This network keeps the idea (one pass, a grid of cells,
each predicting objectness, class and box) but is small enough to train on a
laptop CPU, and it is written from scratch so the repository stays MIT licensed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDE = 8


def conv(i, o, s=1, k=3, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(conv(c, c // 2, k=1), conv(c // 2, c))

    def forward(self, x):
        return x + self.f(x)


class TinyDet(nn.Module):
    """Input is (B, 3, H, W) in 0..1 with H and W divisible by 32.

    Output is (B, 5 + nc, H/8, W/8): objectness, left/top/right/bottom distances
    from the cell centre (in cells, log scale), then class scores.
    """

    def __init__(self, nc=1, w=16):
        super().__init__()
        self.nc = nc
        self.stem = nn.Sequential(conv(3, w, 2), conv(w, 2 * w, 2), Res(2 * w))
        self.c3 = nn.Sequential(conv(2 * w, 4 * w, 2), Res(4 * w), Res(4 * w))
        self.c4 = nn.Sequential(conv(4 * w, 8 * w, 2), Res(8 * w), Res(8 * w))
        self.c5 = nn.Sequential(conv(8 * w, 8 * w, 2), Res(8 * w))
        self.up4 = nn.Sequential(conv(16 * w, 4 * w, k=1), conv(4 * w, 4 * w))
        self.up3 = nn.Sequential(conv(8 * w, 6 * w, k=1), conv(6 * w, 6 * w), Res(6 * w))
        self.box = nn.Conv2d(6 * w, 5, 1)
        self.cls = nn.Sequential(conv(6 * w, 8 * w), nn.Conv2d(8 * w, nc, 1)) if nc > 1 else None
        nn.init.constant_(self.box.bias[:1], -4.0)

    def forward(self, x):
        c3 = self.c3(self.stem(x))
        c4 = self.c4(c3)
        c5 = self.c5(c4)
        p4 = self.up4(torch.cat([c4, F.interpolate(c5, scale_factor=2.0)], 1))
        p3 = self.up3(torch.cat([c3, F.interpolate(p4, scale_factor=2.0)], 1))
        out = self.box(p3)
        return out if self.cls is None else torch.cat([out, self.cls(p3)], 1)


def build_targets(boxes, h, w, radius=1.0):
    """Boxes (n, 5) as class, x1, y1, x2, y2 in pixels -> per-cell owner index."""
    owner = torch.full((h, w), -1, dtype=torch.long)
    if len(boxes) == 0:
        return owner
    area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2])
    for i in torch.argsort(area, descending=True).tolist():
        _, x1, y1, x2, y2 = boxes[i].tolist()
        cx, cy = (x1 + x2) / 2 / STRIDE, (y1 + y2) / 2 / STRIDE
        for gy in range(max(0, int(cy - radius)), min(h, int(cy + radius) + 1)):
            for gx in range(max(0, int(cx - radius)), min(w, int(cx + radius) + 1)):
                px, py = (gx + .5) * STRIDE, (gy + .5) * STRIDE
                near = abs(gx + .5 - cx) < radius and abs(gy + .5 - cy) < radius
                if (near and x1 < px < x2 and y1 < py < y2) or (gx == int(cx) and gy == int(cy)):
                    owner[gy, gx] = i
    return owner


def detection_loss(out, targets):
    """Focal objectness + GIoU box + cross-entropy class loss. `targets` is a list of (n, 5)."""
    b, _, h, w = out.shape
    owner = torch.stack([build_targets(t, h, w) for t in targets])
    pos = owner >= 0
    obj = out[:, 0]
    p = obj.sigmoid()
    ce = F.binary_cross_entropy_with_logits(obj, pos.float(), reduction="none")
    pt = torch.where(pos, p, 1 - p)
    alpha = torch.where(pos, .75, .25)
    n = pos.sum().clamp(min=1)
    l_obj = (alpha * (1 - pt) ** 2 * ce).sum() / n
    if not pos.any():
        zero = out.sum() * 0
        return l_obj, zero, zero
    bi, gy, gx = pos.nonzero(as_tuple=True)
    gt = torch.stack([targets[i][owner[i, y, x]] for i, y, x in zip(bi.tolist(), gy.tolist(), gx.tolist())])
    d = out[bi, 1:5, gy, gx].clamp(-6, 6).exp() * STRIDE
    cx, cy = (gx + .5) * STRIDE, (gy + .5) * STRIDE
    pb = torch.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], 1)
    g = gt[:, 1:]
    iw = (torch.min(pb[:, 2], g[:, 2]) - torch.max(pb[:, 0], g[:, 0])).clamp(min=0)
    ih = (torch.min(pb[:, 3], g[:, 3]) - torch.max(pb[:, 1], g[:, 1])).clamp(min=0)
    inter = iw * ih
    union = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]) + (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) - inter
    hull = (torch.max(pb[:, 2], g[:, 2]) - torch.min(pb[:, 0], g[:, 0])) * \
           (torch.max(pb[:, 3], g[:, 3]) - torch.min(pb[:, 1], g[:, 1]))
    l_box = (1 - inter / union + (hull - union) / hull).mean()
    l_cls = F.cross_entropy(out[bi, 5:, gy, gx], gt[:, 0].long(), label_smoothing=.02) if out.shape[1] > 5 \
        else out.sum() * 0
    return l_obj, l_box, l_cls
