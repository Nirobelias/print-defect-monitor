"""Generated photographs of FDM printed parts, with and without surface defects.

Each part is drawn as rows of extruded plastic lit from one side. The defects
are the ones the paper lists: under-extrusion, over-extrusion, layer shifting,
blobs and zits, and stringing. They all share one class, "defective", as in the
paper. The kind is kept only so that recall can be reported for each.
"""
import cv2
import numpy as np

KINDS = ["under-extrusion", "over-extrusion", "layer shift", "blob", "stringing"]
SIZE = 256


def noise(rng, h, w, cell):
    n = rng.normal(0, 1, (max(2, h // cell + 2), max(2, w // cell + 2))).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)


def filament(rng):
    """BGR plastic colour."""
    hsv = np.uint8([[[rng.integers(180), rng.choice([0, 20, 160, 210, 240]), rng.integers(70, 250)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def hardware(img, rng, S):
    """What surrounds a real print: black frame rails, a hot end with fins and a fan, belts and cables."""
    dark = lambda: (np.ones(3) * rng.uniform(12, 55)).tolist()
    for _ in range(rng.integers(0, 4)):                # aluminium extrusions with their slots
        w = int(rng.integers(10, 30)); horiz = rng.random() < .5
        a = int(rng.integers(-w, S))
        p, q = ((0, a), (S, a + w)) if horiz else ((a, 0), (a + w, S))
        cv2.rectangle(img, p, q, dark(), -1)
        for k in (.3, .7):
            c = a + int(w * k)
            cv2.line(img, (0, c) if horiz else (c, 0), (S, c) if horiz else (c, S), (np.array(dark()) * .5).tolist(), 1)
    if rng.random() < .6:                              # hot end: heat sink fins, block, fan
        x, y, w = int(rng.integers(0, S)), int(rng.integers(-40, S // 3)), int(rng.integers(30, 80))
        cv2.rectangle(img, (x, y), (x + w, y + w), dark(), -1)
        metal = rng.uniform(120, 220)
        for k in range(0, w, 4):
            cv2.line(img, (x - w // 2, y + k), (x - 2, y + k), (metal, metal, metal), 2)
        cv2.circle(img, (x + w // 2, y + w // 2), w // 3, (np.array(dark()) * .6).tolist(), -1)
        cv2.rectangle(img, (x - w // 3, y + w), (x + w // 4, y + w + w // 3), (metal * .9, metal * .8, metal * .6), -1)
    for _ in range(rng.integers(0, 3)):                # cables and belts
        pts = np.cumsum(rng.normal(0, 18, (6, 2)), 0) + rng.uniform(0, S, 2)
        cv2.polylines(img, [np.int32(pts)], False, dark() if rng.random() < .7 else rng.uniform(40, 230, 3).tolist(), int(rng.integers(1, 5)), cv2.LINE_AA)


def backdrop(rng, S):
    """Printer bed, frame and clutter."""
    if rng.random() < .5:                              # textured PEI sheet: speckled, with a sheen
        base = np.array([rng.uniform(20, 70)] * 3) + rng.normal(0, 6, 3) + (np.array([20, 35, 45]) if rng.random() < .5 else 0)
        img = np.ones((S, S, 3), np.float32) * base
        spk = (rng.random((S, S)) < rng.uniform(.05, .3)).astype(np.float32) * rng.uniform(30, 120)
        img += cv2.GaussianBlur(spk, (0, 0), .6)[..., None]
        yy, xx = np.mgrid[:S, :S]
        img += np.exp(-(((xx - rng.uniform(0, S)) / S) ** 2 + ((yy - rng.uniform(0, S)) / S) ** 2) * 4)[..., None] * rng.uniform(0, 70)
        if rng.random() < .5:                          # outlines of earlier prints on the sheet
            p = rng.integers(0, S, 2); q = p + rng.integers(40, 160, 2)
            cv2.rectangle(img, p.tolist(), q.tolist(), (base + 45).tolist(), 1, cv2.LINE_AA)
        hardware(img, rng, S)
        return img
    g = rng.uniform(25, 210)
    img = np.ones((S, S, 3), np.float32) * (g + rng.normal(0, 8, 3))
    img += noise(rng, S, S, 64)[..., None] * rng.uniform(2, 12)
    if rng.random() < .5:
        step = int(rng.integers(14, 40))
        for k in range(0, S, step):
            shade = (np.ones(3) * g * rng.uniform(.8, .92)).tolist()
            cv2.line(img, (k, 0), (k, S), shade, 1); cv2.line(img, (0, k), (S, k), shade, 1)
    for _ in range(rng.integers(0, 4)):
        p = rng.integers(0, S, 2); q = p + rng.integers(10, 90, 2)
        cv2.rectangle(img, p.tolist(), q.tolist(), rng.uniform(15, 235, 3).tolist(), -1)
    return img


def part(rng, kinds, S=SIZE):
    """Returns the BGR image and boxes (n, 5) with the defect kind in column 0."""
    img = backdrop(rng, S)
    w, h = int(rng.uniform(.45, .85) * S), int(rng.uniform(.4, .8) * S)
    x0, y0 = int((S - w) * rng.uniform(.2, .8)), int((S - h) * rng.uniform(.2, .8))
    pitch = float(np.exp(rng.uniform(np.log(1.6), np.log(7.5))))                      # one layer, in pixels
    yy, xx = np.mgrid[:S, :S].astype(np.float32)
    ly = (yy - y0 + noise(rng, S, S, 60) * .35) / pitch
    row = np.floor(ly).astype(int)
    f = ly - np.floor(ly)
    shift = np.zeros((S, S), np.float32)
    boxes, gap, fat = [], np.zeros((S, S), np.float32), np.zeros((S, S), np.float32)
    if "layer shift" in kinds:
        k = int(rng.uniform(.25, .75) * h / pitch)
        d = float(rng.choice([-1, 1]) * rng.uniform(.04, .12) * w)
        if rng.random() < .4:                          # one slipped band
            n = int(rng.integers(2, 7)); sel = (row >= k) & (row < k + n); a, b = k, k + n
        else:                                          # everything above has moved
            sel = row < k; a, b = k - 1.5, k + 1.5
        shift[sel] = d
        steps = (a, b)
    sx = xx - shift
    taper0 = rng.uniform(-.12, .12)
    taper = taper0 * (yy - y0 - h / 2)
    mask = ((sx > x0 + taper) & (sx < x0 + w - taper) & (yy > y0) & (yy < y0 + h)).astype(np.float32)
    if "layer shift" in kinds:                          # the evidence is the step at each side, so that is what is boxed
        mid = y0 + (steps[0] + steps[1]) / 2 * pitch
        half, reach = max(11.0, (steps[1] - steps[0]) / 2 * pitch + 5), abs(d) / 2 + 9
        for side in (0, 1):
            ex = x0 + taper0 * (mid - y0 - h / 2) if side == 0 else x0 + w - taper0 * (mid - y0 - h / 2)
            boxes.append([2, ex + d / 2 - reach, mid - half, ex + d / 2 + reach, mid + half])
    if rng.random() < .3:                               # a hole that belongs to the design
        cx, cy, r = x0 + w * rng.uniform(.3, .7), y0 + h * rng.uniform(.3, .7), rng.uniform(.08, .16) * min(w, h)
        mask[(sx - cx) ** 2 + (yy - cy) ** 2 < r * r] = 0
    spot = lambda lo, hi: (int(rng.uniform(lo, hi) * w), int(rng.uniform(lo, hi) * h))
    if "under-extrusion" in kinds:
        bw, bh = spot(.28, .7); bx, by = x0 + int(rng.uniform(.05, .95) * (w - bw)), y0 + int(rng.uniform(.05, .95) * (h - bh))
        n = rng.normal(0, 1, (S, S // 6 + 2)).astype(np.float32)
        rows = np.clip(row, 0, S - 1)
        along = cv2.resize(n, (S, S), interpolation=cv2.INTER_LINEAR)[rows, np.arange(S)[None]]
        inside = (xx > bx) & (xx < bx + bw) & (yy > by) & (yy < by + bh)
        gap = np.clip((along - rng.uniform(-.1, .5)) * 2.2, 0, 1) * inside
        boxes.append([0, bx, by, bx + bw, by + bh])
    if "over-extrusion" in kinds:
        bw, bh = spot(.25, .6); bx, by = x0 + int(rng.uniform(.05, .95) * (w - bw)), y0 + int(rng.uniform(.05, .95) * (h - bh))
        soft = np.exp(-(((xx - bx - bw / 2) / (bw / 2.1)) ** 4 + ((yy - by - bh / 2) / (bh / 2.1)) ** 4))
        fat = soft * 1.0
        boxes.append([1, bx, by, bx + bw, by + bh])
    L = rng.uniform(-1, 1), rng.uniform(.3, 1)
    bead = np.sin(np.pi * np.clip(f, 0, 1)) ** rng.uniform(.4, .8)          # round top of each line
    tone = rng.normal(0, .035, S + 2).astype(np.float32)[np.clip(row, 0, S)]
    shade = .5 + .42 * bead + tone + .12 * L[0] * (xx - x0 - w / 2) / w
    if rng.random() < .35:                              # visible infill direction on a top surface
        shade += .06 * np.sin((xx * rng.choice([-1, 1]) + yy) / rng.uniform(1.2, 2.6))
    lump = noise(rng, S, S, 7) * .6 + noise(rng, S, S, 14) * .5
    gy = cv2.Sobel(lump, cv2.CV_32F, 0, 1, ksize=3); gx = cv2.Sobel(lump, cv2.CV_32F, 1, 0, ksize=3)
    shade = shade * (1 - .75 * fat) + fat * .75 * (.72 + .42 * (gy * L[1] + gx * L[0]))
    shade = shade * (1 - gap) + gap * rng.uniform(.08, .28)
    col = filament(rng)
    body = np.clip(shade, 0, 1.5)[..., None] * col
    edge = cv2.GaussianBlur(mask, (0, 0), .7)[..., None]
    drop = cv2.GaussianBlur(np.roll(mask, (5, 4), (0, 1)), (0, 0), 6)[..., None]
    img = img * (1 - .4 * drop)
    img = img * (1 - edge) + body * edge
    if rng.random() < .6:                              # top face of the part, seen from above
        depth = int(rng.uniform(.12, .35) * h)
        top = np.float32([[x0, y0], [x0 + w, y0], [x0 + w + depth * .3, y0 - depth], [x0 + depth * .3, y0 - depth]])
        tm = np.zeros((S, S), np.float32)
        cv2.fillPoly(tm, [np.int32(top)], 1.0, cv2.LINE_AA)
        stripes = .82 + .1 * np.sin((xx + yy * rng.choice([-1, 1])) / rng.uniform(1.1, 2.2))
        if rng.random() < .4:                          # open top showing infill
            cell = rng.uniform(8, 18)
            stripes = np.where((np.abs(np.sin(xx / cell * np.pi)) < .2) | (np.abs(np.sin(yy / cell * np.pi)) < .2), .95, .35)
        tm = cv2.GaussianBlur(tm, (0, 0), .7)[..., None]
        img = img * (1 - tm) + col * stripes[..., None] * rng.uniform(.95, 1.25) * tm
    if "blob" in kinds:
        many = rng.random() < .4
        c = np.array([x0 + w * rng.uniform(.12, .88), y0 + h * rng.uniform(.1, .9)])
        pts = []
        for _ in range(rng.integers(4, 10) if many else 1):
            r = rng.uniform(3.5, 6.5) if many else rng.uniform(7, 17)
            p = c + (rng.normal(0, .07 * S, 2) if many else 0)
            ell = np.exp(-((((xx - p[0]) / r) ** 2 + ((yy - p[1]) / (r * rng.uniform(.7, 1.1))) ** 2)) ** 2)[..., None]
            lit = np.clip(.95 + .7 * (-(yy - p[1]) / r * L[1] - (xx - p[0]) / r * L[0] * .6), .25, 1.6)[..., None]
            img = img * (1 - ell) + col * lit * ell
            pts.append([p[0] - r, p[1] - r, p[0] + r, p[1] + r])
        pts = np.array(pts)
        boxes.append([3, *pts[:, :2].min(0), *pts[:, 2:].max(0)])
    if "stringing" in kinds:
        side = int(rng.integers(3))
        n = int(rng.integers(4, 12))
        if side == 0:
            bx, by, bw, bh = x0 + int(.1 * w), max(2, y0 - int(.22 * S)), int(.8 * w), int(.2 * S)
        else:
            bw, bh = int(.2 * S), int(rng.uniform(.3, .6) * h)
            bx, by = (x0 - bw if side == 1 else x0 + w), y0 + int(rng.uniform(.1, .4) * h)
        ex = []
        for _ in range(n):
            p = np.array([bx + rng.uniform(0, 1) * bw, by + rng.uniform(0, 1) * bh])
            if side == 0:
                a, b = np.array([p[0], y0 + 2.]), p
            else:
                a, b = np.array([bx + (bw + 3 if side == 1 else -3), p[1]]), p
            m = (a + b) / 2 + rng.normal(0, 7, 2)
            t = np.linspace(0, 1, 14)[:, None]
            curve = (1 - t) ** 2 * a + 2 * t * (1 - t) * m + t ** 2 * b
            cv2.polylines(img, [np.int32(curve * 8)], False, (col * rng.uniform(.75, 1.25)).clip(0, 255).tolist(), 1, cv2.LINE_AA, 3)
            ex.append(curve)
        ex = np.concatenate(ex)
        boxes.append([4, *(ex.min(0) - 2), *(ex.max(0) + 2)])
    if rng.random() < .35:
        hardware(img, rng, S)                           # parts of the printer in front of the camera
    if rng.random() < .3:                               # nozzle in front of the part
        nx, ny = x0 + w * rng.uniform(.1, .9), y0 + rng.uniform(-6, 4)
        cv2.fillPoly(img, [np.int32([[nx - 18, ny - 40], [nx + 18, ny - 40], [nx + 14, ny - 12], [nx + 3, ny], [nx - 3, ny], [nx - 14, ny - 12]])], (60, 150, 190))
    b = np.array(boxes, np.float32).reshape(-1, 5)
    b[:, 1:] = b[:, 1:].clip(0, S)
    return img, b[(b[:, 3] - b[:, 1] > 5) & (b[:, 4] - b[:, 2] > 5)]


def photograph(img, boxes, rng):
    """Webcam effects: tilt, zoom, light, blur, noise, compression, mirror."""
    S = img.shape[0]
    M = cv2.getRotationMatrix2D((S / 2, S / 2), float(rng.uniform(-12, 12)), float(rng.uniform(.8, 1.25)))
    M[:, 2] += rng.uniform(-12, 12, 2)
    img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if len(boxes):
        c = boxes[:, [1, 2, 3, 2, 3, 4, 1, 4]].reshape(-1, 4, 2) @ M[:, :2].T + M[:, 2]
        boxes = np.concatenate([boxes[:, :1], c.min(1).clip(0, S), c.max(1).clip(0, S)], 1).astype(np.float32)
    if rng.random() < .5:
        img = img[:, ::-1].copy(); boxes = boxes.copy()
        boxes[:, [1, 3]] = S - boxes[:, [3, 1]]
    if rng.random() < .55:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(.3, 1.1)))
    light = np.linspace(rng.uniform(.7, 1.1), rng.uniform(.7, 1.1), S, dtype=np.float32)
    img = img * light[None, :, None] * rng.uniform(.7, 1.2) * rng.uniform(.92, 1.08, 3).astype(np.float32)
    img = img + rng.normal(0, rng.uniform(1, 8), img.shape)
    img = img.clip(0, 255).astype(np.uint8)
    if rng.random() < .5:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [1, int(rng.integers(40, 92))])[1], 1)
    ok = (boxes[:, 3] - boxes[:, 1] > 6) & (boxes[:, 4] - boxes[:, 2] > 5)
    return img, boxes[ok]


def sample(rng, kinds=None):
    """One webcam-like picture. 40% of random samples are good prints."""
    if kinds is None:
        kinds = [] if rng.random() < .4 else list(rng.choice(KINDS, 1 if rng.random() < .75 else 2, replace=False))
    return photograph(*part(rng, kinds), rng)
