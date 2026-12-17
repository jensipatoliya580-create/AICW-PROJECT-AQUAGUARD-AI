"""
Aquagar-AI - image processing.

1. Test-strip reader
   Photo of a 6-pad water test strip lying on a dark, plain surface.
   white balance -> find the strip (Otsu + contours + minAreaRect) -> rotate it flat ->
   find which end holds the pads -> sample each pad -> CIELAB colour -> concentration by
   interpolating along the colour chart of that pad.

2. Turbidity reader ("mini Secchi cup")
   Photo, from above, of a white cup with a black-and-white quadrant pattern at the bottom,
   filled with the water sample. Cloudy water hides the pattern.
   find the cup (Hough circle) -> white reference from the dry rim -> angular profile of the
   pattern -> contrast, brightness and tint features -> learned calibration -> NTU.

Only OpenCV + NumPy; runs on any laptop CPU.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHART_FILE = os.path.join(BASE_DIR, "models", "strip_chart.json")

# ---------------------------------------------------------------------------
# Colour chart of the 6-pad strip, pads listed from the TIP of the strip.
# sRGB colour of each chart block. Replace these with the chart printed on your
# kit's bottle (models/strip_chart.json overrides this table when it exists).
# ---------------------------------------------------------------------------
DEFAULT_CHART = {
    "pads": [
        {"param": "pH", "unit": "", "log": False,
         "levels": [5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0],
         "rgb": [[232, 118, 40], [236, 162, 48], [222, 192, 58], [172, 184, 70], [112, 164, 82],
                 [62, 134, 112], [42, 102, 134], [44, 70, 136]]},
        {"param": "TH", "unit": "mg/L", "log": True,
         "levels": [0, 50, 120, 250, 425, 1000],
         "rgb": [[58, 112, 192], [88, 102, 182], [128, 90, 172], [160, 80, 152], [182, 70, 130], [192, 58, 98]]},
        {"param": "NO3", "unit": "mg/L", "log": True,
         "levels": [0, 10, 25, 50, 100, 250],
         "rgb": [[246, 241, 236], [240, 214, 222], [234, 178, 202], [222, 138, 182], [206, 98, 162], [184, 58, 140]]},
        {"param": "Cl", "unit": "mg/L", "log": True,
         "levels": [0, 100, 250, 500, 1000, 2000],
         "rgb": [[150, 98, 58], [180, 134, 94], [204, 168, 128], [224, 198, 164], [240, 224, 198], [250, 245, 234]]},
        {"param": "F", "unit": "mg/L", "log": True,
         "levels": [0, 0.5, 1.0, 1.5, 2.0, 4.0],
         "rgb": [[188, 48, 82], [204, 84, 80], [214, 120, 74], [224, 154, 70], [230, 184, 70], [236, 214, 92]]},
        {"param": "Fe", "unit": "mg/L", "log": True,
         "levels": [0, 0.1, 0.3, 1.0, 3.0, 10.0],
         "rgb": [[246, 240, 226], [240, 224, 198], [230, 200, 168], [210, 160, 128], [180, 110, 90], [150, 70, 60]]},
    ],
    # strip geometry in units of the strip width W, measured from the tip
    "geometry": {"tip_margin": 0.3, "pad": 1.0, "gap": 0.5, "length": 20.0},
}


def load_chart() -> dict:
    if os.path.exists(CHART_FILE):
        with open(CHART_FILE, encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CHART


CHART = load_chart()
PARAMS = [p["param"] for p in CHART["pads"]]


# ---------------------------------------------------------------------------
# colour helpers
# ---------------------------------------------------------------------------
def srgb_to_lab(rgb) -> np.ndarray:
    a = np.asarray(rgb, dtype=np.float32).reshape(-1, 1, 3) / 255.0
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2Lab)  # float input -> L 0..100, a/b real units
    return lab.reshape(-1, 3)


def _tf(x, log):
    return math.log10(x + 0.1) if log else x


def _itf(y, log):
    return max(0.0, 10 ** y - 0.1) if log else y


def chart_lab(pad: dict) -> np.ndarray:
    return srgb_to_lab(pad["rgb"])


def colour_to_value(lab: np.ndarray, pad: dict) -> tuple[float, float]:
    """Project a measured Lab colour onto the chart's piecewise-linear colour path.
    Returns (concentration, distance to the path in delta-E)."""
    c = chart_lab(pad)
    best = (float("inf"), 0, 0.0)
    for i in range(len(c) - 1):
        a, b = c[i], c[i + 1]
        ab = b - a
        t = float(np.clip(np.dot(lab - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1))
        d = float(np.linalg.norm(lab - (a + t * ab)))
        if d < best[0]:
            best = (d, i, t)
    d, i, t = best
    lv = pad["levels"]
    lg = pad["log"]
    y = _tf(lv[i], lg) + t * (_tf(lv[i + 1], lg) - _tf(lv[i], lg))
    return _itf(y, lg), d


def value_to_rgb(value: float, pad: dict) -> np.ndarray:
    """Chart colour (sRGB) for a concentration (used by the demo renderer and the report swatches)."""
    lv, lg = pad["levels"], pad["log"]
    y = _tf(min(max(value, lv[0]), lv[-1]), lg)
    ys = [_tf(v, lg) for v in lv]
    lab = chart_lab(pad)
    j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
    t = (y - ys[j]) / max(ys[j + 1] - ys[j], 1e-9)
    L = lab[j] + t * (lab[j + 1] - lab[j])
    rgb = cv2.cvtColor(L.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).reshape(3)
    return np.clip(rgb * 255, 0, 255)


def chart_block(value: float, pad: dict) -> int:
    """Index of the nearest chart block (on the chart's own scale)."""
    lg = pad["log"]
    ys = np.array([_tf(v, lg) for v in pad["levels"]])
    return int(np.argmin(np.abs(ys - _tf(value, lg))))


def read_image(data: bytes | np.ndarray) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read the image. Use a JPG or PNG photo.")
    return img


def _limit_size(img: np.ndarray, max_side=1400) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


# ---------------------------------------------------------------------------
# 1. Test strip
# ---------------------------------------------------------------------------
@dataclass
class StripResult:
    ok: bool
    message: str = ""
    readings: dict = field(default_factory=dict)       # param -> value
    distances: dict = field(default_factory=dict)      # param -> delta-E to the chart path
    pad_rgb: dict = field(default_factory=dict)        # param -> corrected sRGB
    white_gain: list = field(default_factory=list)
    box: list = field(default_factory=list)            # strip corners in the image
    quality: str = ""
    annotated: np.ndarray | None = None


def _find_strip(img: np.ndarray):
    # the strip is whatever differs strongly from the (dark, plain) background colour
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    border = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3),
                             lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    spread = np.percentile(np.linalg.norm(border - bg, axis=1), 99)
    th = (dist > max(30.0, 2.5 * spread)).astype(np.uint8) * 255
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    area_img = img.shape[0] * img.shape[1]
    cnts = [c for c in cnts if cv2.contourArea(c) > 30]
    # seed = the largest elongated, solid blob (part of the strip, often the long bare handle)
    seed, seed_score = None, 0
    for c in cnts:
        a = cv2.contourArea(c)
        (w, h) = cv2.minAreaRect(c)[1]
        if min(w, h) < 8:
            continue
        if max(w, h) / min(w, h) >= 3 and a / (w * h) > 0.7 and a > seed_score:
            seed, seed_score = c, a
    if seed is None:
        return None
    # a dark pad can break the strip into pieces: add every blob that lies on the seed's axis
    (cx, cy), (w, h), ang = cv2.minAreaRect(seed)
    width = min(w, h)
    vx, vy, x0, y0 = cv2.fitLine(seed.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    sp = seed.reshape(-1, 2).astype(np.float32)
    ts = (sp[:, 0] - x0) * vx + (sp[:, 1] - y0) * vy
    t_lo, t_hi = ts.min(), ts.max()
    pts = [seed.reshape(-1, 2)]
    rest = [c for c in cnts if c is not seed and cv2.contourArea(c) > 0.12 * width * width]
    grown = True
    while grown:   # chain outwards, one neighbouring piece at a time
        grown = False
        for c in list(rest):
            p = c.reshape(-1, 2).astype(np.float32)
            d = np.abs((p[:, 0] - x0) * vy - (p[:, 1] - y0) * vx)
            t = (p[:, 0] - x0) * vx + (p[:, 1] - y0) * vy
            if d.max() < 0.9 * width and t.max() > t_lo - 1.3 * width and t.min() < t_hi + 1.3 * width:
                pts.append(c.reshape(-1, 2))
                t_lo, t_hi = min(t_lo, t.min()), max(t_hi, t.max())
                rest.remove(c) if False else rest.__delitem__([i for i, r in enumerate(rest) if r is c][0])
                grown = True
    allp = np.concatenate(pts).astype(np.float32)
    rect = cv2.minAreaRect(allp)
    (w, h) = rect[1]
    if min(w, h) < 8 or max(w, h) / min(w, h) < 6:
        return None
    return rect


def _straighten(img: np.ndarray, rect):
    """Rotate the strip flat. Returns the crop and a function crop(u, v) -> original image (x, y)."""
    (cx, cy), (w, h), ang = rect
    if w < h:
        ang += 90
        w, h = h, w
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += w / 2 - cx      # move the strip's centre to the centre of the output crop
    M[1, 2] += h / 2 - cy
    crop = cv2.warpAffine(img, M, (int(round(w)), int(round(h))), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    Mi = cv2.invertAffineTransform(M)

    def to_orig(u, v):
        return Mi @ np.array([u, v, 1.0])
    return crop, to_orig


def _profile(strip: np.ndarray) -> np.ndarray:
    inner = strip[int(strip.shape[0] * 0.25): int(strip.shape[0] * 0.75)]
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2Lab).astype(np.float32)
    ref = np.percentile(lab.reshape(-1, 3), 75, axis=0)
    return np.linalg.norm(lab - ref, axis=2).mean(axis=0)


def _pad_pitch(strip: np.ndarray, H: float, first: bool) -> float:
    """Distance between pad starts, from the autocorrelation of the colour profile.
    The bright strip's apparent width is inflated by blur, so the pitch is the better ruler."""
    g = CHART["geometry"]
    prof = _profile(strip)
    if not first:
        prof = prof[::-1]
    seg = prof[: int(min(len(prof), H * (g["tip_margin"] + 6 * (g["pad"] + g["gap"]) + 1)))]
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
    nominal = H * (g["pad"] + g["gap"])
    lo, hi = int(nominal * 0.8), int(min(len(ac) - 2, nominal * 1.15))
    if hi <= lo + 2:
        return nominal
    k = lo + int(np.argmax(ac[lo:hi]))
    if 0 < k < len(ac) - 1:  # parabolic refinement
        a, b, c = ac[k - 1], ac[k], ac[k + 1]
        den = a - 2 * b + c
        k = k + (0.5 * (a - c) / den if den != 0 else 0)
    return float(k)


def _pad_end_first(strip: np.ndarray, W: float) -> bool:
    """True when the pads are at the left end (column 0) of the straightened strip."""
    g = CHART["geometry"]
    inner = strip[int(strip.shape[0] * 0.18): int(strip.shape[0] * 0.82)]
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2Lab).astype(np.float32)
    dev = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) + np.abs(lab[..., 0] - np.percentile(lab[..., 0], 75))
    prof = dev.mean(axis=0)
    span = int(min(strip.shape[1] // 2, W * (g["tip_margin"] + 6 * g["pad"] + 5 * g["gap"])))
    return prof[:span].mean() >= prof[-span:].mean()


def read_strip(data) -> StripResult:
    img = _limit_size(read_image(data))
    rect = _find_strip(img)
    if rect is None:
        return StripResult(False, "No test strip found. Lay the strip flat on a dark, plain surface, fill most of "
                                  "the frame with it and avoid glare.")
    strip, to_orig = _straighten(img, rect)
    H, L = strip.shape[:2]
    g = CHART["geometry"]
    first = _pad_end_first(strip, float(H))
    W = _pad_pitch(strip, float(H), first) / (g["pad"] + g["gap"])
    # a pad whose colour is close to the background can be cut off at the tip:
    # the strip's true length is known (g["length"] x W), so grow the box at the pad end
    deficit = g["length"] * W - L
    if deficit > 0.8 * W:
        far = np.array(to_orig(L if first else 0, H / 2))
        tip = np.array(to_orig(0 if first else L, H / 2))
        u = (tip - far) / max(np.linalg.norm(tip - far), 1e-9)
        new_len = g["length"] * W
        centre = far + u * new_len / 2
        rect = ((float(centre[0]), float(centre[1])), (float(new_len), float(W)),
                float(np.degrees(np.arctan2(u[1], u[0]))))
        strip, to_orig = _straighten(img, rect)
        H, L = strip.shape[:2]
        first = _pad_end_first(strip, float(H))
    if not first:
        strip = strip[:, ::-1]
    inner = strip[int(H * 0.18): int(H * 0.82)]
    # white reference: the bare strip between the pads and on the handle
    expected = []
    x = g["tip_margin"] * W
    for _ in CHART["pads"]:
        expected.append((x, x + g["pad"] * W))
        x += (g["pad"] + g["gap"]) * W
    # refine the pad offset (strip ends can be cropped by a pixel or two): search a small shift
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2Lab)[..., 0].astype(np.float32)
    lab_i = cv2.cvtColor(inner, cv2.COLOR_BGR2Lab).astype(np.float32)
    dev = np.hypot(lab_i[..., 1] - 128, lab_i[..., 2] - 128).mean(axis=0) + np.abs(gray - np.percentile(gray, 90)).mean(axis=0)
    best_s, best_v = 0.0, -1
    for s in np.linspace(-0.25 * W, 0.25 * W, 21):
        v = 0
        for a, b in expected:
            ia, ib = int(max(0, a + s + 0.2 * W)), int(min(L, b + s - 0.2 * W))
            if ib > ia:
                v += dev[ia:ib].mean()
        if v > best_v:
            best_v, best_s = v, s
    expected = [(a + best_s, b + best_s) for a, b in expected]
    gaps = []
    for (a1, b1), (a2, _) in zip(expected, expected[1:]):
        gaps.append(inner[:, int(b1 + 0.12 * W): max(int(a2 - 0.12 * W), int(b1 + 0.12 * W) + 1)])
    handle = inner[:, int(expected[-1][1] + 1.0 * W): int(min(L, expected[-1][1] + 6 * W))]
    white_px = np.concatenate([p.reshape(-1, 3) for p in gaps + [handle] if p.size], axis=0).astype(np.float32)
    white = np.percentile(white_px, 60, axis=0)  # BGR
    # strip backing is printed near-white (sRGB 245) - scale every channel so it becomes that
    gain = 245.0 / np.maximum(white, 1)
    readings, dists, rgbs = {}, {}, {}
    vis = img.copy()
    for pad, (a, b) in zip(CHART["pads"], expected):
        m = 0.22 * W
        patch = inner[:, int(a + m): int(b - m)].reshape(-1, 3).astype(np.float32)
        if patch.size == 0:
            return StripResult(False, "The strip is too small in the photo. Move the camera closer.")
        bgr = np.median(patch, axis=0) * gain
        rgb = np.clip(bgr[::-1], 0, 255)
        lab = srgb_to_lab(rgb)[0]
        v, d = colour_to_value(lab, pad)
        readings[pad["param"]] = round(float(v), 2 if pad["param"] in ("F", "Fe", "pH") else 1)
        dists[pad["param"]] = round(d, 1)
        rgbs[pad["param"]] = [int(c) for c in rgb]
    mean_d = float(np.mean(list(dists.values())))
    quality = "Good" if mean_d < 6 else "Fair" if mean_d < 12 else "Poor - colours do not match the chart; retake in daylight"
    # annotation
    box = cv2.boxPoints(rect).astype(int)
    cv2.drawContours(vis, [box], 0, (0, 200, 255), 3)
    (cx, cy), (w, h), ang = rect
    cv2.putText(vis, "strip", (int(box[:, 0].min()), max(20, int(box[:, 1].min()) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    ann = _annotate_strip(strip, expected, W, readings)
    return StripResult(True, "", readings, dists, rgbs, [round(float(x), 3) for x in gain[::-1]],
                       box.tolist(), quality, _stack(vis, ann))


def _annotate_strip(strip, expected, W, readings):
    s = strip.copy()
    for (a, b), p in zip(expected, PARAMS):
        cv2.rectangle(s, (int(a), 1), (int(b), s.shape[0] - 2), (0, 200, 255), 2)
    scale = 900 / s.shape[1]
    s = cv2.resize(s, (900, max(30, int(s.shape[0] * scale))))
    lab = np.full((44, 900, 3), 255, np.uint8)
    for (a, b), p in zip(expected, PARAMS):
        x = int((a + b) / 2 * scale)
        cv2.putText(lab, p, (x - 14, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
        cv2.putText(lab, f"{readings[p]:g}", (x - 16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 60, 0), 1)
    return np.vstack([s, lab])


def _stack(photo, strip_vis):
    w = strip_vis.shape[1]
    s = w / photo.shape[1]
    p = cv2.resize(photo, (w, int(photo.shape[0] * s)))
    return np.vstack([p, np.full((8, w, 3), 255, np.uint8), strip_vis])


# ---------------------------------------------------------------------------
# 2. Turbidity cup
# ---------------------------------------------------------------------------
@dataclass
class CupResult:
    ok: bool
    message: str = ""
    features: dict = field(default_factory=dict)
    ntu: float | None = None
    tint: str = ""
    annotated: np.ndarray | None = None


def _foreground_mask(img: np.ndarray) -> np.ndarray:
    """Pixels that differ strongly from the plain background (sampled at the photo's border)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    border = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3),
                             lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    spread = np.percentile(np.linalg.norm(border - bg, axis=1), 99)
    return (dist > max(30.0, 2.5 * spread)).astype(np.uint8) * 255


def _find_cup(img: np.ndarray):
    m = cv2.morphologyEx(_foreground_mask(img), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.03 * img.shape[0] * img.shape[1]:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        roundness = a / (math.pi * r * r)
        if roundness > 0.8 and (best is None or a > best[3]):
            best = (x, y, math.sqrt(a / math.pi), a)
    if best is None:
        return None
    return best[0], best[1], best[2]


def cup_features(data) -> CupResult:
    img = _limit_size(read_image(data), 1000)
    c = _find_cup(img)
    if c is None:
        return CupResult(False, "No cup found. Take the photo from straight above, with the whole cup in the frame.")
    x, y, r = c
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - x, yy - y)
    ang = (np.degrees(np.arctan2(yy - y, xx - x)) + 360) % 360
    rim = (rr > r * 0.90) & (rr < r * 0.98)
    water = (rr > r * 0.12) & (rr < r * 0.72)
    if rim.sum() < 50 or water.sum() < 200:
        return CupResult(False, "The cup is too small in the photo.")
    rim_bgr = np.percentile(img[rim].astype(np.float32), 60, axis=0)
    gain = 235.0 / np.maximum(rim_bgr, 1)
    corr = np.clip(img.astype(np.float32) * gain, 0, 255)
    L = cv2.cvtColor(corr.astype(np.uint8), cv2.COLOR_BGR2Lab).astype(np.float32)
    Lw = L[water]
    bins = (ang[water] // 10).astype(int)
    prof = np.bincount(bins, weights=Lw[:, 0], minlength=36) / np.maximum(np.bincount(bins, minlength=36), 1)
    f = np.fft.rfft(prof)
    amp2 = 2 * abs(f[2]) / 36           # quadrant pattern = 2 cycles per turn
    mean_L = float(prof.mean())
    q_hi, q_lo = np.percentile(Lw[:, 0], 90), np.percentile(Lw[:, 0], 10)
    a_m, b_m = float(Lw[:, 1].mean() - 128), float(Lw[:, 2].mean() - 128)
    feats = {"contrast": float(amp2 / max(mean_L, 1)), "amp": float(amp2), "mean_L": mean_L,
             "spread": float(q_hi - q_lo), "dark_L": float(q_lo), "bright_L": float(q_hi),
             "a": a_m, "b": b_m, "chroma": float(math.hypot(a_m, b_m)),
             "sharp": float(cv2.Laplacian(L[..., 0], cv2.CV_32F)[water].var())}
    tint = "colourless"
    if feats["chroma"] > 6:
        tint = "yellow-brown (iron, humic matter or clay)" if b_m > 0 else "greenish / bluish (algae or copper)"
    vis = img.copy()
    cv2.circle(vis, (int(x), int(y)), int(r), (0, 200, 255), 3)
    cv2.circle(vis, (int(x), int(y)), int(r * 0.72), (255, 160, 0), 2)
    return CupResult(True, "", feats, None, tint, vis)


FEATURE_ORDER = ["contrast", "amp", "mean_L", "spread", "dark_L", "bright_L", "a", "b", "chroma", "sharp"]


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def encode_jpg(img: np.ndarray, q=88) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()
