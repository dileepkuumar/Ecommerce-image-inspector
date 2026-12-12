"""Documented, reproducible dataset pipeline.

SYNTHETIC DATA NOTICE
---------------------
No public, labelled "good vs defective marketplace photo" dataset was
available offline for this project, so the labelled dataset is SYNTHETIC:

1. ``render_product`` procedurally draws a studio-style product photo
   (box, bottle, can, mug, ball, shoe, t-shirt, bag) with shading, texture,
   a printed label and a soft shadow on a near-white background. The
   pristine render and its exact ground-truth mask are saved.
2. Each base render produces one image per class: a mildly varied "Good
   Quality" copy plus one copy with a single controlled defect (blur, low
   resolution, bad lighting, noise, non-compliant background, bad
   positioning). Defect strengths are random within documented ranges.

Limitations: rendered products are simpler than real photographs, every image
has exactly one defect, and the defect ranges were chosen by the author.
Accuracy on this data is NOT real-world accuracy. A separate weakly
labelled real-photo set (see ``prepare_real_world_set``) is used as an
external sanity check.

You can also put your own clean, white-background product photos in
``dataset/raw/clean_products/``; they are then used as extra base images
(their masks come from the classical segmentation instead of ground truth).
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import GOOD, LABELS, SUPPORTED_EXTENSIONS

SHAPES = ("box", "bottle", "can", "mug", "ball", "shoe", "tshirt", "bag")
CANVAS_SIZES = ((640, 640), (640, 560), (560, 640), (720, 720), (800, 640))

DEGRADATION_FOR_LABEL = {
    GOOD: "mild_variation",
    "Poor Sharpness": "blur",
    "Low Resolution": "downscale",
    "Poor Lighting": "lighting",
    "Excessive Noise": "noise",
    "Background Issue": "background",
    "Poor Positioning": "positioning",
}


@dataclass
class BaseImage:
    base_id: str
    rgb: np.ndarray        # uint8
    alpha: np.ndarray      # float32 0..1 product coverage
    source: str            # "synthetic" or "raw"
    shape: str


# ======================================================================
# Procedural product renderer
# ======================================================================
def _random_color(rng: np.random.Generator, light_prob: float = 0.08) -> np.ndarray:
    r = rng.random()
    if r < light_prob:                       # near-white product: deliberately hard case
        hsv = np.array([[[rng.integers(0, 180), rng.integers(0, 30), rng.integers(215, 245)]]], np.uint8)
    elif r < light_prob + 0.15:              # dark product
        hsv = np.array([[[rng.integers(0, 180), rng.integers(0, 200), rng.integers(30, 80)]]], np.uint8)
    else:
        hsv = np.array([[[rng.integers(0, 180), rng.integers(80, 255), rng.integers(90, 230)]]], np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)


def _cyl_profile(width: int) -> np.ndarray:
    x = np.linspace(0, np.pi, max(width, 2))
    return (0.62 + 0.45 * np.sin(x) ** 0.7 + 0.25 * np.exp(-((x - 1.0) ** 2) / 0.02)).astype(np.float32)


def render_product(rng: np.random.Generator, canvas_hw: tuple[int, int], shape: str | None = None,
                   ss: int = 2) -> tuple[np.ndarray, np.ndarray, str]:
    """Render one product photo. Returns (rgb uint8, alpha float32, shape name)."""
    H, W = canvas_hw[0] * ss, canvas_hw[1] * ss
    shape = shape or str(rng.choice(SHAPES))
    base = _random_color(rng)
    accent = _random_color(rng, light_prob=0.2)
    color = np.zeros((H, W, 3), np.float32)
    shade = np.ones((H, W), np.float32)
    mask = np.zeros((H, W), np.uint8)

    fill = rng.uniform(0.40, 0.72)                     # target bbox fraction of the shorter side
    side = min(H, W)
    pw = int(side * fill * rng.uniform(0.75, 1.1))
    ph = int(side * fill * rng.uniform(0.85, 1.2))
    pw, ph = min(pw, int(W * 0.86)), min(ph, int(H * 0.86))
    cx = W / 2 + rng.uniform(-0.03, 0.03) * W
    cy = H / 2 + rng.uniform(-0.03, 0.03) * H
    x0, y0 = int(cx - pw / 2), int(cy - ph / 2)

    def poly(points, col, region_shade=1.0):
        pts = np.array(points, np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 255)
        cv2.fillPoly(color, [pts], tuple(float(c) for c in col))
        tmp = np.zeros((H, W), np.uint8)
        cv2.fillPoly(tmp, [pts], 255)
        shade[tmp > 0] = region_shade

    def rect(x, y, w, h, col, region_shade=1.0):
        poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], col, region_shade)

    def cylinder_shade(x, y, w, h):
        prof = _cyl_profile(w)
        ys, ye, xs, xe = max(y, 0), min(y + h, H), max(x, 0), min(x + w, W)
        if ye > ys and xe > xs:
            seg = shade[ys:ye, xs:xe]
            shade[ys:ye, xs:xe] = np.where(mask[ys:ye, xs:xe] > 0, prof[xs - x:xe - x][None, :], seg)

    if shape == "box":
        d = int(0.18 * pw)
        rect(x0, y0 + d, pw - d, ph - d, base, 1.0)
        poly([(x0, y0 + d), (x0 + d, y0), (x0 + pw, y0), (x0 + pw - d, y0 + d)], base, 1.18)
        poly([(x0 + pw - d, y0 + d), (x0 + pw, y0), (x0 + pw, y0 + ph - d), (x0 + pw - d, y0 + ph)], base, 0.72)
        label_box = (x0 + int(0.12 * pw), y0 + d + int(0.3 * ph), int(0.55 * pw), int(0.3 * ph))
    elif shape == "bottle":
        bw = int(pw * 0.6); bx = int(cx - bw / 2)
        rect(bx, y0 + int(0.3 * ph), bw, int(0.7 * ph), base)
        poly([(bx, y0 + int(0.3 * ph)), (int(cx - bw * 0.2), y0 + int(0.15 * ph)),
              (int(cx + bw * 0.2), y0 + int(0.15 * ph)), (bx + bw, y0 + int(0.3 * ph))], base)
        rect(int(cx - bw * 0.2), y0 + int(0.06 * ph), int(bw * 0.4), int(0.1 * ph), base)
        rect(int(cx - bw * 0.24), y0, int(bw * 0.48), int(0.08 * ph), accent)
        cylinder_shade(bx, y0, bw, ph)
        label_box = (bx, y0 + int(0.45 * ph), bw, int(0.3 * ph))
    elif shape == "can":
        bw = int(pw * 0.7); bx = int(cx - bw / 2)
        rect(bx, y0 + int(0.04 * ph), bw, int(0.92 * ph), base)
        cv2.ellipse(mask, (int(cx), y0 + int(0.04 * ph)), (bw // 2, int(0.04 * ph)), 0, 0, 360, 255, -1)
        cv2.ellipse(color, (int(cx), y0 + int(0.04 * ph)), (bw // 2, int(0.04 * ph)), 0, 0, 360,
                    tuple(float(c) for c in (0.8 * base + 50).clip(0, 255)), -1)
        cv2.ellipse(mask, (int(cx), y0 + int(0.96 * ph)), (bw // 2, int(0.04 * ph)), 0, 0, 360, 255, -1)
        cv2.ellipse(color, (int(cx), y0 + int(0.96 * ph)), (bw // 2, int(0.04 * ph)), 0, 0, 360,
                    tuple(float(c) for c in base), -1)
        cylinder_shade(bx, y0, bw, ph)
        label_box = (bx, y0 + int(0.3 * ph), bw, int(0.4 * ph))
    elif shape == "mug":
        bw = int(pw * 0.72); bx = x0
        rect(bx, y0, bw, ph, base)
        hw_ = int(pw * 0.26)
        cv2.ellipse(mask, (bx + bw, int(y0 + ph * 0.45)), (hw_, int(ph * 0.25)), 0, -90, 90, 255, int(0.07 * pw))
        cv2.ellipse(color, (bx + bw, int(y0 + ph * 0.45)), (hw_, int(ph * 0.25)), 0, -90, 90,
                    tuple(float(c) for c in base), int(0.07 * pw))
        cylinder_shade(bx, y0, bw, ph)
        label_box = (bx + int(0.15 * bw), y0 + int(0.3 * ph), int(0.6 * bw), int(0.35 * ph))
    elif shape == "ball":
        r = min(pw, ph) // 2
        cv2.circle(mask, (int(cx), int(cy)), r, 255, -1)
        cv2.circle(color, (int(cx), int(cy)), r, tuple(float(c) for c in base), -1)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dd = np.sqrt((xx - (cx - 0.35 * r)) ** 2 + (yy - (cy - 0.35 * r)) ** 2) / (1.6 * r)
        shade = np.where(mask > 0, (1.25 - 0.75 * dd).clip(0.35, 1.3), shade).astype(np.float32)
        label_box = None
    elif shape == "shoe":
        sole_h = int(0.16 * ph)
        rect(x0, y0 + ph - sole_h, pw, sole_h, accent, 0.95)
        poly([(x0, y0 + ph - sole_h), (x0 + int(0.05 * pw), y0 + int(0.45 * ph)),
              (x0 + int(0.35 * pw), y0 + int(0.25 * ph)), (x0 + int(0.55 * pw), y0 + int(0.05 * ph)),
              (x0 + int(0.75 * pw), y0), (x0 + int(0.95 * pw), y0 + int(0.35 * ph)),
              (x0 + pw, y0 + ph - sole_h)], base, 1.0)
        for i in range(4):
            lx = x0 + int((0.42 + 0.1 * i) * pw)
            cv2.line(color, (lx, y0 + int((0.42 - 0.07 * i) * ph)), (lx + int(0.08 * pw), y0 + int((0.38 - 0.07 * i) * ph)),
                     (240, 240, 240), max(2, int(0.012 * pw)))
        label_box = None
    elif shape == "tshirt":
        s = 0.22
        poly([(x0 + int(0.3 * pw), y0), (x0 + int(0.42 * pw), y0 + int(0.06 * ph)),
              (x0 + int(0.58 * pw), y0 + int(0.06 * ph)), (x0 + int(0.7 * pw), y0),
              (x0 + pw, y0 + int(s * ph)), (x0 + int(0.86 * pw), y0 + int(0.36 * ph)),
              (x0 + int(0.76 * pw), y0 + int(0.3 * ph)), (x0 + int(0.76 * pw), y0 + ph),
              (x0 + int(0.24 * pw), y0 + ph), (x0 + int(0.24 * pw), y0 + int(0.3 * ph)),
              (x0 + int(0.14 * pw), y0 + int(0.36 * ph)), (x0, y0 + int(s * ph))], base)
        label_box = (x0 + int(0.38 * pw), y0 + int(0.3 * ph), int(0.24 * pw), int(0.2 * ph))
    else:  # bag
        hh = int(0.28 * ph)
        poly([(x0 + int(0.08 * pw), y0 + hh), (x0 + int(0.92 * pw), y0 + hh), (x0 + pw, y0 + ph), (x0, y0 + ph)], base)
        cv2.ellipse(mask, (int(cx), y0 + hh), (int(0.25 * pw), hh), 0, 180, 360, 255, max(3, int(0.035 * pw)))
        cv2.ellipse(color, (int(cx), y0 + hh), (int(0.25 * pw), hh), 0, 180, 360,
                    tuple(float(c) for c in accent), max(3, int(0.035 * pw)))
        label_box = (x0 + int(0.3 * pw), y0 + int(0.5 * ph), int(0.4 * pw), int(0.25 * ph))

    # surface texture inside the product
    texture = rng.choice(["plain", "stripes", "fabric", "checker"], p=[0.35, 0.25, 0.25, 0.15])
    tex = np.ones((H, W), np.float32)
    if texture == "stripes":
        yy = np.arange(H, dtype=np.float32)[:, None]
        tex = tex * (1 + 0.12 * np.sign(np.sin(yy / (side * rng.uniform(0.01, 0.03)))))
    elif texture == "fabric":
        n = rng.normal(0, 1, (H // 4, W // 4)).astype(np.float32)
        n = cv2.resize(cv2.GaussianBlur(n, (3, 3), 0), (W, H), interpolation=cv2.INTER_CUBIC)
        tex = tex * (1 + 0.08 * n)
    elif texture == "checker":
        cell = int(side * rng.uniform(0.03, 0.06))
        yy, xx = np.mgrid[0:H, 0:W]
        tex = tex * (1 + 0.1 * (((yy // cell + xx // cell) % 2) * 2 - 1))
    # printed label with "text" lines and a logo
    if label_box is not None and rng.random() < 0.8:
        lx, ly, lw, lh = label_box
        lab_col = tuple(float(c) for c in _random_color(rng, light_prob=0.4))
        region = np.zeros((H, W), np.uint8)
        cv2.rectangle(region, (lx, ly), (lx + lw, ly + lh), 255, -1)
        region &= mask
        color[region > 0] = lab_col
        ink = tuple(float(c) for c in (np.array(lab_col) * 0.25))
        for i in range(int(rng.integers(2, 5))):
            ty = ly + int(lh * (0.25 + 0.18 * i))
            cv2.rectangle(color, (lx + int(0.1 * lw), ty), (lx + int(lw * rng.uniform(0.5, 0.9)), ty + max(2, int(0.06 * lh))), ink, -1)
        cv2.circle(color, (lx + int(0.82 * lw), ly + int(0.3 * lh)), max(3, int(0.1 * lh)), ink, -1)

    # top-to-bottom key light
    yy = np.linspace(1.06, 0.92, H, dtype=np.float32)[:, None]
    product = np.clip(color * (shade * tex * yy)[..., None], 0, 255)

    # background: near-white with a very faint vignette, plus a soft contact shadow
    bg_level = rng.uniform(246, 255)
    canvas = np.full((H, W, 3), bg_level, np.float32)
    shadow = np.zeros((H, W), np.float32)
    ys, xs = np.nonzero(mask)
    bottom = int(ys.max()) if len(ys) else H // 2
    cv2.ellipse(shadow, (int(cx), min(bottom, H - 2)), (int(pw * 0.5), max(4, int(ph * 0.05))), 0, 0, 360, 1.0, -1)
    k = int(side * 0.06) | 1
    shadow = cv2.GaussianBlur(shadow, (k, k), 0) * rng.uniform(0.12, 0.3)
    canvas *= (1 - shadow)[..., None]
    alpha_hi = (mask > 0).astype(np.float32)
    canvas = canvas * (1 - alpha_hi[..., None]) + product * alpha_hi[..., None]

    rgb = cv2.resize(canvas, (W // ss, H // ss), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha_hi, (W // ss, H // ss), interpolation=cv2.INTER_AREA)
    return np.clip(rgb, 0, 255).astype(np.uint8), alpha.astype(np.float32), shape


# ======================================================================
# Degradations (one controlled defect each)
# ======================================================================
def _jpeg_encode(img: np.ndarray, quality: int) -> bytes:
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return enc.tobytes()


def mild_variation(img, alpha, rng):
    out = img.astype(np.float32) * rng.uniform(0.96, 1.04)
    sigma_n = rng.uniform(0, 2.0)
    out = out + rng.normal(0, sigma_n, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    blur = rng.uniform(0, 0.6)
    if blur > 0.2:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    return out, alpha, {"brightness_gain": "0.96-1.04", "noise_sigma": round(sigma_n, 2), "blur_sigma": round(blur, 2)}


def blur(img, alpha, rng):
    kind = str(rng.choice(["gaussian", "motion", "defocus"]))
    if kind == "gaussian":
        s = rng.uniform(2.0, 5.0)
        return cv2.GaussianBlur(img, (0, 0), s), alpha, {"type": kind, "sigma": round(s, 2)}
    if kind == "motion":
        length = int(rng.integers(11, 27))
        angle = rng.uniform(0, 180)
        k = np.zeros((length, length), np.float32)
        k[length // 2, :] = 1
        rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
        k = cv2.warpAffine(k, rot, (length, length))
        k /= max(k.sum(), 1e-6)
        return cv2.filter2D(img, -1, k), alpha, {"type": kind, "length": length, "angle": round(angle, 1)}
    r = int(rng.integers(4, 9))
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    cv2.circle(k, (r, r), r, 1.0, -1)
    k /= k.sum()
    return cv2.filter2D(img, -1, k), alpha, {"type": kind, "radius": r}


def downscale(img, alpha, rng):
    h, w = img.shape[:2]
    target = int(rng.integers(140, 430))
    s = target / min(h, w)
    size = (max(1, int(w * s)), max(1, int(h * s)))
    return (cv2.resize(img, size, interpolation=cv2.INTER_AREA),
            cv2.resize(alpha, size, interpolation=cv2.INTER_AREA), {"min_side": target})


def lighting(img, alpha, rng):
    kind = str(rng.choice(["underexposed", "overexposed", "low_contrast"]))
    f = img.astype(np.float32) / 255.0
    if kind == "underexposed":
        gain, gamma = rng.uniform(0.25, 0.5), rng.uniform(1.3, 2.0)
        out = (f ** gamma) * gain
        p = {"type": kind, "gain": round(gain, 2), "gamma": round(gamma, 2)}
    elif kind == "overexposed":
        gamma, lift = rng.uniform(0.25, 0.5), rng.uniform(0.12, 0.3)
        out = f ** gamma + lift
        p = {"type": kind, "gamma": round(gamma, 2), "lift": round(lift, 2)}
    else:
        a, m = rng.uniform(0.22, 0.42), rng.uniform(0.4, 0.75)
        out = (f - f.mean()) * a + m
        p = {"type": kind, "contrast_gain": round(a, 2), "mean": round(m, 2)}
    return np.clip(out * 255, 0, 255).astype(np.uint8), alpha, p


def noise(img, alpha, rng):
    kind = str(rng.choice(["gaussian", "salt_pepper", "speckle"]))
    f = img.astype(np.float32)
    if kind == "gaussian":
        s = rng.uniform(12, 35)
        out = f + rng.normal(0, s, f.shape)
        p = {"type": kind, "sigma": round(s, 1)}
    elif kind == "salt_pepper":
        amount = rng.uniform(0.01, 0.05)
        out = f.copy()
        u = rng.random(f.shape[:2])
        out[u < amount / 2] = 0
        out[u > 1 - amount / 2] = 255
        p = {"type": kind, "amount": round(amount, 3)}
    else:
        s = rng.uniform(0.15, 0.35)
        out = f + f * rng.normal(0, s, f.shape)
        p = {"type": kind, "sigma": round(s, 2)}
    return np.clip(out, 0, 255).astype(np.uint8), alpha, p


def _background_texture(rng, h, w) -> tuple[np.ndarray, str]:
    kind = str(rng.choice(["solid_colour", "grey", "gradient", "texture", "clutter"]))
    if kind == "solid_colour":
        hsv = np.array([[[rng.integers(0, 180), rng.integers(90, 255), rng.integers(90, 240)]]], np.uint8)
        col = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)
        return np.broadcast_to(col, (h, w, 3)).copy(), kind
    if kind == "grey":
        return np.full((h, w, 3), rng.uniform(80, 185), np.float32), kind
    if kind == "gradient":
        c1, c2 = _random_color(rng, 0), _random_color(rng, 0)
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        return np.broadcast_to(c1 * (1 - t) + c2 * t, (h, w, 3)).copy(), kind
    if kind == "texture":  # wood/fabric-like
        base = _random_color(rng, 0)
        n = rng.normal(0, 1, (max(h // 8, 2), max(w // 2, 2))).astype(np.float32)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        stripes = np.sin(np.arange(h, dtype=np.float32)[:, None] / rng.uniform(4, 12) + 3 * n)
        return np.clip(base * (1 + 0.18 * stripes[..., None]), 0, 255), kind
    canvas = np.full((h, w, 3), rng.uniform(200, 250), np.float32)  # clutter: room-like scene
    for _ in range(int(rng.integers(8, 20))):
        col = tuple(float(c) for c in _random_color(rng, 0))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.rectangle(canvas, (x, y), (x + int(rng.integers(20, w // 3)), y + int(rng.integers(20, h // 3))), col, -1)
        else:
            cv2.circle(canvas, (x, y), int(rng.integers(10, min(h, w) // 6)), col, -1)
    return canvas, kind


def background(img, alpha, rng):
    h, w = img.shape[:2]
    bg, kind = _background_texture(rng, h, w)
    a = alpha[..., None]
    out = img.astype(np.float32) * a + bg * (1 - a)
    return np.clip(out, 0, 255).astype(np.uint8), alpha, {"type": kind}


def positioning(img, alpha, rng):
    """Move/scale the product using its ground-truth mask so the defect is guaranteed to exist."""
    h, w = img.shape[:2]
    ys, xs = np.nonzero(alpha > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    kind = str(rng.choice(["off_centre_cropped", "too_small", "too_large"]))
    if kind == "off_centre_cropped":           # 20-50% of the product pushed outside the frame
        frac = rng.uniform(0.2, 0.5)
        if rng.random() < 0.5:
            dx = (w + frac * bw) - x1
        else:
            dx = -frac * bw - x0
        dy = rng.uniform(-0.1, 0.1) * h
        if rng.random() < 0.3:                  # sometimes also cut at top/bottom
            dy = (h + frac * bh) - y1 if rng.random() < 0.5 else -frac * bh - y0
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        p = {"type": kind, "outside_fraction": round(frac, 2)}
    elif kind == "too_small":                  # product box ends up covering < ~5% of the frame
        area = (bw * bh) / float(w * h)
        s = min(0.6, rng.uniform(0.55, 0.9) * np.sqrt(0.05 / max(area, 1e-6)))
        nx = rng.uniform(0.03 * w, max(0.03 * w, 0.97 * w - s * bw))
        ny = rng.uniform(0.03 * h, max(0.03 * h, 0.97 * h - s * bh))
        M = np.float32([[s, 0, nx - s * x0], [0, s, ny - s * y0]])
        p = {"type": kind, "scale": round(float(s), 2)}
    else:                                      # zoomed in until the product overflows the frame
        s = min(3.5, max(rng.uniform(1.3, 1.8), 1.12 / max(bw / w, bh / h)))
        M = np.float32([[s, 0, w / 2 - s * cx], [0, s, h / 2 - s * cy]])
        p = {"type": kind, "scale": round(float(s), 2)}
    bgc = tuple(int(v) for v in np.median(img[:4].reshape(-1, 3), axis=0))
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bgc)
    a = cv2.warpAffine(alpha, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, a, p


DEGRADATIONS = {
    "mild_variation": mild_variation, "blur": blur, "downscale": downscale, "lighting": lighting,
    "noise": noise, "background": background, "positioning": positioning,
}


# ======================================================================
# Building the dataset on disk
# ======================================================================
def _load_raw_bases(raw_dir: Path) -> list[BaseImage]:
    """User-supplied clean white-background product photos (optional)."""
    from modules.image_loader import load_image_path, ImageLoadError
    from modules.preprocessing import resize_keep_aspect
    from modules.segmentation import segment_border_model

    bases = []
    if not raw_dir.exists():
        return bases
    for path in sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS):
        try:
            rgb = load_image_path(path).rgb
        except ImageLoadError as exc:
            print(f"  skipped {path.name}: {exc}")
            continue
        rgb, _ = resize_keep_aspect(rgb, 800)
        seg = segment_border_model(rgb)
        if not seg.success:
            print(f"  skipped {path.name}: segmentation failed ({seg.message})")
            continue
        alpha = cv2.GaussianBlur(seg.mask.astype(np.float32) / 255.0, (3, 3), 0)
        bases.append(BaseImage(f"raw_{path.stem}", rgb, alpha, "raw", "photo"))
    return bases


def build_dataset(out_dir: Path, labels_csv: Path, n_bases: int = 180, seed: int = 42,
                  raw_dir: Path | None = None) -> pd.DataFrame:
    """Render bases, apply one defect per class, save images/masks/references and labels.csv."""
    rng = np.random.default_rng(seed)
    images_dir, masks_dir, ref_dir = out_dir / "images", out_dir / "masks", out_dir / "reference"
    for d in (images_dir, masks_dir, ref_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    bases: list[BaseImage] = []
    for i in range(n_bases):
        hw = CANVAS_SIZES[int(rng.integers(0, len(CANVAS_SIZES)))]
        shape = SHAPES[i % len(SHAPES)]
        rgb, alpha, shape = render_product(rng, hw, shape)
        bases.append(BaseImage(f"syn_{i:04d}", rgb, alpha, "synthetic", shape))
    if raw_dir is not None:
        raw = _load_raw_bases(raw_dir)
        print(f"Loaded {len(raw)} raw base images from {raw_dir}")
        bases.extend(raw)

    rows = []
    for b in bases:
        cv2.imwrite(str(ref_dir / f"{b.base_id}.png"), cv2.cvtColor(b.rgb, cv2.COLOR_RGB2BGR))
        for label in LABELS:
            deg = DEGRADATION_FOR_LABEL[label]
            img, alpha, params = DEGRADATIONS[deg](b.rgb, b.alpha, rng)
            image_id = f"{b.base_id}__{deg}"
            img_path = images_dir / f"{image_id}.jpg"
            mask_path = masks_dir / f"{image_id}.png"
            img_path.write_bytes(_jpeg_encode(img, int(rng.integers(88, 96))))
            cv2.imwrite(str(mask_path), ((alpha > 0.5) * 255).astype(np.uint8))
            rows.append({
                "image_id": image_id,
                "filepath": img_path.relative_to(labels_csv.parent).as_posix(),
                "mask_path": mask_path.relative_to(labels_csv.parent).as_posix(),
                "reference_path": (ref_dir / f"{b.base_id}.png").relative_to(labels_csv.parent).as_posix(),
                "label": label, "base_id": b.base_id, "source": b.source, "product_shape": b.shape,
                "degradation": deg, "params": json.dumps(params), "width": img.shape[1], "height": img.shape[0],
            })
    df = pd.DataFrame(rows)
    df.to_csv(labels_csv, index=False)
    return df


def prepare_real_world_set(source_dir: Path, out_dir: Path, labels_csv: Path, n_images: int = 300,
                           seed: int = 42) -> pd.DataFrame:
    """Copy a random sample of real product photos taken on ordinary (non-studio) backgrounds.

    Source used in this project: the CC0 "clothing-dataset-small" by Alexey
    Grigorev (github.com/alexeygrigorev/clothing-dataset-small). The photos
    show garments on floors, beds and walls, i.e. NOT on a white studio
    background. They are weakly labelled "Background Issue": the expected
    outcome is that a compliance checker rejects them. Some photos may also
    have other defects (blur, lighting) that are not labelled.
    """
    files = sorted(p for p in source_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"No images found under {source_dir}")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(files), size=min(n_images, len(files)), replace=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rows = []
    for idx in sorted(pick):
        src = files[idx]
        dst = out_dir / f"{src.parent.name}_{src.stem[:8]}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        rows.append({"image_id": dst.stem, "filepath": dst.relative_to(labels_csv.parent).as_posix(),
                     "label": "Background Issue", "label_type": "weak (expected outcome)",
                     "garment_class": src.parent.name, "source": "clothing-dataset-small (CC0)"})
    df = pd.DataFrame(rows)
    df.to_csv(labels_csv, index=False)
    return df
