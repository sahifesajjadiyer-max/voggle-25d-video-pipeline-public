#!/usr/bin/env python3
"""Build and optionally render "The Great Emu War", an original Voggle-style short.

1932: the Australian government sends soldiers, two Lewis guns and ten thousand
rounds after twenty thousand emus in the wheat belt. The emus win.

Creates original illustrated plates (wheat belt at dusk, the emu herd, the army
camp, the gun emplacement, the rout, the finale), green-screen pose plates for
Major Meredith and an emu, espeak-ng narration, a bush-band underscore,
captions and a render-ready project.json. Pass --render to encode final.mp4 and
the QA contact sheet.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import scipy.io.wavfile as wavfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_project as rp
from build_demo_project import (
    SR,
    _BlendDraw,
    _espeak_path,
    _font,
    _glow,
    _save,
    _tone,
    build_voice,
)

W, H = 1080, 1920


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

class _Direct:
    """Opaque drawing straight onto the plate (fast, no per-primitive compositing)."""

    def __init__(self, img):
        self._d = ImageDraw.Draw(img)

    @staticmethod
    def _fix(kw):
        for key in ("fill", "outline"):
            col = kw.get(key)
            if col is not None and len(col) == 3:
                kw[key] = tuple(col) + (255,)
        return kw

    def __getattr__(self, name):
        fn = getattr(self._d, name)

        def call(*args, **kwargs):
            return fn(*args, **self._fix(kwargs))

        return call


def _plate(stops):
    """Vertical gradient plate from (y_fraction, rgb) stops."""
    ys = np.array([s[0] for s in stops], np.float32) * H
    cols = np.array([s[1] for s in stops], np.float32)
    yy = np.arange(H, dtype=np.float32)
    col_rows = np.stack([np.interp(yy, ys, cols[:, c]) for c in range(3)], axis=1)
    arr = np.repeat(col_rows[:, None, :], W, axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGB").convert("RGBA")


def _lerp_col(a, b, t):
    return tuple(int(a[k] * (1.0 - t) + b[k] * t) for k in range(3))


def _gum_tree(d, x, base_y, height, color, flip=1):
    """Drooping eucalyptus silhouette."""
    trunk_w = max(3, int(height * 0.05))
    lean = 0.07 * height * flip
    top = (x + lean, base_y - height * 0.62)
    d.line([(x, base_y), (x + lean * 0.45, base_y - height * 0.34), top], fill=color, width=trunk_w)
    for i in range(5):
        p = i / 4.0
        bx = x + lean * (0.45 + 0.55 * p)
        by = base_y - height * (0.42 + 0.5 * p)
        for s in (-1, 1):
            for k in range(3):
                cx = bx + s * height * (0.11 + 0.13 * k) * (1.0 - 0.18 * p)
                cy = by + height * (0.02 + 0.06 * k)
                rx = height * (0.15 - 0.03 * k)
                ry = height * (0.055 - 0.012 * k)
                d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=color)


def _wheat_rows(d, y_start, y_end, rows, seed=7, far=(226, 176, 88), near=(92, 60, 22), p0=0.0, p1=1.0):
    """Perspective rows of ripe wheat between depth p0 and p1."""
    rng = np.random.default_rng(seed)
    far_c = np.array(far, np.float32)
    near_c = np.array(near, np.float32)
    for r in range(rows):
        p = p0 + (p1 - p0) * (r + 0.5) / max(1, rows)
        y = int(y_start + (y_end - y_start) * (p ** 1.5))
        stalk_h = int(34 + 168 * p)
        step = int(17 - 7 * p)
        col = tuple(int(v) for v in (far_c * (1.0 - p) + near_c * p))
        hi = tuple(min(255, int(v * 1.22)) for v in col)
        width = max(2, int(2 + 2.5 * p))
        x = int(rng.uniform(0, max(1, step)))
        while x < W:
            lean = float(rng.uniform(-1, 1)) * (4.0 + 14.0 * p)
            top_y = y - stalk_h + float(rng.uniform(-4, 4))
            tx = x + lean * 0.6
            d.line([(x, y), (tx, top_y)], fill=col, width=width)
            gw = max(2, int(2 + 5 * p))
            gh = max(4, int(8 + 16 * p))
            d.ellipse([tx - gw, top_y - gh, tx + gw, top_y + gh * 0.35], fill=hi)
            x += int(max(4, step + float(rng.uniform(-3, 3))))


def _wheatbelt(sky_stops, sun_xy, sun_glow, sun_disc, hill_col=(104, 68, 80), clouds=(),
               stars=0, tree_col=(84, 60, 74), horizon=1080, sun_r=72, trees=True, farm=True):
    """Shared outback backdrop: sunset sky, hills, gum trees, paddock fence."""
    img = _plate(sky_stops)
    _glow(img, sun_xy, 300, sun_glow, blur=150, alpha=150)
    _glow(img, sun_xy, 120, sun_disc, blur=46, alpha=210)
    if stars:
        rng = np.random.default_rng(5)
        b = _BlendDraw(img)
        for _ in range(stars):
            sx = int(rng.integers(0, W))
            sy = int(rng.integers(0, int(H * 0.40)))
            r = int(rng.integers(1, 3))
            b.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(255, 246, 220, int(rng.integers(60, 170))))
    if clouds:
        b = _BlendDraw(img)
        for cx, cy, cw, ch, col in clouds:
            b.ellipse([cx - cw // 2, cy - ch // 2, cx + cw // 2, cy + ch // 2], fill=col)
    d = _Direct(img)
    sx, sy = sun_xy
    d.ellipse([sx - sun_r, sy - sun_r, sx + sun_r, sy + sun_r], fill=sun_disc)
    d.polygon([(0, horizon - 30), (160, horizon - 96), (340, horizon - 58), (520, horizon - 116),
               (740, horizon - 66), (930, horizon - 104), (1080, horizon - 64), (1080, horizon + 50),
               (0, horizon + 50)], fill=hill_col)
    if trees:
        for tx, th, fl in [(96, 300, 1), (188, 220, -1), (936, 290, 1), (1024, 210, -1)]:
            _gum_tree(d, tx, horizon + 36, th, tree_col, flip=fl)
    if farm:
        d.rectangle([690, horizon - 66, 836, horizon + 12], fill=(70, 52, 56))
        d.polygon([(676, horizon - 62), (762, horizon - 108), (850, horizon - 62)], fill=(54, 40, 46))
        d.rectangle([736, horizon - 48, 768, horizon - 18], fill=(255, 204, 112))
        d.rectangle([794, horizon - 54, 818, horizon + 2], fill=(44, 32, 38))
    # Paddock fence.
    d.line([(0, horizon + 58), (W, horizon + 52)], fill=(74, 52, 44), width=4)
    d.line([(0, horizon + 84), (W, horizon + 78)], fill=(74, 52, 44), width=4)
    for x in range(28, W, 118):
        d.rectangle([x - 5, horizon + 34, x + 5, horizon + 98], fill=(60, 42, 36))
    return img


# ---------------------------------------------------------------------------
# Emu and officer artwork
# ---------------------------------------------------------------------------

_EMU_PAL = {
    "body": (84, 64, 48),
    "body_dark": (52, 38, 28),
    "body_hi": (128, 100, 70),
    "neck": (88, 68, 52),
    "neck_dark": (60, 44, 34),
    "leg": (126, 112, 94),
    "leg_dark": (74, 64, 54),
    "beak": (72, 64, 58),
    "beak_dark": (44, 38, 34),
}


def _emu(d, cx, ground_y, height, flip=1, palette=None, detail=True, run=False, eye=False):
    """Stylised emu: full shading (detail=True) or flat silhouette (detail=False)."""
    pal = palette or _EMU_PAL
    h = float(height)

    def P(dx, dy):
        return (cx + flip * dx * h, ground_y - dy * h)

    def box(dx, dy, rx, ry):
        x0, y0 = P(dx, dy)
        return [x0 - rx * h, y0 - ry * h, x0 + rx * h, y0 + ry * h]

    # Legs: long, scaly, three-toed.
    for side in (-1, 1):
        hip_dx = side * 0.07
        if run:
            foot_dx = 0.17 if side > 0 else -0.19
            foot_dy = 0.0 if side > 0 else 0.035
        else:
            foot_dx = hip_dx + side * 0.01
            foot_dy = 0.0
        knee = P((hip_dx + foot_dx) * 0.5 + (0.05 if run else side * 0.02), 0.23 + (0.05 if run else 0.0))
        ankle = P(foot_dx, 0.045 + foot_dy)
        foot = P(foot_dx, foot_dy)
        d.line([P(hip_dx, 0.50), knee, ankle], fill=pal["leg_dark"], width=max(3, int(h * 0.028)), joint="curve")
        d.line([P(hip_dx, 0.49), knee, ankle], fill=pal["leg"], width=max(2, int(h * 0.015)), joint="curve")
        for toe in (-0.04, 0.0, 0.055):
            d.line([foot, P(foot_dx + toe, foot_dy)], fill=pal["leg_dark"], width=max(3, int(h * 0.024)))
        # Feathered drumstick over the hip.
        d.ellipse(box(hip_dx, 0.455, 0.055, 0.085), fill=pal["body_dark"] if detail else pal["body"])

    # Shaggy tail feathers at the rear.
    for i in range(4):
        t = i / 3.0
        d.ellipse(box(-0.21 - 0.05 * t, 0.58 + 0.07 * t, 0.08, 0.036), fill=pal["body_dark"])

    # Body mass: overlapping feathered ellipses.
    body_dy = 0.60 + (0.02 if run else 0.0)
    d.ellipse(box(-0.02, body_dy, 0.215, 0.165), fill=pal["body"])
    d.ellipse(box(-0.09, body_dy + 0.015, 0.155, 0.15), fill=pal["body"])
    d.ellipse(box(0.07, body_dy + 0.035, 0.145, 0.14), fill=pal["body"])
    if detail:
        d.ellipse(box(-0.06, body_dy + 0.055, 0.13, 0.10), fill=pal["body_hi"])
        for i in range(12):
            a = 2.2 + i * 0.17
            fx = math.cos(a) * 0.17
            fy = body_dy - 0.02 + math.sin(a) * 0.13
            d.arc(box(fx, fy, 0.05, 0.03), 200, 340, fill=pal["body_dark"], width=max(2, int(h * 0.008)))

    # Neck: long and stretched forward when sprinting.
    head_dx = 0.155 + (0.085 if run else 0.0)
    head_dy = 0.915 - (0.02 if run else 0.0)
    neck_pts = [P(0.085, 0.72), P(0.105 + (0.05 if run else 0.0), 0.83), P(head_dx - 0.005, head_dy - 0.01)]
    d.line(neck_pts, fill=pal["neck_dark"], width=int(h * 0.078), joint="curve")
    d.line(neck_pts, fill=pal["neck"], width=int(h * 0.056), joint="curve")
    if detail:
        d.line([P(0.095, 0.74), P(head_dx - 0.02, head_dy - 0.06)], fill=pal["body_hi"],
               width=max(2, int(h * 0.015)))

    # Head and beak.
    d.ellipse(box(head_dx, head_dy, 0.05, 0.042), fill=pal["neck"])
    if detail:
        d.ellipse(box(head_dx - 0.01, head_dy + 0.014, 0.034, 0.024), fill=pal["body_hi"])
        for i in range(3):
            d.line([P(head_dx - 0.028 - 0.012 * i, head_dy + 0.035), P(head_dx - 0.05 - 0.016 * i, head_dy + 0.065)],
                   fill=pal["body_dark"], width=max(2, int(h * 0.01)))
    d.polygon([P(head_dx + 0.028, head_dy + 0.026), P(head_dx + 0.185, head_dy - 0.014),
               P(head_dx + 0.185, head_dy - 0.024), P(head_dx + 0.028, head_dy - 0.030)], fill=pal["beak"])
    d.line([P(head_dx + 0.04, head_dy - 0.026), P(head_dx + 0.18, head_dy - 0.020)], fill=pal["beak_dark"],
           width=max(2, int(h * 0.009)))
    if eye:
        ex, ey = P(head_dx + 0.012, head_dy + 0.004)
        er = max(2.0, h * 0.008)
        d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(250, 240, 214))


def make_emu():
    """Green-screen pose plate: an emu, tall and smug."""
    img = Image.new("RGBA", (720, 1100), (0, 255, 0, 255))
    d = _Direct(img)
    h = 940.0
    cx, ground = 340.0, 1084.0
    _emu(d, cx, ground, h, flip=1, detail=True)
    head_x = cx + 0.155 * h
    head_y = ground - 0.915 * h
    face = [
        [int(head_x - 0.021 * h), int(head_y - 0.006 * h)],
        [int(head_x + 0.021 * h), int(head_y - 0.006 * h)],
        [int(head_x + 0.019 * h), int(head_y + 0.030 * h)],
        int(0.012 * h),
    ]
    return img, face


def make_major():
    """Green-screen pose plate: Major Meredith, 1932, khaki and a slouch hat."""
    img = Image.new("RGBA", (720, 1100), (0, 255, 0, 255))
    d = _Direct(img)
    khaki = (150, 128, 82)
    khaki_dark = (106, 88, 54)
    khaki_light = (182, 158, 106)
    skin = (206, 154, 114)
    skin_dark = (162, 114, 82)
    boot = (56, 42, 32)
    leather = (92, 58, 32)
    brass = (206, 168, 84)
    felt = (112, 96, 60)
    felt_dark = (76, 64, 40)
    hair = (70, 50, 34)

    # Boots and breeches.
    d.ellipse([206, 980, 344, 1080], fill=boot)
    d.ellipse([376, 980, 514, 1080], fill=boot)
    d.rectangle([214, 980, 336, 1024], fill=(74, 56, 42))
    d.rectangle([384, 980, 506, 1024], fill=(74, 56, 42))
    d.polygon([(268, 720), (362, 720), (350, 1004), (232, 1004)], fill=khaki_dark)
    d.polygon([(358, 720), (452, 720), (488, 1004), (370, 1004)], fill=khaki_dark)
    d.line([(286, 760), (262, 986)], fill=(128, 108, 68), width=8)
    d.line([(432, 760), (456, 986)], fill=(128, 108, 68), width=8)

    # Shirt body, belt, pockets.
    d.polygon([(276, 400), (444, 400), (504, 782), (216, 782)], fill=khaki)
    d.polygon([(276, 400), (326, 400), (266, 782), (216, 782)], fill=khaki_dark)
    d.polygon([(394, 400), (444, 400), (504, 782), (454, 782)], fill=khaki_dark)
    d.polygon([(312, 396), (408, 396), (360, 500)], fill=(214, 198, 160))
    d.line([(318, 400), (360, 492), (402, 400)], fill=(190, 172, 132), width=6)
    for bx, by in [(342, 520), (342, 600), (342, 680)]:
        d.ellipse([bx - 9, by - 9, bx + 9, by + 9], fill=brass, outline=(120, 88, 30), width=2)
    for px in (276, 404):
        d.rectangle([px, 560, px + 42, 640], fill=khaki_light, outline=khaki_dark, width=4)
        d.line([(px, 596), (px + 42, 596)], fill=khaki_dark, width=4)
    d.polygon([(220, 720), (500, 720), (516, 792), (204, 792)], fill=leather)
    d.rectangle([330, 730, 392, 782], fill=brass, outline=(120, 88, 30), width=4)
    d.rectangle([344, 744, 378, 768], fill=(150, 118, 54))

    # Bandolier across the chest.
    d.polygon([(300, 404), (336, 404), (498, 724), (462, 724)], fill=(104, 70, 40))
    for i in range(7):
        t = (i + 0.6) / 7.5
        bx = 318 + (480 - 318) * t
        by = 420 + (712 - 420) * t
        d.rectangle([bx - 10, by - 16, bx + 10, by + 16], fill=(196, 160, 78), outline=(96, 68, 26), width=2)

    # Rolled sleeves, forearms, hands.
    d.polygon([(278, 420), (124, 706), (150, 884), (236, 916), (346, 572)], fill=khaki)
    d.polygon([(442, 420), (596, 706), (570, 884), (484, 916), (374, 572)], fill=khaki)
    d.polygon([(124, 700), (150, 852), (236, 884), (206, 716)], fill=khaki_light)
    d.polygon([(596, 700), (570, 852), (484, 884), (514, 716)], fill=khaki_light)
    d.ellipse([128, 858, 246, 972], fill=skin)
    d.ellipse([474, 858, 592, 972], fill=skin)
    d.ellipse([152, 892, 226, 960], fill=skin_dark)
    d.ellipse([494, 892, 568, 960], fill=skin_dark)

    # Epaulettes.
    d.ellipse([236, 390, 366, 456], fill=khaki_dark)
    d.ellipse([352, 390, 482, 456], fill=khaki_dark)
    d.rectangle([300, 412, 314, 438], fill=brass)
    d.rectangle([404, 412, 418, 438], fill=brass)

    # Neck, ears, head.
    d.rectangle([326, 344, 396, 432], fill=skin_dark)
    d.ellipse([282, 190, 438, 402], fill=skin)
    d.ellipse([256, 262, 296, 332], fill=skin)
    d.ellipse([424, 262, 464, 332], fill=skin)
    d.arc([256, 268, 296, 326], 80, 280, fill=skin_dark, width=4)
    d.arc([424, 268, 464, 326], 260, 100, fill=skin_dark, width=4)
    d.ellipse([282, 250, 308, 330], fill=hair)
    d.ellipse([412, 250, 438, 330], fill=hair)

    # Moustache, either side of the mouth.
    d.polygon([(288, 366), (336, 384), (334, 400), (282, 382)], fill=hair)
    d.polygon([(432, 366), (384, 384), (386, 400), (438, 382)], fill=hair)

    # Slouch hat: wide brim, crown, upturned right side, rising-sun badge.
    d.ellipse([150, 196, 570, 288], fill=felt_dark)
    d.ellipse([162, 190, 558, 272], fill=felt)
    d.ellipse([250, 74, 470, 232], fill=felt)
    d.ellipse([272, 92, 448, 206], fill=khaki_light)
    d.rectangle([238, 206, 482, 244], fill=felt_dark)
    d.polygon([(388, 254), (566, 236), (572, 176), (416, 190)], fill=felt_dark)
    d.polygon([(398, 240), (552, 224), (556, 186), (420, 196)], fill=felt)
    bx, by = 474, 214
    d.pieslice([bx - 26, by - 26, bx + 26, by + 26], 180, 360, fill=brass, outline=(122, 86, 30), width=3)
    for a_deg in range(160, 380, 22):
        a = math.radians(a_deg)
        d.line([(bx, by), (bx + math.cos(a) * 34, by + math.sin(a) * 34)], fill=brass, width=4)
    d.ellipse([bx - 9, by - 9, bx + 9, by + 9], fill=(150, 118, 54))
    # Thin chin strap hanging on the left cheek.
    d.line([(262, 286), (272, 352)], fill=felt_dark, width=5)

    return img, [[318, 290], [404, 290], [360, 356], 25]


# ---------------------------------------------------------------------------
# Background plates (1080x1920)
# ---------------------------------------------------------------------------

def make_wheat_dusk():
    img = _wheatbelt(
        [(0.00, (36, 28, 64)), (0.18, (92, 56, 88)), (0.34, (186, 94, 86)), (0.46, (246, 164, 88)),
         (0.56, (255, 205, 132)), (0.575, (198, 140, 68)), (0.62, (138, 96, 42)), (1.00, (56, 36, 16))],
        (742, 962), (255, 206, 130), (255, 242, 204),
        clouds=[(210, 640, 470, 54, (255, 176, 128, 70)), (760, 560, 520, 46, (255, 190, 140, 60)),
                (500, 760, 760, 40, (255, 208, 156, 66)), (900, 836, 420, 30, (250, 150, 112, 54)),
                (330, 864, 520, 28, (255, 226, 178, 50))],
        horizon=1096,
    )
    d = _Direct(img)
    _wheat_rows(d, 1160, 1950, 9, seed=11)
    return img


def make_emus_field():
    img = _wheatbelt(
        [(0.00, (60, 66, 112)), (0.16, (122, 108, 140)), (0.34, (222, 160, 116)), (0.46, (250, 190, 122)),
         (0.56, (255, 222, 162)), (0.575, (206, 160, 84)), (0.64, (150, 112, 52)), (1.00, (62, 42, 18))],
        (300, 900), (255, 226, 170), (255, 248, 220),
        hill_col=(128, 96, 96), tree_col=(108, 86, 94),
        clouds=[(560, 520, 620, 60, (255, 238, 210, 60)), (860, 700, 460, 40, (255, 244, 222, 52))],
        horizon=1100,
    )
    d = _Direct(img)
    _wheat_rows(d, 1160, 1950, 4, seed=13, p0=0.0, p1=0.35)
    rng = np.random.default_rng(23)
    herd = []
    for _ in range(20):
        depth = float(rng.uniform(0.10, 0.62))
        gy = 1210 + depth * 420
        hh = 104 + depth * 210
        cx = float(rng.uniform(30, W - 30))
        herd.append((gy, cx, hh, depth))
    herd.sort()
    for gy, cx, hh, depth in herd:
        col = _lerp_col((204, 164, 112), (66, 48, 34), depth)
        pal = {
            "body": col,
            "body_dark": tuple(int(v * 0.82) for v in col),
            "body_hi": tuple(min(255, int(v * 1.14)) for v in col),
            "neck": col,
            "neck_dark": tuple(int(v * 0.88) for v in col),
            "leg": tuple(int(v * 0.9) for v in col),
            "leg_dark": tuple(int(v * 0.66) for v in col),
            "beak": tuple(int(v * 0.78) for v in col),
            "beak_dark": tuple(int(v * 0.58) for v in col),
        }
        _emu(d, cx, gy, hh, flip=1 if rng.random() < 0.55 else -1, palette=pal,
             detail=False, eye=depth < 0.45)
    _wheat_rows(d, 1160, 1950, 6, seed=29, p0=0.52, p1=1.0)
    return img


def _tent(d, cx, apex_y, half_w, base_y):
    d.polygon([(cx - half_w, base_y), (cx, apex_y), (cx + half_w, base_y)], fill=(150, 130, 86))
    d.polygon([(cx, apex_y), (cx + half_w, base_y), (cx + half_w * 0.22, base_y)], fill=(112, 96, 62))
    d.line([(cx, apex_y), (cx, apex_y - 46)], fill=(74, 60, 40), width=8)
    for k in (-0.66, -0.34, 0.44, 0.74):
        d.line([(cx, apex_y + 26), (cx + half_w * k, base_y)], fill=(126, 108, 70), width=3)
    d.polygon([(cx - half_w * 0.32, base_y), (cx - half_w * 0.06, apex_y + (base_y - apex_y) * 0.34),
               (cx + half_w * 0.22, base_y)], fill=(30, 22, 18))
    d.polygon([(cx - half_w * 0.22, base_y), (cx - half_w * 0.02, apex_y + (base_y - apex_y) * 0.46),
               (cx + half_w * 0.10, base_y)], fill=(228, 146, 68))
    for s in (-1, 1):
        d.line([(cx + s * half_w * 0.16, apex_y + 44), (cx + s * half_w * 1.5, base_y + 26)],
               fill=(198, 178, 132), width=3)


def _flag(d, x, top_y, w=176, h=106):
    d.line([(x, top_y - 46), (x, top_y + 640)], fill=(64, 52, 42), width=9)
    pts = [(x, top_y), (x + w * 0.5, top_y + 7), (x + w, top_y - 2), (x + w, top_y + h - 4),
           (x + w * 0.5, top_y + h + 7), (x, top_y + h + 2)]
    d.polygon(pts, fill=(28, 46, 96))
    cw, ch = w * 0.46, h * 0.46
    d.polygon([(x, top_y), (x + cw, top_y + 5), (x + cw, top_y + ch + 2), (x, top_y + ch)], fill=(30, 58, 122))
    d.line([(x + 4, top_y + 4), (x + cw, top_y + ch)], fill=(236, 232, 224), width=9)
    d.line([(x + 4, top_y + ch), (x + cw, top_y + 4)], fill=(236, 232, 224), width=9)
    d.line([(x + 4, top_y + 6), (x + cw, top_y + ch)], fill=(196, 60, 60), width=4)
    d.line([(x + 4, top_y + ch), (x + cw, top_y + 6)], fill=(196, 60, 60), width=4)
    d.rectangle([x + cw * 0.5 - 10, top_y + 4, x + cw * 0.5 + 10, top_y + ch], fill=(236, 232, 224))
    d.rectangle([x, top_y + ch * 0.5 - 9, x + cw, top_y + ch * 0.5 + 9], fill=(236, 232, 224))
    d.rectangle([x + cw * 0.5 - 5, top_y + 4, x + cw * 0.5 + 5, top_y + ch], fill=(204, 62, 62))
    d.rectangle([x, top_y + ch * 0.5 - 4, x + cw, top_y + ch * 0.5 + 4], fill=(204, 62, 62))
    # Commonwealth star and the Southern Cross.
    d.ellipse([x + cw * 0.5 - 14, top_y + ch + 8, x + cw * 0.5 + 14, top_y + ch + 36], fill=(240, 236, 228))
    for sx, sy, sr in [(0.76, 16, 7), (0.82, 40, 6), (0.69, 52, 6), (0.86, 62, 5), (0.78, 84, 6)]:
        px, py = x + w * sx, top_y + sy
        d.ellipse([px - sr, py - sr, px + sr, py + sr], fill=(240, 236, 228))


def _lewis_gun(d, cx, cy, scale=1.0, flip=1):
    """Lewis gun on a tripod. (cx, cy) is the ground point under the mount."""
    steel = (62, 64, 70)
    steel_hi = (128, 138, 152)
    steel_dk = (34, 36, 42)
    wood = (110, 68, 36)
    wood_hi = (156, 102, 56)

    def P(x, y):
        return (cx + flip * x * scale, cy + y * scale)

    def rect(x0, y0, x1, y1, col):
        d.polygon([P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)], fill=col)

    w_leg = max(3, int(15 * scale))
    for dx, dy in [(-0.36, 0.02), (0.30, 0.02), (0.02, 0.10)]:
        d.line([P(0.0, -0.50), P(dx, dy)], fill=steel_dk, width=w_leg)
    d.line([P(-0.32, 0.0), P(0.26, 0.0)], fill=steel_dk, width=max(3, int(9 * scale)))
    # Stock, receiver, grip.
    d.polygon([P(-0.48, -0.66), P(-0.24, -0.71), P(-0.24, -0.55), P(-0.45, -0.53)], fill=wood)
    d.line([P(-0.46, -0.64), P(-0.25, -0.69)], fill=wood_hi, width=max(2, int(5 * scale)))
    rect(-0.26, -0.73, 0.06, -0.54, steel)
    d.line([P(-0.24, -0.715), P(0.06, -0.715)], fill=steel_hi, width=max(2, int(4 * scale)))
    d.polygon([P(-0.16, -0.54), P(-0.03, -0.54), P(-0.05, -0.37), P(-0.16, -0.37)], fill=wood)
    # Cooling shroud and vents.
    rect(0.06, -0.72, 0.47, -0.55, steel)
    d.line([P(0.07, -0.705), P(0.46, -0.705)], fill=steel_hi, width=max(2, int(4 * scale)))
    vs = max(3.0, 0.016 * scale)
    for k in range(6):
        px, py = P(0.11 + k * 0.062, -0.635)
        d.ellipse([px - vs, py - vs, px + vs, py + vs], fill=steel_dk)
    # Barrel and muzzle.
    rect(0.47, -0.68, 0.63, -0.59, steel_dk)
    mx, my = P(0.63, -0.635)
    ms = max(4.0, 0.026 * scale)
    d.ellipse([mx - ms, my - ms, mx + ms, my + ms], fill=(18, 18, 20))
    # Pan magazine.
    px, py = P(0.02, -0.845)
    rx, ry = 0.15 * scale, 0.056 * scale
    d.ellipse([px - rx, py - ry, px + rx, py + ry], fill=steel)
    d.ellipse([px - rx * 0.52, py - ry * 0.52, px + rx * 0.52, py + ry * 0.52], fill=steel_dk)
    d.arc([px - rx, py - ry, px + rx, py + ry], 200, 340, fill=steel_hi, width=max(2, int(4 * scale)))
    # Front sight.
    d.line([P(0.50, -0.72), P(0.50, -0.79)], fill=steel_dk, width=max(2, int(6 * scale)))


def make_camp():
    img = _wheatbelt(
        [(0.00, (30, 26, 56)), (0.18, (74, 52, 84)), (0.36, (152, 94, 90)), (0.50, (228, 148, 98)),
         (0.60, (250, 192, 130)), (0.63, (120, 92, 54)), (0.72, (80, 62, 36)), (1.00, (38, 28, 14))],
        (860, 1050), (255, 190, 120), (255, 228, 186),
        hill_col=(92, 62, 70), tree_col=(74, 54, 62), stars=36,
        clouds=[(430, 760, 620, 40, (255, 176, 122, 50))],
        horizon=1100, farm=False,
    )
    d = _Direct(img)
    _wheat_rows(d, 1124, 1360, 4, seed=5, p0=0.0, p1=0.22)
    # Ground of the camp paddock.
    d.rectangle([0, 1330, W, H], fill=(76, 59, 34))
    for i in range(90):
        gx = (i * 137) % W
        gy = 1340 + (i * 71) % 560
        d.line([(gx, gy), (gx + ((i % 5) - 2) * 6, gy - 26 - (i % 3) * 8)], fill=(64, 49, 28), width=3)
    # Flag pole, tent, crates.
    _flag(d, 986, 760, w=176, h=106)
    _tent(d, 540, 700, 330, 1300)
    for bx, by, bw, bh in [(760, 1120, 250, 170), (784, 990, 190, 132), (70, 1160, 210, 150)]:
        d.rectangle([bx, by, bx + bw, by + bh], fill=(146, 112, 62))
        d.rectangle([bx, by, bx + bw, by + 16], fill=(168, 132, 76))
        d.line([(bx, by + bh * 0.5), (bx + bw, by + bh * 0.5)], fill=(112, 84, 44), width=5)
        d.rectangle([bx + bw * 0.1, by + bh * 0.16, bx + bw * 0.26, by + bh * 0.46], fill=(112, 84, 44))
    d.text((806, 1150), "AMMO", font=_font(40), fill=(64, 46, 26))
    d.text((820, 1012), "RATIONS", font=_font(30), fill=(64, 46, 26))
    # A Lewis gun leaning by the crates.
    _lewis_gun(d, 900, 1330, scale=0.62, flip=-1)
    # Campfire ring.
    for fx in range(392, 700, 26):
        d.ellipse([fx, 1400, fx + 34, 1436], fill=(74, 62, 54))
    # Warm lantern light spilling from the tent door.
    _glow(img, (540, 1180), 210, (255, 170, 80), blur=110, alpha=120)
    _glow(img, (540, 1250), 90, (255, 206, 130), blur=40, alpha=170)
    d = _Direct(img)
    d.polygon([(492, 1444), (540, 1330), (588, 1444)], fill=(255, 160, 60))
    d.polygon([(508, 1444), (540, 1366), (572, 1444)], fill=(255, 214, 120))
    d.rectangle([400, 1440, 690, 1462], fill=(58, 44, 36))
    return img


def make_gun_closeup():
    img = _wheatbelt(
        [(0.00, (44, 34, 70)), (0.18, (104, 66, 92)), (0.32, (196, 104, 88)), (0.42, (246, 168, 96)),
         (0.50, (255, 208, 138)), (0.56, (176, 124, 62)), (0.70, (120, 88, 42)), (1.00, (54, 36, 16))],
        (250, 830), (255, 210, 140), (255, 240, 200),
        hill_col=(108, 74, 82), tree_col=(88, 64, 72), horizon=880, farm=False,
    )
    img = img.filter(ImageFilter.GaussianBlur(7))
    # Bokeh from the low sun.
    b = _BlendDraw(img)
    for cx, cy, r, col in [(210, 780, 130, (255, 196, 120, 80)), (820, 620, 170, (255, 214, 150, 60)),
                           (620, 860, 110, (255, 176, 110, 70)), (960, 900, 130, (220, 150, 100, 56)),
                           (120, 980, 90, (255, 226, 176, 50))]:
        b.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    d = _Direct(img)
    # Dry grass in front.
    _wheat_rows(d, 980, 1700, 5, seed=41)
    # Two Lewis guns on their tripods, pointed at the wheat.
    _lewis_gun(d, 296, 1010, scale=1.05, flip=1)
    _lewis_gun(d, 796, 1078, scale=0.94, flip=-1)
    # Ammunition crate and a hanging belt of rounds.
    d.rectangle([430, 988, 660, 1090], fill=(140, 108, 60))
    d.rectangle([430, 988, 660, 1004], fill=(166, 130, 76))
    d.line([(430, 1040), (660, 1040)], fill=(108, 82, 42), width=5)
    d.text((470, 1010), "10,000 RDS", font=_font(34), fill=(60, 44, 26))
    for i in range(9):
        bx = 500 + i * 17
        by = 1094 + (i % 3) * 6
        d.rectangle([bx, by, bx + 9, by + 26], fill=(206, 170, 88))
        d.ellipse([bx - 1, by - 8, bx + 10, by + 4], fill=(196, 152, 72))
    return img


def make_emus_scatter():
    img = _wheatbelt(
        [(0.00, (48, 38, 72)), (0.18, (110, 70, 92)), (0.36, (200, 108, 88)), (0.48, (246, 170, 98)),
         (0.56, (255, 206, 136)), (0.60, (172, 126, 64)), (0.72, (120, 88, 42)), (1.00, (54, 36, 16))],
        (800, 920), (255, 208, 136), (255, 238, 196),
        hill_col=(112, 74, 80), tree_col=(90, 64, 70),
        clouds=[(300, 620, 560, 46, (255, 184, 132, 54)), (820, 700, 480, 36, (255, 200, 150, 48))],
        horizon=1060,
    )
    d = _Direct(img)
    _wheat_rows(d, 1120, 1950, 5, seed=17, p0=0.0, p1=0.3)
    # Dust kicked up by the running herd.
    b = _BlendDraw(img)
    for cx, cy, rx, ry, col in [(220, 1080, 260, 90, (238, 206, 160, 70)), (760, 1130, 300, 100, (238, 206, 160, 60)),
                                (500, 1200, 420, 120, (226, 190, 146, 50))]:
        b.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
    d = _Direct(img)
    # Emus bolting across the paddock.
    for cx, gy, hh, fl in [(150, 1120, 250, 1), (470, 1090, 210, 1), (860, 1130, 260, -1), (640, 1180, 300, -1)]:
        pal = {k: v for k, v in _EMU_PAL.items()}
        _emu(d, cx, gy, hh, flip=fl, palette=pal, detail=False, run=True, eye=True)
    # Feathers and spent casings in the air.
    rng = np.random.default_rng(31)
    for _ in range(26):
        fx = float(rng.uniform(40, W - 40))
        fy = float(rng.uniform(700, 1300))
        fl = float(rng.uniform(16, 34))
        d.line([(fx, fy), (fx + fl, fy - fl * 0.4)], fill=(232, 214, 180), width=4)
        d.line([(fx + fl, fy - fl * 0.4), (fx + fl * 1.5, fy + fl * 0.2)], fill=(212, 190, 154), width=3)
    for _ in range(22):
        cx = float(rng.uniform(60, W - 60))
        cy = float(rng.uniform(900, 1400))
        d.rectangle([cx, cy, cx + 16, cy + 8], fill=(206, 170, 88))
    _wheat_rows(d, 1120, 1950, 6, seed=37, p0=0.55, p1=1.0)
    return img


def make_finale():
    img = _plate([
        (0.00, (58, 44, 96)), (0.16, (140, 84, 104)), (0.32, (232, 138, 92)), (0.46, (255, 190, 116)),
        (0.56, (255, 228, 158)), (0.585, (232, 176, 84)), (0.70, (176, 124, 52)), (1.00, (70, 46, 18)),
    ])
    _glow(img, (540, 980), 420, (255, 206, 120), blur=190, alpha=170)
    _glow(img, (540, 980), 150, (255, 240, 190), blur=60, alpha=220)
    # Sunburst rays.
    b = _BlendDraw(img)
    for i in range(14):
        a0 = math.radians(i * (360.0 / 14.0) - 6)
        a1 = a0 + math.radians(10)
        b.polygon([(540, 980), (540 + math.cos(a0) * 1500, 980 + math.sin(a0) * 1500),
                   (540 + math.cos(a1) * 1500, 980 + math.sin(a1) * 1500)], fill=(255, 226, 158, 26))
    d = _Direct(img)
    d.ellipse([432, 872, 648, 1088], fill=(255, 246, 208))
    d.polygon([(0, 1080), (170, 1010), (350, 1050), (540, 996), (760, 1044), (940, 1006), (1080, 1046),
               (1080, 1140), (0, 1140)], fill=(148, 100, 78))
    for tx, th, fl in [(120, 260, 1), (962, 250, -1)]:
        _gum_tree(d, tx, 1128, th, (118, 84, 78), flip=fl)
    # The emus hold the paddock: backlit silhouettes on the rise.
    for cx, gy, hh, fl in [(250, 1108, 280, 1), (828, 1112, 250, -1)]:
        _emu(d, cx, gy, hh, flip=fl, palette={
            "body": (72, 50, 34), "body_dark": (52, 36, 24), "body_hi": (128, 92, 56),
            "neck": (78, 54, 38), "neck_dark": (56, 38, 26),
            "leg": (96, 70, 44), "leg_dark": (62, 44, 28),
            "beak": (70, 54, 40), "beak_dark": (46, 34, 24),
        }, detail=False, eye=True)
    _wheat_rows(d, 1130, 1950, 10, seed=53, far=(248, 206, 118), near=(92, 60, 22))
    return img


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def build_bush_tune(total_sec, out_path):
    """Original bush-band underscore: didgeridoo drone, stick clicks, fife lead."""
    tempo = 104.0
    beat = 60.0 / tempo
    buf = np.zeros(int(total_sec * SR) + SR, dtype=np.float32)

    def add(start, tone):
        i0 = int(start * SR)
        i1 = min(len(buf), i0 + len(tone))
        if i0 < len(buf) and i1 > i0:
            buf[i0:i1] += tone[: i1 - i0]

    drone_notes = [65.41, 65.41, 73.42, 65.41, 87.31, 65.41, 73.42, 98.00]
    melody = [392.00, 466.16, 523.25, 466.16, 392.00, 349.23, 311.13, 349.23,
              392.00, 523.25, 622.25, 523.25, 466.16, 392.00, 349.23, 0.0]

    total_beats = int(math.ceil(total_sec / beat)) + 2
    for b in range(total_beats):
        t0 = b * beat
        add(t0, _tone(drone_notes[b % len(drone_notes)], beat * 1.7, 0.24, "bass"))
        add(t0 + beat * 0.5, _tone(175, 0.07, 0.10, "snare"))
        for half in range(2):
            note = melody[(b * 2 + half) % len(melody)]
            if note > 0:
                add(t0 + half * beat / 2.0, _tone(note, beat * 0.46, 0.15, "fife"))
        if b % 4 == 3:
            add(t0 + beat * 0.5, _tone(232, 0.12, 0.16, "snare"))

    buf = buf[: int(total_sec * SR)]
    peak = float(np.max(np.abs(buf))) + 1e-6
    buf = buf / peak * 0.72
    fade = min(len(buf), int(0.12 * SR))
    buf[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    buf[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    pcm = np.clip(buf * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(out_path, SR, np.stack([pcm, pcm], axis=-1))
    return out_path


def _resolve_voice(preferred="en-au+m3", fallback="en-us+m3"):
    """Use an Australian narrator when espeak-ng has the voice, else the proven default."""
    espeak = _espeak_path()
    tmp = os.path.join(tempfile.gettempdir(), "emu_voice_test.wav")
    for voice in (preferred, fallback):
        try:
            res = subprocess.run([espeak, "-v", voice, "-w", tmp, "G'day."],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode == 0 and os.path.getsize(tmp) > 1000:
                return voice
        except Exception:
            pass
    return fallback


# ---------------------------------------------------------------------------
# Storyboard
# ---------------------------------------------------------------------------

STORY = [
    {
        "text": "Australia. 1932.",
        "scene": "wheat_dusk.png", "bg_motion": "zoom_in", "transition": None,
        "particles": "dust", "sepia": 0.12,
        "gap_before": 0.30, "gap_after": 0.26,
        "actors": [{"id": "major", "cx": 762, "cy": 1320, "scale": 0.70, "mood": "deadpan",
                    "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.25}],
        "sfx": [{"kind": "whoosh", "offset": 0.0, "gain_db": -9.0}],
    },
    {
        "text": "Twenty thousand emus walked into the wheat.",
        "scene": "emus_field.png", "bg_motion": "pan_right", "transition": "zoom_blur",
        "particles": "dust", "sepia": 0.07,
        "gap_before": 0.22, "gap_after": 0.22,
        "actors": [
            {"id": "emu", "cx": 282, "cy": 1350, "scale": 0.80, "mood": "deadpan",
             "speaking": False, "motion": "walk_hop", "enter_pop": True, "look_dx": 0.35},
            {"id": "emu", "cx": 820, "cy": 1360, "scale": 0.72, "mood": "smug",
             "speaking": False, "motion": "walk_hop", "enter_pop": True, "look_dx": -0.3, "flip_x": True},
        ],
        "sfx": [{"kind": "pop", "offset": 0.02, "gain_db": -8.0}],
    },
    {
        "text": "The government declared war on birds.",
        "scene": "camp.png", "bg_motion": "pan_left", "transition": "whip_pan",
        "light_rays": True, "sepia": 0.05,
        "gap_before": 0.22, "gap_after": 0.22,
        "actors": [
            {"id": "major", "cx": 266, "cy": 1330, "scale": 0.72, "mood": "angry",
             "speaking": True, "motion": "talk_bounce", "enter_pop": True, "look_dx": 0.35},
            {"id": "emu", "cx": 814, "cy": 1350, "scale": 0.76, "mood": "deadpan",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.3, "flip_x": True},
        ],
        "sfx": [{"kind": "thud", "offset": 0.25, "gain_db": -8.0}],
    },
    {
        "text": "Two machine guns. Ten thousand rounds.",
        "scene": "gun_closeup.png", "bg_motion": "zoom_in", "transition": "whip_pan",
        "sepia": 0.04,
        "gap_before": 0.22, "gap_after": 0.24,
        "actors": [
            {"id": "major", "cx": 262, "cy": 1440, "scale": 0.66, "mood": "smug",
             "speaking": True, "motion": "talk_bounce", "enter_pop": True, "look_dx": 0.3},
            {"id": "emu", "cx": 806, "cy": 1450, "scale": 0.66, "mood": "panic",
             "speaking": False, "motion": "panic_tremble", "enter_pop": True, "look_dx": -0.35,
             "flip_x": True, "sweat_drop": True},
        ],
        "sfx": [{"kind": "clink", "offset": 0.15, "gain_db": -9.0},
                {"kind": "ding", "offset": 0.80, "gain_db": -10.0}],
    },
    {
        "text": "The emus looked at the guns and ran.",
        "scene": "emus_scatter.png", "bg_motion": "zoom_in", "transition": "whip_pan",
        "particles": "dust", "speed_lines": True, "impact_shake": True, "sepia": 0.06,
        "gap_before": 0.24, "gap_after": 0.22,
        "actors": [
            {"id": "emu", "cx": 286, "cy": 1350, "scale": 0.80, "mood": "smug",
             "speaking": False, "motion": "excited", "enter_pop": True, "look_dx": 0.3},
            {"id": "emu", "cx": 806, "cy": 1360, "scale": 0.74, "mood": "shocked",
             "speaking": False, "motion": "excited", "enter_pop": True, "look_dx": -0.3, "flip_x": True},
        ],
        "sfx": [{"kind": "whoosh", "offset": 0.40, "gain_db": -7.0},
                {"kind": "thud", "offset": 0.90, "gain_db": -9.0}],
    },
    {
        "text": "A thousand emus down. Then the guns jammed.",
        "scene": "emus_scatter.png", "bg_motion": "pan_left", "transition": "zoom_blur",
        "particles": "dust", "impact_flash": True, "impact_shake": True, "sepia": 0.08,
        "gap_before": 0.26, "gap_after": 0.24,
        "actors": [
            {"id": "major", "cx": 272, "cy": 1330, "scale": 0.74, "mood": "panic",
             "speaking": True, "motion": "panic_tremble", "enter_pop": True, "look_dx": 0.3, "sweat_drop": True},
            {"id": "emu", "cx": 812, "cy": 1355, "scale": 0.76, "mood": "smug",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.3, "flip_x": True},
        ],
        "sfx": [{"kind": "boom", "offset": 0.10, "gain_db": -2.0},
                {"kind": "clink", "offset": 0.75, "gain_db": -8.0}],
    },
    {
        "text": "The next morning, the emus came back.",
        "scene": "emus_field.png", "bg_motion": "pan_right", "transition": "whip_pan",
        "particles": "dust", "light_rays": True, "sepia": 0.04,
        "gap_before": 0.26, "gap_after": 0.22,
        "actors": [
            {"id": "emu", "cx": 286, "cy": 1350, "scale": 0.80, "mood": "smug",
             "speaking": False, "motion": "walk_hop", "enter_pop": True, "look_dx": 0.35},
            {"id": "emu", "cx": 816, "cy": 1360, "scale": 0.72, "mood": "deadpan",
             "speaking": False, "motion": "walk_hop", "enter_pop": True, "look_dx": -0.3, "flip_x": True},
        ],
        "sfx": [{"kind": "pop", "offset": 0.10, "gain_db": -8.0}],
    },
    {
        "text": "The army packed up its machine guns.",
        "scene": "camp.png", "bg_motion": "pan_left", "transition": "zoom_blur",
        "particles": "dust", "sepia": 0.07,
        "gap_before": 0.22, "gap_after": 0.24,
        "actors": [
            {"id": "major", "cx": 296, "cy": 1335, "scale": 0.72, "mood": "deadpan",
             "speaking": True, "motion": "idle_bob", "enter_pop": True, "look_dx": 0.3},
            {"id": "emu", "cx": 820, "cy": 1355, "scale": 0.74, "mood": "smug",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.3, "flip_x": True},
        ],
        "sfx": [{"kind": "clink", "offset": 0.30, "gain_db": -9.0},
                {"kind": "clink", "offset": 0.70, "gain_db": -11.0}],
    },
    {
        "text": "The Great Emu War. The birds won.",
        "scene": "finale.png", "bg_motion": "zoom_in", "transition": "zoom_blur",
        "particles": "dust", "light_rays": True,
        "gap_before": 0.28, "gap_after": 0.26,
        "actors": [
            {"id": "emu", "cx": 540, "cy": 1400, "scale": 0.86, "mood": "smug",
             "speaking": False, "motion": "excited", "enter_pop": True, "look_dx": 0.0},
            {"id": "emu", "cx": 226, "cy": 1450, "scale": 0.66, "mood": "deadpan",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": 0.25},
            {"id": "emu", "cx": 856, "cy": 1450, "scale": 0.66, "mood": "deadpan",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.25, "flip_x": True},
        ],
        "sfx": [{"kind": "sting", "offset": 0.0, "gain_db": -6.0}],
    },
    {
        "text": "The emus kept the wheat.",
        "scene": "finale.png", "bg_motion": "pan_left", "transition": "zoom_blur",
        "particles": "dust",
        "gap_before": 0.24, "gap_after": 0.95,
        "actors": [
            {"id": "emu", "cx": 540, "cy": 1410, "scale": 0.88, "mood": "smug",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": 0.0},
        ],
        "sfx": [{"kind": "pop", "offset": 0.12, "gain_db": -8.0},
                {"kind": "clink", "offset": 0.72, "gain_db": -10.0}],
    },
]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build(out_dir, do_render=False):
    out_dir = os.path.abspath(out_dir)
    story = [dict(line) for line in STORY]
    voice = _resolve_voice()
    print(f"Narration voice: {voice}")
    for line in story:
        line["voice"] = voice

    bg_dir = os.path.join(out_dir, "assets", "backgrounds")
    char_dir = os.path.join(out_dir, "assets", "characters")
    audio_dir = os.path.join(out_dir, "audio")
    lines_dir = os.path.join(audio_dir, "lines")
    for d in (bg_dir, char_dir, audio_dir, lines_dir):
        os.makedirs(d, exist_ok=True)

    scenes = {
        "wheat_dusk.png": make_wheat_dusk(),
        "emus_field.png": make_emus_field(),
        "camp.png": make_camp(),
        "gun_closeup.png": make_gun_closeup(),
        "emus_scatter.png": make_emus_scatter(),
        "finale.png": make_finale(),
    }
    bg_paths = {}
    for name, img in scenes.items():
        path = os.path.join(bg_dir, name)
        _save(img, path)
        bg_paths[name] = path

    major_img, major_face = make_major()
    emu_img, emu_face = make_emu()
    major_path = os.path.join(char_dir, "major_pose.png")
    emu_path = os.path.join(char_dir, "emu_pose.png")
    major_img.save(major_path, "PNG")
    emu_img.save(emu_path, "PNG")

    voice_path, timings, captions, total_dur = build_voice(story, lines_dir)
    music_path = os.path.join(audio_dir, "bush_tune.wav")
    build_bush_tune(total_dur, music_path)

    cuts = [0.0]
    for i in range(1, len(story)):
        cuts.append((timings[i - 1]["end"] + timings[i]["start"]) / 2.0)
    cuts.append(total_dur)

    beats = []
    for i, line in enumerate(story):
        beat = {
            "start": round(cuts[i], 3),
            "end": round(cuts[i + 1], 3),
            "bg_path": bg_paths[line["scene"]],
            "bg_motion": line.get("bg_motion", "zoom_in"),
            "transition": line.get("transition"),
            "dof": {"blur_k": 5, "darken": 0.14, "desat": 0.10},
            "sepia": line.get("sepia", 0.0),
            "actors": line.get("actors", []),
            "sfx": [
                {"time": round(timings[i]["start"] + float(s.get("offset", 0.0)), 3),
                 "kind": s["kind"],
                 "gain_db": float(s.get("gain_db", -6.0))}
                for s in line.get("sfx", [])
            ],
        }
        for key in ("particles", "impact_shake", "impact_flash", "speed_lines", "light_rays"):
            if line.get(key):
                beat[key] = line[key]
        beats.append(beat)

    manifest = {
        "title": "The Great Emu War",
        "fps": 30,
        "width": W,
        "height": H,
        "audio_path": os.path.abspath(voice_path),
        "music_path": os.path.abspath(music_path),
        "script_text": " ".join(s["text"] for s in story),
        "captions": captions,
        "characters": {
            "major": {
                "pose_path": os.path.abspath(major_path),
                "key_mode": "pure",
                "face_spec": major_face,
                "tint": {"warm": 0.06, "dark": 0.03, "contrast": 1.04},
                "rim_color": [90, 196, 255],
                "rim_strength": 0.62,
            },
            "emu": {
                "pose_path": os.path.abspath(emu_path),
                "key_mode": "pure",
                "face_spec": emu_face,
                "tint": {"warm": 0.04, "dark": 0.02, "contrast": 1.05},
                "rim_color": [96, 200, 255],
                "rim_strength": 0.58,
            },
        },
        "beats": beats,
        "sfx": [],
    }

    manifest_path = os.path.join(out_dir, "project.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Built Emu War assets in {out_dir}")
    print(f"Duration: {total_dur:.2f}s, beats: {len(beats)}, captions: {len(captions)}")

    if do_render:
        out_mp4 = os.path.join(out_dir, "final.mp4")
        qa_sheet = os.path.join(out_dir, "qa_sheet.jpg")
        rp.render_project(manifest_path, out_mp4, qa_sheet_path=qa_sheet)
        print(f"Rendered {out_mp4} and {qa_sheet}")

    return manifest_path


def main():
    parser = argparse.ArgumentParser(description="Build The Great Emu War short for the Voggle 2.5D pipeline.")
    parser.add_argument("--out", default="build/emu", help="Output directory for assets, manifest and video.")
    parser.add_argument("--render", action="store_true", help="Render final.mp4 + qa_sheet.jpg after building.")
    args = parser.parse_args()
    build(args.out, args.render)


if __name__ == "__main__":
    main()
