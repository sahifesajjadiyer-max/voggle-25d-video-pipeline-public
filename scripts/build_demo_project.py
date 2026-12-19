#!/usr/bin/env python3
"""Build and optionally render "The 38-Minute War", a demo short for the Voggle 2.5D pipeline.

Creates original illustrated backgrounds, green-screen pose plates, a narration
track (espeak-ng), a procedural march underscore, captions, and a render-ready
project.json. Pass --render to encode final.mp4 and the QA contact sheet.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydub import AudioSegment
import scipy.io.wavfile as wavfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_project as rp

W, H = 1080, 1920
SR = 44100


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _gradient(top, bottom, w=W, h=H):
    arr = np.linspace(np.array(top, np.float32), np.array(bottom, np.float32), h)
    arr = np.repeat(arr[:, None, :], w, axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGB").convert("RGBA")


def _glow(img, center, radius, color, blur=40, alpha=170):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x, y = center
    d.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color + (alpha,))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    img.alpha_composite(layer)


def _font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "C:/Windows/Fonts/impact.ttf",
    ):
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _save(img, path):
    img.convert("RGB").save(path, "PNG", optimize=True)


class _BlendDraw:
    """ImageDraw proxy that alpha-composites each primitive onto an RGBA plate."""

    def __init__(self, img):
        self.img = img

    def _apply(self, name, *args, **kwargs):
        layer = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        getattr(ImageDraw.Draw(layer), name)(*args, **kwargs)
        self.img.alpha_composite(layer)

    def __getattr__(self, name):
        return lambda *args, **kwargs: self._apply(name, *args, **kwargs)


# ---------------------------------------------------------------------------
# Background plates (1080x1920)
# ---------------------------------------------------------------------------

def make_harbor():
    img = _gradient((250, 205, 149), (93, 137, 166))
    _glow(img, (820, 350), 210, (255, 224, 150), blur=65, alpha=170)
    d = _BlendDraw(img)
    d.ellipse([755, 285, 885, 415], fill=(255, 238, 188, 255))

    for cx, cy, cw in [(140, 310, 280), (520, 230, 230), (950, 460, 260)]:
        d.ellipse([cx - cw // 2, cy - 34, cx + cw // 2, cy + 34], fill=(255, 235, 212, 90))
        d.ellipse([cx - cw // 3, cy - 52, cx + cw // 3, cy + 30], fill=(255, 240, 222, 80))

    # Distant coastline and sea.
    d.polygon([(0, 1090), (190, 1018), (372, 1060), (560, 1004), (860, 1062), (1080, 1018),
               (1080, 1140), (0, 1140)], fill=(102, 88, 80, 255))
    d.rectangle([0, 1110, W, H], fill=(39, 101, 114, 255))
    for i, y in enumerate(range(1132, 1890, 54)):
        x = (i * 173) % 760
        d.arc([x - 80, y, x + 320, y + 34], 196, 344, fill=(148, 210, 210, 95), width=3)
        x2 = 1080 - x
        d.arc([x2 - 180, y + 22, x2 + 140, y + 54], 200, 340, fill=(26, 79, 95, 90), width=3)

    # Small lateen dhows.
    for bx, by, sc in [(910, 1230, 1.0), (120, 1360, 0.72)]:
        hull = [(bx - 90 * sc, by), (bx + 96 * sc, by), (bx + 66 * sc, by + 42 * sc), (bx - 56 * sc, by + 42 * sc)]
        d.polygon(hull, fill=(74, 46, 34, 255))
        d.polygon([(bx - 14 * sc, by - 150 * sc), (bx + 86 * sc, by - 24 * sc), (bx - 16 * sc, by - 20 * sc)],
                  fill=(236, 213, 173, 255))
        d.line([(bx - 8 * sc, by), (bx - 8 * sc, by - 158 * sc)], fill=(55, 36, 28, 255), width=max(3, int(5 * sc)))

    # Sultan's palace on the waterfront.
    wall = (229, 195, 145, 255)
    shade = (188, 149, 100, 255)
    deep = (72, 57, 48, 255)
    d.rectangle([36, 820, 708, 1580], fill=wall)
    d.rectangle([36, 1460, 708, 1580], fill=(207, 168, 116, 255))
    for x in range(36, 708, 56):
        d.rectangle([x, 782, x + 34, 824], fill=wall)
    for x in range(92, 650, 126):
        d.rounded_rectangle([x, 1008, x + 88, 1402], radius=44, fill=shade)
        d.rounded_rectangle([x + 11, 1028, x + 77, 1410], radius=36, fill=(45, 67, 71, 255))
        d.line([(x + 44, 1040), (x + 44, 1404)], fill=(120, 96, 72, 160), width=3)
    d.rounded_rectangle([306, 1218, 452, 1580], radius=68, fill=deep)
    d.rounded_rectangle([326, 1242, 432, 1580], radius=54, fill=(100, 55, 38, 255))

    # Minaret and flag.
    d.rectangle([638, 486, 748, 1600], fill=wall)
    d.rectangle([618, 600, 768, 650], fill=shade)
    d.rectangle([626, 1020, 760, 1064], fill=shade)
    d.ellipse([634, 438, 752, 584], fill=(216, 183, 133, 255))
    d.ellipse([636, 392, 750, 488], fill=shade)
    d.line([(693, 396), (693, 306)], fill=(65, 53, 44, 255), width=7)
    d.polygon([(693, 306), (788, 336), (693, 372)], fill=(155, 36, 42, 255))
    for wy in (1180, 1320, 1460):
        d.rounded_rectangle([666, wy, 718, wy + 78], radius=22, fill=(45, 67, 71, 255))

    # Waterfront promenade.
    d.rectangle([0, 1580, W, H], fill=(174, 140, 101, 255))
    d.rectangle([0, 1580, W, 1606], fill=(97, 76, 58, 255))
    for i in range(10):
        y = 1606 + i * 34
        d.line([(0, y), (W, y)], fill=(140, 109, 78, 130), width=2)
    for i in range(-6, 14):
        x = i * 130
        d.line([(540 + (x - 540) * 0.35, 1606), (x, H)], fill=(140, 109, 78, 110), width=2)

    # Foreground lantern post.
    d.rectangle([984, 1220, 1004, 1740], fill=(48, 40, 34, 255))
    _glow(img, (994, 1188), 90, (255, 213, 120), blur=30, alpha=130)
    d = _BlendDraw(img)
    d.rounded_rectangle([958, 1160, 1030, 1240], radius=22, fill=(255, 226, 150, 255), outline=deep, width=8)
    return img


def make_interior():
    img = _gradient((124, 80, 53), (47, 30, 25))
    d = _BlendDraw(img)

    # Wall panelling.
    for x in (0, 180, 360, 540, 720, 900):
        d.line([(x, 0), (x, 1330)], fill=(82, 51, 35, 170), width=4)
    d.rectangle([0, 1090, W, 1330], fill=(91, 56, 35, 255))

    # Grand arched window framing the harbour.
    frame = (151, 111, 70, 255)
    d.rectangle([214, 462, 866, 1118], fill=frame)
    d.ellipse([214, 224, 866, 700], fill=frame)
    d.rectangle([258, 496, 822, 1082], fill=(39, 86, 104, 255))
    d.ellipse([258, 270, 822, 722], fill=(91, 155, 178, 255))
    # Sea line and sun inside the window.
    d.rectangle([258, 792, 822, 1082], fill=(37, 96, 112, 255))
    _glow(img, (676, 482), 120, (255, 220, 154), blur=35, alpha=135)
    d = _BlendDraw(img)
    d.ellipse([630, 438, 722, 530], fill=(255, 235, 188, 255))
    for y in (852, 920, 994):
        d.arc([330, y, 750, y + 42], 196, 344, fill=(131, 190, 193, 95), width=4)
    # Window mullions.
    d.line([(540, 300), (540, 1082)], fill=(106, 72, 44, 255), width=14)
    d.line([(258, 706), (822, 706)], fill=(106, 72, 44, 255), width=14)
    d.arc([310, 322, 770, 774], 210, 330, fill=(106, 72, 44, 255), width=10)

    # Carved pillars.
    for x0, x1 in [(0, 150), (930, 1080)]:
        d.rectangle([x0, 150, x1, 1380], fill=(112, 75, 48, 255))
        d.rectangle([x0 + 24, 150, x1 - 24, 1380], fill=(139, 96, 60, 255))
        for y in range(250, 1290, 130):
            d.line([(x0, y), (x1, y)], fill=(83, 54, 34, 160), width=5)
        d.rectangle([x0 - 8, 128, x1 + 8, 220], fill=(166, 120, 75, 255))
        d.rectangle([x0 - 8, 1372, x1 + 8, 1450], fill=(151, 107, 67, 255))

    # Tiled floor with perspective.
    d.rectangle([0, 1330, W, H], fill=(91, 66, 49, 255))
    for i in range(12):
        y = 1330 + i * 52
        d.line([(0, y), (W, y)], fill=(59, 41, 31, 170), width=3)
    for i in range(-8, 16):
        x = i * 120
        d.line([(540 + (x - 540) * 0.28, 1330), (x, H)], fill=(59, 41, 31, 150), width=2)
    # Red carpet runner.
    d.polygon([(398, 1330), (682, 1330), (940, H), (140, H)], fill=(116, 33, 39, 255))
    d.polygon([(426, 1330), (470, 1330), (352, H), (252, H)], fill=(191, 147, 73, 210))
    d.polygon([(610, 1330), (654, 1330), (828, H), (728, H)], fill=(191, 147, 73, 210))

    # Throne dais at the right edge.
    d.rectangle([760, 1170, 1080, 1350], fill=(166, 124, 82, 255))
    d.rectangle([790, 1100, 1080, 1180], fill=(202, 161, 103, 255))
    d.polygon([(910, 1096), (1060, 1096), (1080, 860), (1008, 760), (956, 878)], fill=(116, 33, 39, 255))
    d.line([(966, 1088), (1042, 832), (1076, 890)], fill=(202, 161, 103, 255), width=12)

    # Hanging brass lanterns.
    for lx, ly in [(130, 470), (950, 520)]:
        d.line([(lx, 0), (lx, ly - 70)], fill=(41, 32, 26, 255), width=6)
        _glow(img, (lx, ly), 95, (255, 209, 116), blur=32, alpha=130)
        d = _BlendDraw(img)
        d.ellipse([lx - 44, ly - 64, lx + 44, ly + 64], fill=(255, 218, 143, 255), outline=(66, 49, 35, 255), width=8)
        d.line([(lx - 44, ly), (lx + 44, ly)], fill=(111, 79, 47, 255), width=6)
    return img


def _ships_base(storm=False):
    if storm:
        img = _gradient((48, 55, 68), (139, 100, 82))
        sea = (36, 56, 71, 255)
        hull = (31, 36, 46, 255)
        smoke = (62, 64, 72, 190)
    else:
        img = _gradient((132, 158, 176), (224, 196, 162))
        sea = (42, 91, 112, 255)
        hull = (50, 48, 52, 255)
        smoke = (84, 84, 90, 150)
    _glow(img, (820, 470), 230, (255, 219, 159), blur=70, alpha=120 if not storm else 70)
    d = _BlendDraw(img)
    d.ellipse([770, 420, 870, 520], fill=(255, 235, 190, 255) if not storm else (230, 190, 148, 255))

    d.rectangle([0, 1080, W, H], fill=sea)
    for i, y in enumerate(range(1120, 1900, 54)):
        x = (i * 151) % 800
        d.arc([x - 120, y, x + 380, y + 42], 198, 342, fill=(167, 195, 201, 75), width=4)
        d.line([(0, y + 26), (W, y + 26)], fill=(27, 63, 79, 70), width=3)

    def ship(cx, base_y, scale=1.0, funnel=2, flag=(188, 43, 48, 255)):
        bw = 240 * scale
        bh = 58 * scale
        # Hull.
        d.polygon([(cx - bw * 0.56, base_y), (cx + bw * 0.56, base_y),
                   (cx + bw * 0.42, base_y + bh), (cx - bw * 0.40, base_y + bh)], fill=hull)
        # White upper works.
        d.rectangle([cx - bw * 0.30, base_y - 46 * scale, cx + bw * 0.34, base_y + 6], fill=(213, 202, 183, 255))
        d.rectangle([cx - bw * 0.06, base_y - 94 * scale, cx + bw * 0.24, base_y - 34 * scale], fill=(191, 180, 164, 255))
        # Funnels.
        for k in range(funnel):
            fx = cx - bw * 0.18 + k * 58 * scale
            d.polygon([(fx - 17 * scale, base_y - 58 * scale), (fx + 17 * scale, base_y - 58 * scale),
                       (fx + 12 * scale, base_y - 154 * scale), (fx - 12 * scale, base_y - 154 * scale)],
                      fill=(75, 69, 64, 255))
            d.rectangle([fx - 15 * scale, base_y - 122 * scale, fx + 15 * scale, base_y - 104 * scale],
                        fill=(172, 52, 47, 255))
            # Smoke plume.
            for j in range(6):
                sx = fx - 25 * scale - j * 44 * scale
                sy = base_y - 174 * scale - j * 24 * scale - (18 * scale if j % 2 else 0)
                rr = (26 + j * 9) * scale
                d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=smoke)
        # Masts.
        for mx in (cx - bw * 0.30, cx + bw * 0.36):
            d.line([(mx, base_y), (mx, base_y - 168 * scale)], fill=(44, 40, 38, 255), width=max(3, int(5 * scale)))
        d.line([(cx - bw * 0.30, base_y - 160 * scale), (cx + bw * 0.36, base_y - 160 * scale)],
               fill=(44, 40, 38, 255), width=max(2, int(3 * scale)))
        # Ensign.
        d.line([(cx + bw * 0.36, base_y - 160 * scale), (cx + bw * 0.36, base_y - 236 * scale)],
               fill=(44, 40, 38, 255), width=max(3, int(4 * scale)))
        d.polygon([(cx + bw * 0.36, base_y - 236 * scale), (cx + bw * 0.53, base_y - 214 * scale),
                   (cx + bw * 0.36, base_y - 194 * scale)], fill=flag)
        # Bow wave.
        d.arc([cx - bw * 0.70, base_y + bh - 18, cx + bw * 0.62, base_y + bh + 34], 200, 344,
              fill=(207, 225, 229, 150), width=max(3, int(5 * scale)))

    ship(210, 980, scale=0.72, funnel=1)
    ship(720, 900, scale=0.58, funnel=1)
    ship(900, 1050, scale=0.90, funnel=2)
    ship(380, 1210, scale=1.28, funnel=3)
    return img


def make_ships():
    return _ships_base(False)


def make_bombardment():
    img = _ships_base(True)
    _glow(img, (280, 1040), 250, (255, 128, 35), blur=60, alpha=185)
    _glow(img, (700, 930), 190, (255, 168, 52), blur=52, alpha=155)
    d = _BlendDraw(img)
    # Muzzle flashes and smoke banks.
    for fx, fy, r in [(280, 1018, 105), (700, 912, 78), (170, 1250, 88)]:
        d.polygon([(fx, fy - r), (fx + r * 0.42, fy - r * 0.16), (fx + r, fy + r * 0.18),
                   (fx + r * 0.36, fy + r * 0.34), (fx, fy + r), (fx - r * 0.42, fy + r * 0.30),
                   (fx - r, fy + r * 0.12), (fx - r * 0.34, fy - r * 0.22)],
                  fill=(255, 188, 56, 235))
        d.ellipse([fx - r * 0.36, fy - r * 0.32, fx + r * 0.36, fy + r * 0.32], fill=(255, 239, 176, 255))
    for cx, cy, rr in [(130, 1160, 95), (430, 1090, 130), (850, 985, 105), (560, 980, 90)]:
        d.ellipse([cx - rr, cy - rr * 0.72, cx + rr, cy + rr * 0.72], fill=(68, 68, 74, 125))
    # Shell arcs.
    for start, end in [((1220, 1760), (480, 990)), ((1040, 1810), (760, 960))]:
        pts = []
        for i in range(45):
            t = i / 44.0
            x = start[0] + (end[0] - start[0]) * t
            y = start[1] + (end[1] - start[1]) * t - math.sin(math.pi * t) * 330
            pts.append((x, y))
        d.line(pts, fill=(255, 214, 138, 185), width=5)
    # Stormy foreground waves.
    d.polygon([(0, 1760), (160, 1700), (330, 1766), (520, 1694), (730, 1772), (920, 1700),
               (1080, 1760), (1080, H), (0, H)], fill=(24, 47, 63, 255))
    for i in range(6):
        y = 1794 + i * 28
        d.arc([-120 + i * 80, y, 520 + i * 80, y + 60], 200, 340, fill=(120, 162, 178, 90), width=4)
    return img


def make_finale():
    img = _gradient((22, 31, 56), (8, 12, 24))
    _glow(img, (540, 820), 380, (255, 196, 93), blur=90, alpha=120)
    d = _BlendDraw(img)

    # Sunburst rays.
    cx, cy = 540, 820
    for ang in range(0, 360, 15):
        a = math.radians(ang)
        r0, r1 = 300, 1200
        width = 0.035
        d.polygon([(cx + math.cos(a - width) * r0, cy + math.sin(a - width) * r0),
                   (cx + math.cos(a) * r1, cy + math.sin(a) * r1),
                   (cx + math.cos(a + width) * r0, cy + math.sin(a + width) * r0)],
                  fill=(255, 206, 115, 20))

    # Crossed flags.
    def flag(x0, y0, x1, y1, color, second=None):
        d.line([(x0, y0), (x1, y1)], fill=(187, 154, 99, 255), width=12)
        d.polygon([(x1, y1), (x1 + 250, y1 + 48), (x1 + 210, y1 + 190), (x1 - 28, y1 + 140)], fill=color)
        if second:
            d.polygon([(x1 + 36, y1 + 60), (x1 + 206, y1 + 92), (x1 + 184, y1 + 154), (x1 + 16, y1 + 122)], fill=second)

    flag(150, 1250, 310, 540, (166, 40, 46, 255), (245, 232, 205, 255))
    flag(930, 1250, 770, 540, (52, 73, 128, 255), (222, 226, 236, 255))

    # Parchment medallion.
    d.ellipse([242, 512, 838, 1108], fill=(227, 193, 133, 255), outline=(241, 222, 178, 255), width=16)
    d.ellipse([272, 542, 808, 1078], fill=(244, 220, 170, 255), outline=(151, 108, 60, 255), width=6)
    for ang in range(0, 360, 30):
        a = math.radians(ang)
        px = cx + math.cos(a) * 300
        py = cy + math.sin(a) * 300
        d.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(151, 108, 60, 255))

    # Trophy.
    gold = (207, 153, 53, 255)
    gold_dark = (166, 111, 36, 255)
    d.rectangle([486, 1024, 594, 1072], fill=gold_dark)
    d.rectangle([462, 1064, 618, 1092], fill=gold)
    d.rectangle([512, 908, 568, 1034], fill=gold_dark)
    d.pieslice([428, 716, 652, 982], 0, 180, fill=gold)
    d.rectangle([428, 708, 652, 796], fill=(231, 183, 82, 255))
    d.arc([364, 700, 512, 900], 60, 300, fill=gold, width=26)
    d.arc([568, 700, 716, 900], 240, 120, fill=gold, width=26)
    # Star on cup.
    pts = []
    for i in range(10):
        a = math.radians(-90 + i * 36)
        r = 54 if i % 2 == 0 else 24
        pts.append((540 + math.cos(a) * r, 866 + math.sin(a) * r))
    d.polygon(pts, fill=(252, 236, 184, 255))

    # Year and runtime.
    font_big = _font(122)
    font_small = _font(54)
    d.text((540, 1220), "1896", font=font_big, anchor="mm", fill=(245, 222, 174, 255))
    d.text((540, 1342), "38 MINUTES", font=font_small, anchor="mm", fill=(227, 188, 120, 255))
    d.line([(350, 1290), (730, 1290)], fill=(166, 120, 64, 255), width=4)

    # Footer rule and corner ornaments.
    d.line([(220, 1460), (860, 1460)], fill=(155, 116, 68, 180), width=3)
    for x, sign in [(180, 1), (900, -1)]:
        d.line([(x, 1400), (x + sign * 70, 1460), (x, 1520)], fill=(177, 135, 76, 140), width=5)
    return img


# ---------------------------------------------------------------------------
# Green-screen character plates (720x1100, #00FF00 background)
# ---------------------------------------------------------------------------

def make_sultan():
    img = Image.new("RGBA", (720, 1100), (0, 255, 0, 255))
    d = _BlendDraw(img)
    cloak = (96, 30, 39)
    robe = (150, 45, 55)
    robe_dark = (107, 31, 40)
    trim = (211, 164, 73)
    skin = (184, 123, 84)
    skin_dark = (144, 91, 61)

    # Ground shadow is green-keyed away; boots and robe remain.
    d.ellipse([205, 980, 345, 1072], fill=(49, 34, 30))
    d.ellipse([378, 980, 518, 1072], fill=(49, 34, 30))
    d.ellipse([210, 468, 510, 1010], fill=cloak)
    d.polygon([(286, 392), (434, 392), (566, 1016), (156, 1016)], fill=robe)
    d.polygon([(286, 392), (326, 392), (286, 1016), (156, 1016)], fill=robe_dark)
    d.polygon([(414, 392), (434, 392), (566, 1016), (470, 1016)], fill=robe_dark)
    d.polygon([(266, 396), (456, 396), (474, 468), (250, 468)], fill=(116, 36, 43))

    # Sleeves and hands.
    d.polygon([(270, 420), (126, 724), (112, 900), (204, 956), (328, 604)], fill=robe)
    d.polygon([(450, 420), (594, 724), (608, 900), (516, 956), (392, 604)], fill=robe)
    d.line([(126, 724), (204, 956)], fill=trim, width=23)
    d.line([(594, 724), (516, 956)], fill=trim, width=23)
    d.ellipse([102, 872, 220, 980], fill=skin)
    d.ellipse([500, 872, 618, 980], fill=skin)
    d.ellipse([130, 904, 204, 968], fill=skin_dark)
    d.ellipse([516, 904, 590, 968], fill=skin_dark)

    # Belt and jewel.
    d.polygon([(226, 714), (494, 714), (512, 784), (208, 784)], fill=trim)
    d.polygon([(342, 732), (378, 732), (378, 768), (342, 768)], fill=(232, 191, 99))
    d.polygon([(342, 732), (360, 714), (378, 732)], fill=(238, 200, 112))
    d.ellipse([344, 734, 376, 766], fill=(42, 124, 113), outline=(120, 80, 30), width=4)
    d.line([(236, 804), (246, 1008)], fill=trim, width=9)
    d.line([(484, 804), (474, 1008)], fill=trim, width=9)

    # Neck, ears, head.
    d.rectangle([323, 344, 397, 436], fill=skin_dark)
    d.ellipse([284, 184, 436, 402], fill=skin)
    d.ellipse([258, 258, 296, 330], fill=skin)
    d.ellipse([424, 258, 462, 330], fill=skin)
    d.arc([258, 264, 296, 326], 80, 280, fill=skin_dark, width=4)
    d.arc([424, 264, 462, 326], 260, 100, fill=skin_dark, width=4)

    # Turban folds, jewel and feather.
    d.ellipse([234, 98, 486, 280], fill=(242, 226, 191))
    d.ellipse([258, 118, 462, 250], fill=(229, 209, 171))
    d.arc([250, 126, 474, 302], 194, 346, fill=(192, 164, 124), width=12)
    d.arc([280, 150, 448, 278], 200, 340, fill=(205, 180, 141), width=8)
    d.polygon([(262, 196), (340, 180), (332, 244), (256, 248)], fill=(174, 47, 52))
    d.polygon([(344, 184), (408, 204), (398, 256), (334, 244)], fill=(146, 35, 42))
    d.ellipse([344, 202, 398, 256], fill=(231, 190, 92), outline=(122, 79, 30), width=4)
    d.ellipse([360, 216, 382, 238], fill=(43, 127, 113))
    d.polygon([(402, 196), (430, 108), (448, 128), (430, 212)], fill=(190, 56, 58))
    d.line([(415, 178), (438, 122)], fill=(241, 209, 157), width=5)

    # Shoulder epaulettes.
    d.ellipse([242, 390, 370, 456], fill=(191, 143, 61))
    d.ellipse([350, 390, 478, 456], fill=(191, 143, 61))
    for x in range(268, 352, 20):
        d.arc([x, 404, x + 18, 444], 190, 350, fill=(242, 219, 157), width=4)
    for x in range(376, 460, 20):
        d.arc([x, 404, x + 18, 444], 190, 350, fill=(242, 219, 157), width=4)

    return img, [[318, 284], [405, 284], [360, 350], 25]


def make_admiral():
    img = Image.new("RGBA", (720, 1100), (0, 255, 0, 255))
    d = _BlendDraw(img)
    navy = (31, 49, 82)
    navy_dark = (21, 33, 57)
    gold = (205, 160, 72)
    skin = (198, 139, 103)
    skin_dark = (153, 99, 72)
    white = (238, 234, 220)

    # Boots and trousers.
    d.ellipse([218, 982, 346, 1068], fill=(28, 25, 24))
    d.ellipse([382, 982, 510, 1068], fill=(28, 25, 24))
    d.polygon([(266, 720), (362, 720), (346, 1010), (230, 1010)], fill=(30, 45, 73))
    d.polygon([(358, 720), (454, 720), (490, 1010), (374, 1010)], fill=(30, 45, 73))
    d.line([(288, 760), (268, 990)], fill=(57, 80, 122), width=8)
    d.line([(432, 760), (452, 990)], fill=(57, 80, 122), width=8)

    # Jacket body.
    d.polygon([(278, 400), (442, 400), (498, 800), (222, 800)], fill=navy)
    d.polygon([(278, 400), (326, 400), (270, 800), (222, 800)], fill=navy_dark)
    d.polygon([(394, 400), (442, 400), (498, 800), (450, 800)], fill=navy_dark)
    d.polygon([(322, 398), (398, 398), (360, 486)], fill=white)
    d.line([(330, 400), (360, 476), (390, 400)], fill=(220, 214, 198), width=5)
    # Double-breasted buttons and braid.
    for row, y in enumerate(range(520, 770, 72)):
        for bx in (318 + row * 4, 402 - row * 4):
            d.ellipse([bx - 14, y - 14, bx + 14, y + 14], fill=gold, outline=(129, 92, 35), width=3)
    for y in (540, 628, 716):
        d.line([(238, y), (482, y)], fill=(70, 95, 139), width=6)

    # Sleeves and white gloves.
    d.polygon([(280, 418), (126, 700), (152, 874), (238, 912), (348, 566)], fill=navy)
    d.polygon([(440, 418), (594, 700), (568, 874), (482, 912), (372, 566)], fill=navy)
    d.line([(126, 700), (152, 874)], fill=gold, width=16)
    d.line([(594, 700), (568, 874)], fill=gold, width=16)
    for bx, by in [(140, 700), (580, 700), (154, 758), (566, 758)]:
        d.rectangle([bx - 18, by - 12, bx + 18, by + 12], fill=gold)
    d.ellipse([130, 868, 252, 974], fill=white)
    d.ellipse([468, 868, 590, 974], fill=white)
    d.line([(180, 898), (218, 962)], fill=(198, 194, 182), width=4)
    d.line([(522, 898), (484, 962)], fill=(198, 194, 182), width=4)

    # Gold epaulettes.
    d.ellipse([238, 388, 370, 456], fill=gold, outline=(133, 94, 34), width=5)
    d.ellipse([350, 388, 482, 456], fill=gold, outline=(133, 94, 34), width=5)
    for x in range(264, 350, 20):
        d.arc([x, 406, x + 18, 444], 190, 350, fill=(247, 224, 157), width=4)
    for x in range(374, 460, 20):
        d.arc([x, 406, x + 18, 444], 190, 350, fill=(247, 224, 157), width=4)

    # Head and neck.
    d.rectangle([325, 350, 395, 430], fill=skin_dark)
    d.ellipse([282, 190, 438, 402], fill=skin)
    d.ellipse([256, 260, 294, 328], fill=skin)
    d.ellipse([426, 260, 464, 328], fill=skin)
    d.arc([256, 266, 294, 324], 80, 280, fill=skin_dark, width=4)
    d.arc([426, 266, 464, 324], 260, 100, fill=skin_dark, width=4)
    # Sideburns.
    d.ellipse([282, 268, 308, 342], fill=(112, 89, 70))
    d.ellipse([412, 268, 438, 342], fill=(112, 89, 70))

    # Naval cap: wide crown, dark band, gold badge and chin braid.
    d.ellipse([232, 182, 488, 284], fill=white)
    d.ellipse([214, 98, 506, 238], fill=(246, 243, 232))
    d.rectangle([246, 196, 474, 256], fill=navy)
    d.arc([238, 210, 482, 310], 0, 180, fill=(24, 27, 34), width=22)
    d.ellipse([400, 174, 438, 212], fill=gold, outline=(125, 89, 32), width=4)
    d.line([(276, 246), (444, 246)], fill=gold, width=8)
    d.ellipse([342, 224, 378, 260], fill=gold, outline=(125, 89, 32), width=4)

    return img, [[316, 304], [404, 304], [360, 360], 25]


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def _tone(freq, dur, vol=0.25, shape="fife", sr=SR):
    n = max(1, int(sr * dur))
    t = np.arange(n, dtype=np.float32) / sr
    if shape == "bass":
        wave = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * freq * 2 * t)
        env = np.minimum(1.0, t / 0.015) * np.exp(-t * 3.2)
    elif shape == "snare":
        rng = np.random.default_rng(int(freq) + n)
        wave = np.convolve(rng.standard_normal(n).astype(np.float32), np.ones(16) / 16.0, mode="same")
        env = np.exp(-t * 22.0)
    else:
        wave = np.tanh(2.6 * np.sin(2 * np.pi * freq * t))
        env = np.minimum(1.0, t / 0.012) * np.exp(-t * 2.3)
    tail = min(n, int(sr * 0.015))
    env[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)
    return (vol * wave * env).astype(np.float32)


def build_march(total_sec, out_path):
    tempo = 120.0
    beat = 60.0 / tempo
    buf = np.zeros(int(total_sec * SR) + SR, dtype=np.float32)

    def add(start, tone):
        i0 = int(start * SR)
        i1 = min(len(buf), i0 + len(tone))
        if i0 < len(buf) and i1 > i0:
            buf[i0:i1] += tone[: i1 - i0]

    bass_notes = [65.41, 98.00, 130.81, 98.00, 87.31, 130.81, 98.00, 65.41]
    melody = [523.25, 659.25, 783.99, 659.25, 587.33, 698.46, 880.00, 698.46,
              523.25, 783.99, 1046.50, 783.99, 659.25, 587.33, 523.25, 0.0]

    total_beats = int(math.ceil(total_sec / beat)) + 2
    for b in range(total_beats):
        t0 = b * beat
        add(t0, _tone(bass_notes[b % len(bass_notes)], beat * 0.92, 0.30, "bass"))
        add(t0, _tone(180 + (b % 2) * 25, 0.08, 0.13, "snare"))
        for half in range(2):
            note = melody[(b * 2 + half) % len(melody)]
            if note > 0:
                add(t0 + half * beat / 2.0, _tone(note, beat * 0.46, 0.15, "fife"))
        if b % 4 == 3:
            add(t0 + beat * 0.5, _tone(240, 0.11, 0.17, "snare"))

    buf = buf[: int(total_sec * SR)]
    peak = float(np.max(np.abs(buf))) + 1e-6
    buf = buf / peak * 0.72
    fade = min(len(buf), int(0.12 * SR))
    buf[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    buf[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    pcm = np.clip(buf * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(out_path, SR, np.stack([pcm, pcm], axis=-1))
    return out_path


def select_story(config_path):
    """Load a custom story JSON when provided, otherwise use the built-in demo."""
    if not config_path:
        return STORY
    with open(config_path, "r", encoding="utf-8") as f:
        custom = json.load(f)
    story = custom["story"] if isinstance(custom, dict) else custom
    default_scene = os.path.basename(story[0].get("scene", "harbor.png"))
    default_char = story[0].get("actor", "sultan")
    out = []
    for line in story:
        item = dict(line)
        item.setdefault("scene", default_scene)
        item.setdefault("voice", "en-us+m3")
        if "actors" not in item:
            item["actors"] = [{
                "id": line.get("actor", default_char),
                "cx": float(line.get("cx", 760)),
                "cy": float(line.get("cy", 1310)),
                "scale": float(line.get("scale", 0.74)),
                "mood": line.get("mood", "neutral"),
                "speaking": bool(line.get("speaking", True)),
                "motion": line.get("motion", "talk_bounce"),
                "enter_pop": bool(line.get("enter_pop", True)),
            }]
        out.append(item)
    return out


def _espeak_path():
    for name in ("espeak-ng", "espeak"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("espeak-ng is required to build the demo narration (apt-get install espeak-ng).")


def _caption_words(text):
    return re.findall(r"[A-Za-z0-9']+[?!]?", text.upper())


def build_voice(story, lines_dir):
    os.makedirs(lines_dir, exist_ok=True)
    espeak = _espeak_path()
    voice = AudioSegment.silent(duration=0, frame_rate=SR).set_channels(2)
    timings = []
    captions = []

    for idx, line in enumerate(story):
        gap_before = float(line.get("gap_before", 0.22))
        gap_after = float(line.get("gap_after", 0.22))
        if gap_before > 0:
            voice += AudioSegment.silent(duration=int(gap_before * 1000), frame_rate=SR).set_channels(2)

        line_wav = os.path.join(lines_dir, f"line_{idx:02d}.wav")
        cmd = [espeak, "-v", line.get("voice", "en-us+m3"), "-s", "165", "-p", "38", "-a", "175", "-w", line_wav, line["text"]]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        seg = AudioSegment.from_file(line_wav, format="wav").set_frame_rate(SR).set_channels(2)
        start = len(voice) / 1000.0
        voice += seg
        end = len(voice) / 1000.0
        timings.append({"start": start, "end": end, "dur": max(0.2, end - start)})

        words = _caption_words(line["text"])
        if words:
            step = (end - start) / len(words)
            for wi, word in enumerate(words):
                captions.append({
                    "word": word,
                    "start": start + wi * step,
                    "end": start + (wi + 1) * step,
                    "highlight": word.endswith(("!", "?")),
                })

        if gap_after > 0:
            voice += AudioSegment.silent(duration=int(gap_after * 1000), frame_rate=SR).set_channels(2)

    voice_path = os.path.join(os.path.dirname(lines_dir), "voiceover.wav")
    voice.export(voice_path, format="wav")
    return voice_path, timings, captions, len(voice) / 1000.0


# ---------------------------------------------------------------------------
# Storyboard
# ---------------------------------------------------------------------------

STORY = [
    {
        "text": "Zanzibar, 1896.",
        "scene": "harbor.png", "bg_motion": "zoom_in", "transition": None,
        "particles": "dust", "sepia": 0.14,
        "gap_before": 0.30, "gap_after": 0.24,
        "actors": [{"id": "sultan", "cx": 760, "cy": 1315, "scale": 0.72, "mood": "smug",
                    "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.25}],
        "sfx": [{"kind": "whoosh", "offset": 0.0, "gain_db": -9.0}],
    },
    {
        "text": "The British Empire had a very simple request.",
        "scene": "interior.png", "bg_motion": "pan_right", "transition": "zoom_blur",
        "light_rays": True, "particles": "dust", "sepia": 0.05,
        "gap_before": 0.22, "gap_after": 0.20,
        "actors": [
            {"id": "sultan", "cx": 262, "cy": 1330, "scale": 0.72, "mood": "worried",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": 0.35},
            {"id": "admiral", "cx": 806, "cy": 1310, "scale": 0.75, "mood": "deadpan",
             "speaking": True, "motion": "talk_bounce", "enter_pop": True, "look_dx": -0.25},
        ],
        "sfx": [{"kind": "pop", "offset": 0.02, "gain_db": -8.0}],
    },
    {
        "text": "Surrender the throne by nine in the morning.",
        "scene": "interior.png", "bg_motion": "pan_left", "transition": "whip_pan",
        "light_rays": True, "sepia": 0.05,
        "gap_before": 0.22, "gap_after": 0.20,
        "actors": [
            {"id": "sultan", "cx": 258, "cy": 1335, "scale": 0.72, "mood": "panic",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": 0.4,
             "sweat_drop": True},
            {"id": "admiral", "cx": 806, "cy": 1310, "scale": 0.76, "mood": "angry",
             "speaking": True, "motion": "talk_bounce", "enter_pop": True, "look_dx": -0.35},
        ],
        "sfx": [{"kind": "thud", "offset": 0.25, "gain_db": -8.0}],
    },
    {
        "text": "The Sultan said no.",
        "scene": "interior.png", "bg_motion": "zoom_in", "transition": "whip_pan",
        "impact_shake": True, "sepia": 0.04,
        "gap_before": 0.22, "gap_after": 0.28,
        "actors": [
            {"id": "sultan", "cx": 288, "cy": 1320, "scale": 0.77, "mood": "smug",
             "speaking": True, "motion": "talk_bounce", "enter_pop": True, "look_dx": 0.25},
            {"id": "admiral", "cx": 808, "cy": 1320, "scale": 0.74, "mood": "deadpan",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.4},
        ],
        "sfx": [{"kind": "ding", "offset": 0.75, "gain_db": -10.0}],
    },
    {
        "text": "At nine o'clock sharp, the Royal Navy opened fire.",
        "scene": "ships.png", "bg_motion": "pan_right", "transition": "whip_pan",
        "light_rays": True, "impact_shake": True, "particles": "rain",
        "gap_before": 0.24, "gap_after": 0.20,
        "actors": [
            {"id": "admiral", "cx": 812, "cy": 1360, "scale": 0.79, "mood": "angry",
             "speaking": False, "motion": "excited", "enter_pop": True, "look_dx": -0.38},
        ],
        "sfx": [{"kind": "boom", "offset": 1.45, "gain_db": -3.0},
                {"kind": "clink", "offset": 0.35, "gain_db": -9.0}],
    },
    {
        "text": "Thirty eight minutes later, it was all over.",
        "scene": "bombardment.png", "bg_motion": "zoom_in", "transition": "zoom_blur",
        "particles": "embers", "speed_lines": True, "impact_flash": True, "impact_shake": True,
        "sepia": 0.08,
        "gap_before": 0.26, "gap_after": 0.26,
        "actors": [
            {"id": "sultan", "cx": 258, "cy": 1325, "scale": 0.74, "mood": "panic",
             "speaking": False, "motion": "panic_tremble", "enter_pop": True, "look_dx": 0.3,
             "sweat_drop": True},
            {"id": "admiral", "cx": 812, "cy": 1310, "scale": 0.75, "mood": "smug",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.3},
        ],
        "sfx": [{"kind": "boom", "offset": 0.10, "gain_db": -1.0},
                {"kind": "whoosh", "offset": 0.55, "gain_db": -9.0}],
    },
    {
        "text": "The shortest war in history.",
        "scene": "finale.png", "bg_motion": "zoom_in", "transition": "zoom_blur",
        "particles": "dust", "light_rays": True,
        "gap_before": 0.30, "gap_after": 0.25,
        "actors": [
            {"id": "sultan", "cx": 242, "cy": 1490, "scale": 0.63, "mood": "deadpan",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": 0.28},
            {"id": "admiral", "cx": 828, "cy": 1490, "scale": 0.63, "mood": "smug",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": -0.28},
        ],
        "sfx": [{"kind": "sting", "offset": 0.0, "gain_db": -6.0}],
    },
    {
        "text": "Even the coffee was still warm.",
        "scene": "finale.png", "bg_motion": "pan_left", "transition": "zoom_blur",
        "particles": "dust",
        "gap_before": 0.24, "gap_after": 0.95,
        "actors": [
            {"id": "sultan", "cx": 540, "cy": 1425, "scale": 0.82, "mood": "deadpan",
             "speaking": False, "motion": "idle_bob", "enter_pop": True, "look_dx": 0.0},
        ],
        "sfx": [{"kind": "pop", "offset": 0.15, "gain_db": -8.0},
                {"kind": "clink", "offset": 0.80, "gain_db": -10.0}],
    },
]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build(out_dir, do_render=False, config_path=None):
    """Build the asset bundle. Custom stories reuse the generated plates and characters."""
    out_dir = os.path.abspath(out_dir)
    story = select_story(config_path)
    bg_dir = os.path.join(out_dir, "assets", "backgrounds")
    char_dir = os.path.join(out_dir, "assets", "characters")
    audio_dir = os.path.join(out_dir, "audio")
    lines_dir = os.path.join(audio_dir, "lines")
    for d in (bg_dir, char_dir, audio_dir, lines_dir):
        os.makedirs(d, exist_ok=True)

    # Background plates.
    scenes = {
        "harbor.png": make_harbor(),
        "interior.png": make_interior(),
        "ships.png": make_ships(),
        "bombardment.png": make_bombardment(),
        "finale.png": make_finale(),
    }
    bg_paths = {}
    for name, img in scenes.items():
        path = os.path.join(bg_dir, name)
        _save(img, path)
        bg_paths[name] = path
    # Custom stories may point at extra plates supplied alongside the story JSON.
    if config_path:
        extra_dir = os.path.dirname(os.path.abspath(config_path))
        for line in story:
            scene = line.get("scene", "")
            if scene not in bg_paths and os.path.isfile(os.path.join(extra_dir, scene)):
                bg_paths[scene] = os.path.join(extra_dir, scene)

    # Green-screen pose plates.
    sultan_img, sultan_face = make_sultan()
    admiral_img, admiral_face = make_admiral()
    sultan_path = os.path.join(char_dir, "sultan_pose.png")
    admiral_path = os.path.join(char_dir, "admiral_pose.png")
    sultan_img.save(sultan_path, "PNG")
    admiral_img.save(admiral_path, "PNG")
    known_ids = set()
    for line in story:
        for actor in line.get("actors", []):
            known_ids.add(actor["id"])
    unknown = known_ids - {"sultan", "admiral"}
    if unknown:
        raise ValueError(f"Unknown character ids in story: {sorted(unknown)}")

    # Narration, music and captions.
    voice_path, timings, captions, total_dur = build_voice(story, lines_dir)
    music_path = os.path.join(audio_dir, "march.wav")
    build_march(total_dur, music_path)

    # Contiguous scene beats, cut near the midpoint of each pause.
    cuts = [0.0]
    for i in range(1, len(story)):
        prev_end = timings[i - 1]["end"]
        cur_start = timings[i]["start"]
        cuts.append((prev_end + cur_start) / 2.0)
    cuts.append(total_dur)

    beats = []
    for i, line in enumerate(story):
        start, end = cuts[i], cuts[i + 1]
        beat = {
            "start": round(start, 3),
            "end": round(end, 3),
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
        "title": "The 38-Minute War" if not config_path else "Custom short",
        "fps": 30,
        "width": W,
        "height": H,
        "audio_path": os.path.abspath(voice_path),
        "music_path": os.path.abspath(music_path),
        "script_text": " ".join(s["text"] for s in story),
        "captions": captions,
        "characters": {
            "sultan": {
                "pose_path": os.path.abspath(sultan_path),
                "key_mode": "pure",
                "face_spec": sultan_face,
                "tint": {"warm": 0.06, "dark": 0.03, "contrast": 1.04},
                "rim_color": [110, 215, 255],
                "rim_strength": 0.62,
            },
            "admiral": {
                "pose_path": os.path.abspath(admiral_path),
                "key_mode": "pure",
                "face_spec": admiral_face,
                "tint": {"cool": 0.08, "dark": 0.04, "contrast": 1.03},
                "rim_color": [190, 235, 255],
                "rim_strength": 0.62,
            },
        },
        "beats": beats,
        "sfx": [],
    }

    manifest_path = os.path.join(out_dir, "project.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Built demo assets in {out_dir}")
    print(f"Duration: {total_dur:.2f}s, beats: {len(beats)}, captions: {len(captions)}")

    if do_render:
        out_mp4 = os.path.join(out_dir, "final.mp4")
        qa_sheet = os.path.join(out_dir, "qa_sheet.jpg")
        rp.render_project(manifest_path, out_mp4, qa_sheet_path=qa_sheet)
        print(f"Rendered {out_mp4} and {qa_sheet}")

    return manifest_path


def main():
    parser = argparse.ArgumentParser(description="Build the 38-Minute War demo project for the Voggle 2.5D pipeline.")
    parser.add_argument("--out", default="build/demo", help="Output directory for assets, manifest and video.")
    parser.add_argument("--config", default=None, help="Optional custom story JSON. Scene/CG plate names are relative.")
    parser.add_argument("--render", action="store_true", help="Render final.mp4 + qa_sheet.jpg after building.")
    args = parser.parse_args()
    build(args.out, args.render, args.config)


if __name__ == "__main__":
    main()
