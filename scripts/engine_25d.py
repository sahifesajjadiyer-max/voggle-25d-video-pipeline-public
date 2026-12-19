"""Reusable 2.5D layered cutout, transparent-PNG cartoon-face, lighting, motion, VFX, and audio engine for 9:16 historical shorts."""

import math
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydub import AudioSegment
from scipy import ndimage
import scipy.io.wavfile as wavfile

W, H = 1080, 1920
FPS = 30


def resolve_font_path(preferred=None):
    """Return an existing bold sans-serif font path across Windows, macOS, and Linux."""
    candidates = []
    if preferred:
        candidates.append(preferred)
    candidates.extend([
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ])
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def ease_out_cubic(t):
    t = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t):
    t = max(0.0, min(1.0, float(t)))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t, s=1.70158):
    t = max(0.0, min(1.0, float(t)))
    t1 = t - 1.0
    return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)


def spring_pop(t, damping=7.5, freq=16.0):
    t = max(0.0, min(1.0, float(t)))
    return 1.0 - math.exp(-damping * t) * math.cos(freq * t)


def animate_character_motion(t_sec, style="idle_bob", phase=0.0):
    """Return (dx, dy, scale_mul, angle_deg) for lively 2.5D character motion."""
    w = 2.0 * math.pi * t_sec + phase
    if style == "idle_bob":
        return 0.0, math.sin(w * 1.1) * 5.0, 1.0 + 0.008 * math.sin(w * 1.1), math.sin(w * 0.55) * 1.2
    if style == "excited":
        return math.sin(w * 2.2) * 6.0, -abs(math.sin(w * 2.6)) * 14.0, 1.0 + 0.025 * math.sin(w * 2.6), math.sin(w * 2.2) * 3.0
    if style == "panic_tremble":
        return math.sin(w * 11.0) * 5.0, math.cos(w * 13.0) * 4.0, 1.0, math.sin(w * 9.0) * 2.5
    if style == "walk_hop":
        return 0.0, -abs(math.sin(w * 3.2)) * 22.0, 1.0, math.sin(w * 3.2) * 4.5
    if style == "talk_bounce":
        return 0.0, -abs(math.sin(w * 2.8)) * 8.0, 1.0 + 0.015 * math.sin(w * 2.8), math.sin(w * 1.4) * 1.8
    return 0.0, 0.0, 1.0, 0.0


def key_cutout(bgr, mode="pure"):
    """Border-seeded #00FF00 chroma-key with interior hole protection and green-spill suppression."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(bgr.astype(np.float32))
    g_dom = g - np.maximum(r, b)

    if mode == "studio":
        g_raw = (cv2.inRange(hsv, np.array([38, 60, 55]), np.array([86, 255, 255])) > 0) & (g_dom > 24)
    else:
        g_raw = (cv2.inRange(hsv, np.array([44, 130, 100]), np.array([80, 255, 255])) > 0) & (g_dom > 55)

    if mode == "slats":
        fg_bool = ~g_raw
    else:
        border_seed = np.zeros_like(g_raw, dtype=bool)
        border_seed[0, :] = g_raw[0, :]
        border_seed[-1, :] = g_raw[-1, :]
        border_seed[:, 0] = g_raw[:, 0]
        border_seed[:, -1] = g_raw[:, -1]
        bg_mask = ndimage.binary_propagation(border_seed, mask=g_raw)
        fg_bool = ndimage.binary_fill_holes(~bg_mask)

    fg_mask = (fg_bool.astype(np.uint8) * 255)
    fg_mask = cv2.erode(fg_mask, np.ones((3, 3), np.uint8), iterations=1)
    fg_mask = cv2.GaussianBlur(fg_mask, (3, 3), 0)

    spill = np.clip(g - np.maximum(r, b), 0, 255)
    g_clean = g - 0.92 * spill
    bgr_clean = cv2.merge([b, g_clean, r]).clip(0, 255).astype(np.uint8)
    return cv2.merge([bgr_clean[:, :, 0], bgr_clean[:, :, 1], bgr_clean[:, :, 2], fg_mask])


def tint_cutout(fg_bgra, warm=0.0, cool=0.0, dark=0.0, desat=0.0, contrast=1.0, sat=1.0):
    """Match foreground cutout color temperature, brightness, contrast, and saturation to the scene."""
    out = fg_bgra.copy()
    rgb = out[:, :, :3].astype(np.float32)
    if desat > 0 or sat != 1.0:
        gray = cv2.cvtColor(out[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None]
        if desat > 0:
            rgb = rgb * (1.0 - desat) + gray * desat
        if sat != 1.0:
            rgb = gray + (rgb - gray) * sat
    if contrast != 1.0:
        rgb = (rgb - 127.5) * contrast + 127.5
    if warm > 0:
        rgb[:, :, 2] = np.clip(rgb[:, :, 2] * (1.0 + 0.22 * warm), 0, 255)
        rgb[:, :, 1] = np.clip(rgb[:, :, 1] * (1.0 + 0.06 * warm), 0, 255)
        rgb[:, :, 0] = np.clip(rgb[:, :, 0] * (1.0 - 0.18 * warm), 0, 255)
    if cool > 0:
        rgb[:, :, 0] = np.clip(rgb[:, :, 0] * (1.0 + 0.20 * cool), 0, 255)
        rgb[:, :, 1] = np.clip(rgb[:, :, 1] * (1.0 + 0.04 * cool), 0, 255)
        rgb[:, :, 2] = np.clip(rgb[:, :, 2] * (1.0 - 0.16 * cool), 0, 255)
    if dark > 0:
        rgb *= (1.0 - dark)
    out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return out


def add_rim_light_and_shadow(
    fg_bgra,
    rim_color_bgr=(190, 235, 255),
    rim_strength=0.65,
    rim_px=6,
    drop_shadow=True,
    shadow_offset=(14, 18),
    shadow_blur=25,
    shadow_alpha=0.45,
):
    """Make foreground cutouts pop off the background with a cinematic rim light and soft drop shadow."""
    pad = max(rim_px, abs(shadow_offset[0]), abs(shadow_offset[1])) + shadow_blur + 4
    padded = cv2.copyMakeBorder(fg_bgra, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    alpha = padded[:, :, 3].astype(np.float32) / 255.0

    # Inner silhouette rim light
    k = max(3, rim_px * 2 + 1)
    eroded = cv2.erode(alpha, np.ones((k, k), np.uint8), iterations=1)
    rim_mask = np.clip(alpha - eroded, 0.0, 1.0)
    rim_mask = cv2.GaussianBlur(rim_mask, (max(3, (rim_px | 1)), max(3, (rim_px | 1))), 0)
    rim_mask = np.clip(rim_mask * rim_strength, 0.0, 1.0)[:, :, None]

    fg_rgb = padded[:, :, :3].astype(np.float32)
    rim_col = np.array(rim_color_bgr, dtype=np.float32).reshape(1, 1, 3)
    fg_lit = np.clip(fg_rgb * (1.0 - rim_mask * 0.35) + rim_col * rim_mask, 0, 255).astype(np.uint8)
    fg_lit_bgra = np.dstack([fg_lit, padded[:, :, 3]])

    if not drop_shadow:
        return fg_lit_bgra

    ox, oy = shadow_offset
    M = np.float32([[1, 0, ox], [0, 1, oy]])
    sh_alpha = cv2.warpAffine(alpha, M, (padded.shape[1], padded.shape[0]), borderValue=0.0)
    sb = shadow_blur | 1
    sh_alpha = cv2.GaussianBlur(sh_alpha, (sb, sb), 0) * shadow_alpha
    sh_rgb = np.zeros((padded.shape[0], padded.shape[1], 3), dtype=np.float32)

    # Composite lit cutout over its own shadow
    fa = fg_lit_bgra[:, :, 3:4].astype(np.float32) / 255.0
    sa = sh_alpha[:, :, None]
    out_a = fa + sa * (1.0 - fa)
    safe_a = np.where(out_a > 1e-4, out_a, 1.0)
    out_rgb = (fg_lit_bgra[:, :, :3].astype(np.float32) * fa + sh_rgb * sa * (1.0 - fa)) / safe_a
    return np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8), np.clip(out_a * 255.0, 0, 255).astype(np.uint8)])


def apply_depth_of_field(bg_bgr, blur_k=5, darken=0.14, desat=0.12):
    """Subtle lens blur & dimming on background plates so foreground cutouts stand out sharply."""
    out = bg_bgr.copy()
    if blur_k >= 3:
        bk = blur_k | 1
        out = cv2.GaussianBlur(out, (bk, bk), 0)
    f = out.astype(np.float32)
    if desat > 0:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)[:, :, None]
        f = f * (1.0 - desat) + gray * desat
    if darken > 0:
        f *= (1.0 - darken)
    return np.clip(f, 0, 255).astype(np.uint8)


def extract_rms_envelope(mp3_path, fps=FPS):
    """Return (duration_sec, sample_rate, per_frame_rms_list) for dialogue-only mouth animation."""
    audio = AudioSegment.from_file(mp3_path)
    duration = len(audio) / 1000.0
    total_frames = int(math.ceil(duration * fps))
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
    if audio.channels > 1:
        samples = samples.reshape((-1, audio.channels)).mean(axis=1)
    samples /= (np.max(np.abs(samples)) + 1e-6)
    sr = audio.frame_rate

    frame_rms = []
    for f in range(total_frames):
        i0, i1 = int((f / fps) * sr), int(((f + 1) / fps) * sr)
        seg = samples[i0:min(i1, len(samples))]
        frame_rms.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) > 0 else 0.0)
    return duration, sr, frame_rms


def draw_ref_style_face(
    img_bgra,
    face_spec,
    mood="neutral",
    speaking=False,
    mouth_open=0.0,
    blink=False,
    look_dx=0.0,
    look_dy=0.0,
    sweat_drop=False,
):
    """Transparent-PNG hand-drawn cartoon eyes & mouths (ZERO flat skin boxes or oval patches).
    Set speaking=True ONLY during that character's actual spoken dialogue lines.
    mood: 'smug' | 'laugh' | 'panic' | 'worried' | 'angry' | 'deadpan' | 'shocked' | 'neutral'
    """
    le, re, mo, r = face_spec
    rgba_pil = Image.fromarray(cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2RGBA))
    overlay = Image.new("RGBA", rgba_pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    ew, eh = int(r * 1.18), int(r * 1.28)
    for idx_e, (ex, ey) in enumerate([le, re]):
        is_left = (idx_e == 0)
        if blink:
            draw.arc([ex - ew, ey - eh // 2, ex + ew, ey + eh // 2], start=10, end=170, fill=(18, 16, 16, 255), width=4)
            continue

        if mood == "shocked":
            draw.ellipse([ex - int(ew * 1.22), ey - int(eh * 1.28), ex + int(ew * 1.22), ey + int(eh * 1.28)], fill=(252, 252, 250, 255), outline=(16, 14, 14, 255), width=3)
        elif mood in ("panic", "worried"):
            pts = []
            for a_deg in range(0, 360, 12):
                a = math.radians(a_deg)
                px = math.cos(a) * ew * 1.08
                py = math.sin(a) * eh * 1.15
                if py < 0:
                    tilt = (-0.22 if is_left else 0.22) * (px / max(1, ew))
                    py = py * (1.0 - tilt)
                pts.append((ex + px, ey + py))
            draw.polygon(pts, fill=(252, 252, 250, 255))
            draw.line(pts + [pts[0]], fill=(16, 14, 14, 255), width=3, joint="curve")
        elif mood == "angry":
            pts = []
            for a_deg in range(0, 360, 12):
                a = math.radians(a_deg)
                px = math.cos(a) * ew * 1.05
                py = math.sin(a) * eh * 1.02
                slope_y = (-eh * 0.28) + ((0.42 if is_left else -0.42) * px)
                if py < slope_y:
                    py = slope_y
                pts.append((ex + px, ey + py))
            draw.polygon(pts, fill=(252, 252, 250, 255))
            draw.line(pts + [pts[0]], fill=(16, 14, 14, 255), width=3, joint="curve")
        elif mood == "deadpan":
            pts = []
            for a_deg in range(0, 360, 12):
                a = math.radians(a_deg)
                px = math.cos(a) * ew * 1.05
                py = math.sin(a) * eh * 0.95
                if py < -eh * 0.12:
                    py = -eh * 0.12
                pts.append((ex + px, ey + py))
            draw.polygon(pts, fill=(252, 252, 250, 255))
            draw.line(pts + [pts[0]], fill=(16, 14, 14, 255), width=3, joint="curve")
        elif mood == "smug":
            scale_e = 1.06 if not is_left else 0.96
            draw.ellipse([ex - int(ew * scale_e), ey - int(eh * 0.95 * scale_e), ex + int(ew * scale_e), ey + int(eh * 0.95 * scale_e)], fill=(252, 252, 250, 255), outline=(16, 14, 14, 255), width=3)
        else:
            draw.ellipse([ex - ew, ey - eh, ex + ew, ey + eh], fill=(252, 252, 250, 255), outline=(16, 14, 14, 255), width=3)

        pr = max(2, int(r * (0.18 if mood == "shocked" else (0.24 if mood in ("panic", "worried") else 0.29))))
        px = int(ex + look_dx * ew * 0.36)
        py = int(ey + look_dy * eh * 0.36 + (3 if mood == "deadpan" else 0))
        draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(14, 12, 12, 255))

    mx, my = mo
    mw = int(r * 1.55)
    tongue_col = (232, 110, 108, 255)

    if speaking:
        mh = max(8, int(r * (0.58 + 0.95 * mouth_open)))
        draw.rounded_rectangle([mx - mw, my - int(mh * 0.75), mx + mw, my + int(mh * 0.85)], radius=int(mh * 0.65), fill=(22, 18, 20, 255), outline=(14, 12, 12, 255), width=3)
        tw, th = int(mw * 0.56), max(4, int(mh * 0.42))
        draw.rectangle([mx - tw, my - int(mh * 0.72), mx + tw, my - int(mh * 0.72) + th], fill=(252, 252, 250, 255), outline=(16, 14, 14, 255), width=2)
        draw.line([(mx, my - int(mh * 0.72)), (mx, my - int(mh * 0.72) + th)], fill=(16, 14, 14, 255), width=2)
        draw.chord([mx - int(mw * 0.58), my + int(mh * 0.12), mx + int(mw * 0.58), my + int(mh * 0.86)], start=180, end=360, fill=tongue_col, outline=(16, 14, 14, 255), width=2)
    elif mood == "shocked":
        draw.ellipse([mx - int(r * 0.65), my - int(r * 0.75), mx + int(r * 0.65), my + int(r * 0.75)], fill=(22, 18, 20, 255), outline=(14, 12, 12, 255), width=3)
    elif mood in ("laugh", "smug"):
        mh = int(r * (1.25 if mood == "laugh" else 0.95))
        pts = [
            (mx - mw, my - int(mh * 0.25)), (mx, my - int(mh * 0.05)), (mx + mw, my - int(mh * 0.35)),
            (mx + int(mw * 0.85), my + int(mh * 0.55)), (mx + int(mw * 0.35), my + int(mh * 0.92)),
            (mx - int(mw * 0.35), my + int(mh * 0.92)), (mx - int(mw * 0.85), my + int(mh * 0.55)),
        ]
        draw.polygon(pts, fill=(22, 18, 20, 255))
        draw.line(pts + [pts[0]], fill=(14, 12, 12, 255), width=3, joint="curve")
        draw.chord([mx - int(mw * 0.48), my + int(mh * 0.32), mx + int(mw * 0.52), my + int(mh * 0.96)], start=180, end=360, fill=tongue_col, outline=(14, 12, 12, 255), width=2)
    elif mood in ("panic", "worried"):
        mh = int(r * (1.18 if mood == "panic" else 0.95))
        pts = [
            (mx - mw, my + int(mh * 0.65)), (mx - int(mw * 0.92), my - int(mh * 0.30)),
            (mx - int(mw * 0.45), my - int(mh * 0.72)), (mx + int(mw * 0.45), my - int(mh * 0.72)),
            (mx + int(mw * 0.92), my - int(mh * 0.30)), (mx + mw, my + int(mh * 0.65)),
        ]
        draw.polygon(pts, fill=(22, 18, 20, 255))
        draw.line(pts + [pts[0]], fill=(14, 12, 12, 255), width=3, joint="curve")
        tw, th = int(mw * 0.46), max(5, int(mh * 0.46))
        draw.rectangle([mx - tw, my - int(mh * 0.68), mx + tw, my - int(mh * 0.68) + th], fill=(252, 252, 250, 255), outline=(14, 12, 12, 255), width=2)
        draw.line([(mx, my - int(mh * 0.68)), (mx, my - int(mh * 0.68) + th)], fill=(14, 12, 12, 255), width=2)
        draw.chord([mx - int(mw * 0.48), my + int(mh * 0.25), mx + int(mw * 0.48), my + int(mh * 0.72)], start=180, end=360, fill=tongue_col, outline=(14, 12, 12, 255), width=2)
    elif mood == "angry":
        mh = int(r * 0.85)
        draw.rounded_rectangle([mx - mw, my - int(mh * 0.5), mx + mw, my + int(mh * 0.55)], radius=8, fill=(252, 252, 250, 255), outline=(14, 12, 12, 255), width=3)
        draw.line([(mx - mw, my), (mx + mw, my)], fill=(14, 12, 12, 255), width=2)
        for gx in (-mw // 2, 0, mw // 2):
            draw.line([(mx + gx, my - int(mh * 0.5)), (mx + gx, my + int(mh * 0.55))], fill=(14, 12, 12, 255), width=2)
    else:
        draw.line([(mx - int(mw * 0.65), my), (mx + int(mw * 0.65), my)], fill=(16, 14, 14, 255), width=4)

    if sweat_drop:
        sx, sy = int(re[0] + ew * 1.9), int(re[1] - eh * 0.7)
        sw, sh = max(5, int(r * 0.45)), max(8, int(r * 0.85))
        drop_pts = [(sx, sy - sh), (sx + sw, sy + int(sh * 0.3)), (sx, sy + sh), (sx - sw, sy + int(sh * 0.3))]
        draw.polygon(drop_pts, fill=(130, 215, 255, 235), outline=(20, 40, 70, 255))

    return cv2.cvtColor(np.array(Image.alpha_composite(rgba_pil, overlay)), cv2.COLOR_RGBA2BGRA)


def transform_bg(img, scale=1.0, dx=0.0, dy=0.0, out_w=W, out_h=H):
    h, w = img.shape[:2]
    M = np.float32([[scale, 0, w * (1 - scale) / 2 + dx], [0, scale, h * (1 - scale) / 2 + dy]])
    return cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def squash_stretch_rgba(fg_rgba, sx=1.0, sy=1.0):
    if abs(sx - 1.0) < 0.005 and abs(sy - 1.0) < 0.005:
        return fg_rgba
    fh, fw = fg_rgba.shape[:2]
    nw, nh = max(2, int(fw * sx)), max(2, int(fh * sy))
    return cv2.resize(fg_rgba, (nw, nh), interpolation=cv2.INTER_LINEAR)


def overlay_rgba(canvas, fg_rgba, cx, cy, scale=1.0, angle_deg=0.0, flip_x=False):
    fg = cv2.flip(fg_rgba, 1) if flip_x else fg_rgba
    fh, fw = fg.shape[:2]
    nw, nh = max(2, int(fw * scale)), max(2, int(fh * scale))
    fg_r = cv2.resize(fg, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if abs(angle_deg) > 0.05:
        M = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle_deg, 1.0)
        fg_r = cv2.warpAffine(fg_r, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    ch, cw = canvas.shape[:2]
    x0, y0 = int(cx - nw / 2), int(cy - nh / 2)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(cw, x0 + nw), min(ch, y0 + nh)
    if cx0 >= cx1 or cy0 >= cy1:
        return canvas
    fx0, fy0 = cx0 - x0, cy0 - y0
    fx1, fy1 = fx0 + (cx1 - cx0), fy0 + (cy1 - cy0)
    alpha = fg_r[fy0:fy1, fx0:fx1, 3:4].astype(np.float32) / 255.0
    roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    fg_rgb = fg_r[fy0:fy1, fx0:fx1, :3].astype(np.float32)
    canvas[cy0:cy1, cx0:cx1] = (fg_rgb * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    return canvas


def overlay_blurred_occlusion(canvas, fg_bgra, cx, cy, scale=1.0, blur_k=19):
    fh, fw = fg_bgra.shape[:2]
    nw, nh = max(4, int(fw * scale)), max(4, int(fh * scale))
    rs = cv2.resize(fg_bgra, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rs = cv2.GaussianBlur(rs, (blur_k | 1, blur_k | 1), 0)
    rs[:, :, :3] = (rs[:, :, :3].astype(np.float32) * 0.48).astype(np.uint8)
    return overlay_rgba(canvas, rs, cx, cy, scale=1.0)


def draw_atmospheric_particles(frame, frame_idx, kind="dust", seed=42, intensity=1.0):
    """Add drifting dust motes, rising embers, snow, or rain streaks for 2.5D atmosphere."""
    rng = np.random.default_rng(seed)
    h, w = frame.shape[:2]
    count = int((45 if kind in ("dust", "embers") else 70) * intensity)
    overlay = frame.copy()
    for _ in range(count):
        x0 = rng.integers(0, w)
        y0 = rng.integers(0, h)
        sp = rng.uniform(0.8, 2.8)
        if kind == "embers":
            x = int((x0 + math.sin(frame_idx * 0.08 + x0) * 18) % w)
            y = int((y0 - frame_idx * sp * 3.5) % h)
            rad = int(rng.integers(2, 5))
            cv2.circle(overlay, (x, y), rad, (40, 140, 255), -1, cv2.LINE_AA)
        elif kind == "rain":
            x = int((x0 - frame_idx * 4.0 * sp) % w)
            y = int((y0 + frame_idx * 18.0 * sp) % h)
            cv2.line(overlay, (x, y), (x - 8, y + 32), (210, 220, 235), 1, cv2.LINE_AA)
        elif kind == "snow":
            x = int((x0 + math.sin(frame_idx * 0.05 + y0) * 22) % w)
            y = int((y0 + frame_idx * sp * 2.2) % h)
            cv2.circle(overlay, (x, y), int(rng.integers(2, 5)), (245, 248, 255), -1, cv2.LINE_AA)
        else:  # golden dust motes
            x = int((x0 + frame_idx * 0.6 * sp + math.sin(frame_idx * 0.04 + y0) * 12) % w)
            y = int((y0 + math.cos(frame_idx * 0.03 + x0) * 10) % h)
            rad = int(rng.integers(2, 4))
            cv2.circle(overlay, (x, y), rad, (175, 225, 255), -1, cv2.LINE_AA)
    alpha = 0.35 if kind in ("dust", "rain") else 0.55
    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


def draw_light_rays(frame, origin=(540, -100), color_bgr=(170, 225, 255), strength=0.16):
    """Add soft volumetric light shafts from above/off-screen."""
    h, w = frame.shape[:2]
    rays = np.zeros_like(frame, dtype=np.float32)
    ox, oy = origin
    for angle, spread in [(-24, 9), (-8, 12), (10, 10), (26, 8)]:
        p1 = (int(ox + math.tan(math.radians(angle - spread)) * (h - oy)), h)
        p2 = (int(ox + math.tan(math.radians(angle + spread)) * (h - oy)), h)
        cv2.fillPoly(rays, [np.array([(ox, oy), p1, p2], dtype=np.int32)], color_bgr)
    rays = cv2.GaussianBlur(rays, (95, 95), 0)
    return np.clip(frame.astype(np.float32) + rays * strength, 0, 255).astype(np.uint8)


def draw_comic_speed_lines(frame, center=(540, 880), intensity=0.55, seed=0):
    """Radial comic speed lines around the edges for dramatic shouts, reveals, or panic beats."""
    rng = np.random.default_rng(seed)
    h, w = frame.shape[:2]
    cx, cy = center
    overlay = frame.copy()
    for _ in range(int(75 * intensity)):
        ang = rng.uniform(0, 2 * math.pi)
        r_in = rng.uniform(320, 480)
        r_out = 1350
        p0 = (int(cx + math.cos(ang) * r_in), int(cy + math.sin(ang) * r_in))
        p1 = (int(cx + math.cos(ang) * r_out), int(cy + math.sin(ang) * r_out))
        col = (250, 250, 250) if rng.random() > 0.35 else (20, 20, 25)
        cv2.line(overlay, p0, p1, col, int(rng.integers(2, 5)), cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.32 * intensity, frame, 1.0 - 0.32 * intensity, 0)


def draw_impact_flash(frame, progress, color_bgr=(255, 255, 255)):
    """Brief flash decaying from progress=0 to 1 for impacts, explosions, or punchlines."""
    amt = max(0.0, 0.65 * math.exp(-progress * 9.0))
    if amt < 0.02:
        return frame
    flash = np.full_like(frame, color_bgr, dtype=np.float32)
    return np.clip(frame.astype(np.float32) * (1.0 - amt) + flash * amt, 0, 255).astype(np.uint8)


def draw_map_pin(canvas, px, py, drop_t=0.0):
    py_cur = int(py - max(0.0, drop_t) * 140)
    cv2.ellipse(canvas, (px + 10, py + 10), (16, 8), 0, 0, 360, (25, 20, 15), -1, cv2.LINE_AA)
    cv2.line(canvas, (px, py_cur), (px, py_cur - 26), (185, 185, 195), 5, cv2.LINE_AA)
    cv2.circle(canvas, (px, py_cur - 34), 22, (30, 30, 215), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px, py_cur - 34), 22, (15, 15, 110), 3, cv2.LINE_AA)
    cv2.circle(canvas, (px - 7, py_cur - 41), 6, (180, 180, 255), -1, cv2.LINE_AA)


def radial_zoom_blur(img, strength=0.14):
    h, w = img.shape[:2]
    acc = np.zeros_like(img, dtype=np.float32)
    for i in range(7):
        s = 1.0 + strength * (i / 6.0)
        M = np.float32([[s, 0, w * (1 - s) / 2], [0, s, h * (1 - s) / 2]])
        acc += cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return (acc / 7.0).astype(np.uint8)


def horiz_whip_blur(img, ksize=41):
    ksize = ksize | 1
    k = np.zeros((ksize, ksize), dtype=np.float32)
    k[ksize // 2, :] = 1.0 / ksize
    return cv2.filter2D(img, -1, k)


def build_vignette_mask(w=W, h=H):
    yg, xg = np.ogrid[:h, :w]
    dist = np.sqrt(((xg - w / 2) / (w * 0.62)) ** 2 + ((yg - h / 2) / (h * 0.58)) ** 2)
    return np.clip(1.0 - 0.55 * (dist ** 2.2), 0.35, 1.0).astype(np.float32)[:, :, None]


def apply_grade_and_vignette(frame, vignette_mask, sepia=0.0):
    f = frame.astype(np.float32)
    if sepia > 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sep = np.stack([gray * 0.82, gray * 0.94, gray * 1.05], axis=-1)
        f = f * (1 - sepia) + sep * sepia
    return np.clip(f * vignette_mask, 0, 255).astype(np.uint8)


def draw_caption(
    frame,
    word,
    progress,
    font_path=None,
    color_rgb=(255, 255, 255),
    y_ratio=0.68,
    base_size=88,
):
    """Render razor-sharp single-word pop-in captions with cross-platform font resolution."""
    if not word:
        return frame
    h, w = frame.shape[:2]
    pop = 0.82 + 0.22 * ease_out_back(min(1.0, progress * 3.5))
    resolved = resolve_font_path(font_path)
    size_px = max(24, int(base_size * pop))
    font = ImageFont.truetype(resolved, size_px) if resolved else ImageFont.load_default()
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    bbox = draw.textbbox((0, 0), word, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx, ty = (w - tw) // 2, int(h * y_ratio) - th // 2
    draw.text((tx + 5, ty + 7), word, font=font, fill=(0, 0, 0), stroke_width=12, stroke_fill=(0, 0, 0))
    draw.text((tx, ty), word, font=font, fill=color_rgb, stroke_width=9, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def synthesize_sfx_wav(out_wav_path, kind="pop", sr=44100):
    """Generate clean procedural SFX WAVs ('pop', 'whoosh', 'thud', 'boom', 'ding', 'clink', 'sting')."""
    if kind == "pop":
        dur = 0.09
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        freq = 240.0 + 520.0 * np.exp(-t * 38.0)
        sig = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t * 42.0) * 0.7
    elif kind == "whoosh":
        dur = 0.26
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        noise = np.random.default_rng(7).standard_normal(len(t))
        env = np.sin(np.pi * t / dur) ** 1.6
        sig = np.convolve(noise, np.ones(18) / 18.0, mode="same") * env * 0.55
    elif kind == "thud":
        dur = 0.22
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        freq = 140.0 * np.exp(-t * 14.0) + 42.0
        sig = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t * 18.0) * 0.85
    elif kind == "boom":
        dur = 0.85
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sub = np.sin(2 * np.pi * (95.0 * np.exp(-t * 4.5) + 32.0) * t) * np.exp(-t * 4.0)
        rumble = np.convolve(np.random.default_rng(11).standard_normal(len(t)), np.ones(45) / 45.0, mode="same") * np.exp(-t * 5.0)
        sig = (sub * 0.7 + rumble * 0.5) * 0.85
    elif kind == "ding":
        dur = 0.45
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = (np.sin(2 * np.pi * 1320 * t) + 0.4 * np.sin(2 * np.pi * 2640 * t)) * np.exp(-t * 9.0) * 0.45
    elif kind == "clink":
        dur = 0.18
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = (np.sin(2 * np.pi * 2150 * t) + 0.6 * np.sin(2 * np.pi * 3420 * t)) * np.exp(-t * 24.0) * 0.5
    else:  # sting
        dur = 0.55
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 554.37 * t) + np.sin(2 * np.pi * 659.25 * t)) * np.exp(-t * 4.5) * 0.35

    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(out_wav_path, sr, pcm)
    return out_wav_path
