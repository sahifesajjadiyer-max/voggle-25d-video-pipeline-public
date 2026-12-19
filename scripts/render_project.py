"""End-to-end 2.5D video render pipeline for Voggle-style 9:16 historical comedy shorts.

Takes a JSON project manifest (audio, characters, beats, SFX) and renders a
1080x1920 H.264/AAC MP4 + 6-frame QA contact sheet using scripts/engine_25d.py.
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import cv2
import numpy as np
from pydub import AudioSegment
from pydub.silence import detect_nonsilent

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_25d as eng


def _clean_word(w):
    return re.sub(r"[^\w'!?.-]", "", w).strip()


def extract_word_timings(audio_path, script_text=None):
    """Return list of dicts: {word, start, end, highlight} using Whisper or silence-chunk alignment."""
    # 1. Try faster-whisper
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(audio_path, word_timestamps=True)
        out = []
        for seg in segments:
            for w in (seg.words or []):
                txt = _clean_word(w.word)
                if txt:
                    out.append({"word": txt.upper(), "start": float(w.start), "end": float(w.end), "highlight": txt.endswith(("!", "?"))})
        if out:
            return out
    except Exception:
        pass

    # 2. Try openai-whisper
    try:
        import whisper
        model = whisper.load_model("base")
        res = model.transcribe(audio_path, word_timestamps=True)
        out = []
        for seg in res.get("segments", []):
            for w in seg.get("words", []):
                txt = _clean_word(w.get("word", ""))
                if txt:
                    out.append({"word": txt.upper(), "start": float(w["start"]), "end": float(w["end"]), "highlight": txt.endswith(("!", "?"))})
        if out:
            return out
    except Exception:
        pass

    # 3. Fallback: pydub nonsilent chunks + proportional word distribution
    audio = AudioSegment.from_file(audio_path)
    dur = len(audio) / 1000.0
    words = [_clean_word(w) for w in (script_text or "").split() if _clean_word(w)]
    if not words:
        return []

    chunks = detect_nonsilent(audio, min_silence_len=160, silence_thresh=audio.dBFS - 18)
    if not chunks:
        chunks = [(0, int(dur * 1000))]

    total_speech_ms = sum(e - s for s, e in chunks)
    out = []
    word_idx = 0
    for c_idx, (cs, ce) in enumerate(chunks):
        c_dur = ce - cs
        n_words = len(words) - word_idx if c_idx == len(chunks) - 1 else max(1, round(len(words) * (c_dur / max(1, total_speech_ms))))
        n_words = min(n_words, len(words) - word_idx)
        if n_words <= 0:
            break
        step = (c_dur / 1000.0) / n_words
        for j in range(n_words):
            w_txt = words[word_idx]
            st = (cs / 1000.0) + j * step
            en = st + step
            out.append({"word": w_txt.upper(), "start": st, "end": en, "highlight": w_txt.endswith(("!", "?"))})
            word_idx += 1
    return out


def mix_audio_track(voice_path, total_dur_sec, sfx_events, out_wav_path, music_path=None, music_db=-18.0):
    """Mix voiceover + optional underscore + procedural/custom SFX into a single WAV."""
    voice = AudioSegment.from_file(voice_path)
    base = AudioSegment.silent(duration=int(math.ceil(total_dur_sec * 1000)))
    base = base.overlay(voice)

    if music_path and os.path.isfile(music_path):
        mus = AudioSegment.from_file(music_path) + music_db
        while len(mus) < len(base):
            mus += mus
        mus = mus[:len(base)].fade_in(400).fade_out(900)
        base = base.overlay(mus)

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, ev in enumerate(sfx_events or []):
            t_ms = max(0, int(float(ev.get("time", 0.0)) * 1000))
            gain_db = float(ev.get("gain_db", -5.0))
            sfx_path = ev.get("path")
            if not sfx_path or not os.path.isfile(sfx_path):
                sfx_path = os.path.join(tmpdir, f"sfx_{idx}.wav")
                eng.synthesize_sfx_wav(sfx_path, kind=ev.get("kind", "pop"))
            seg = AudioSegment.from_file(sfx_path) + gain_db
            base = base.overlay(seg, position=t_ms)

    base.export(out_wav_path, format="wav")
    return out_wav_path


def _load_keyed_character(char_cfg):
    bgr = cv2.imread(char_cfg["pose_path"])
    if bgr is None:
        raise FileNotFoundError(f"Missing character pose image: {char_cfg['pose_path']}")
    bgra = eng.key_cutout(bgr, mode=char_cfg.get("key_mode", "pure"))
    tint = char_cfg.get("tint", {})
    if tint:
        bgra = eng.tint_cutout(bgra, **tint)
    return bgra


def render_project(manifest_path, output_mp4_path, qa_sheet_path=None):
    """Render a complete 9:16 2.5D video from a JSON manifest."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    fps = int(cfg.get("fps", eng.FPS))
    w, h = int(cfg.get("width", eng.W)), int(cfg.get("height", eng.H))
    audio_path = cfg["audio_path"]
    dur_sec, _, frame_rms = eng.extract_rms_envelope(audio_path, fps=fps)
    total_frames = int(math.ceil(dur_sec * fps))

    # Preload & key characters (draw face per-frame before rim/shadow/rotation)
    char_cache = {}
    for cid, ccfg in cfg.get("characters", {}).items():
        char_cache[cid] = {
            "base": _load_keyed_character(ccfg),
            "face_spec": tuple(ccfg["face_spec"]),
            "rim_color": tuple(ccfg.get("rim_color", [190, 235, 255])),
            "rim_strength": float(ccfg.get("rim_strength", 0.65)),
        }

    # Preload backgrounds
    bg_cache = {}
    for beat in cfg.get("beats", []):
        bp = beat["bg_path"]
        if bp not in bg_cache:
            img = cv2.imread(bp)
            if img is None:
                raise FileNotFoundError(f"Missing background plate: {bp}")
            bg_cache[bp] = cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)

    captions = cfg.get("captions") or extract_word_timings(audio_path, cfg.get("script_text"))
    vignette = eng.build_vignette_mask(w, h)

    # Collect SFX from beats
    sfx_events = list(cfg.get("sfx", []))
    for b in cfg.get("beats", []):
        for s in b.get("sfx", []):
            sfx_events.append(s)

    with tempfile.TemporaryDirectory() as tmpdir:
        mixed_wav = os.path.join(tmpdir, "mixed_audio.wav")
        mix_audio_track(audio_path, dur_sec, sfx_events, mixed_wav, cfg.get("music_path"))

        raw_mp4 = os.path.join(tmpdir, "video_only.mp4")
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
            raw_mp4,
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

        qa_samples = []
        qa_indices = set(np.linspace(0, max(0, total_frames - 1), 6, dtype=int).tolist())
        beats = cfg.get("beats", [])

        for f_idx in range(total_frames):
            t_sec = f_idx / float(fps)
            beat = next((b for b in beats if b["start"] <= t_sec < b["end"]), beats[-1] if beats else None)
            if beat is None:
                frame = np.zeros((h, w, 3), dtype=np.uint8)
            else:
                b_dur = max(0.05, beat["end"] - beat["start"])
                b_prog = (t_sec - beat["start"]) / b_dur
                bg = bg_cache[beat["bg_path"]].copy()

                # Depth-of-field separation so cutouts pop
                dof = beat.get("dof", {"blur_k": 5, "darken": 0.14, "desat": 0.10})
                if dof:
                    bg = eng.apply_depth_of_field(bg, **dof)

                # Smooth background camera motion
                bm = beat.get("bg_motion", "zoom_in")
                ease_p = eng.ease_in_out_cubic(b_prog)
                if bm == "zoom_in":
                    frame = eng.transform_bg(bg, scale=1.0 + 0.08 * ease_p, out_w=w, out_h=h)
                elif bm == "pan_right":
                    frame = eng.transform_bg(bg, scale=1.10, dx=-45 + 90 * ease_p, out_w=w, out_h=h)
                elif bm == "pan_left":
                    frame = eng.transform_bg(bg, scale=1.10, dx=45 - 90 * ease_p, out_w=w, out_h=h)
                else:
                    frame = bg

                # Subtle impact shake (3-7px max)
                if beat.get("impact_shake") and b_prog < 0.28:
                    amp = 6.0 * (1.0 - b_prog / 0.28)
                    sx = int(math.sin(f_idx * 2.7) * amp)
                    sy = int(math.cos(f_idx * 3.3) * amp)
                    frame = eng.transform_bg(frame, scale=1.02, dx=sx, dy=sy, out_w=w, out_h=h)

                if beat.get("light_rays"):
                    frame = eng.draw_light_rays(frame)

                # Actors
                rms = frame_rms[f_idx] if f_idx < len(frame_rms) else 0.0
                for a_idx, actor in enumerate(beat.get("actors", [])):
                    c_data = char_cache[actor["id"]]
                    blink = (f_idx % 95) in (0, 1, 2)
                    face_img = eng.draw_ref_style_face(
                        c_data["base"],
                        c_data["face_spec"],
                        mood=actor.get("mood", "neutral"),
                        speaking=bool(actor.get("speaking", False)),
                        mouth_open=min(1.0, rms * 2.8),
                        blink=blink,
                        look_dx=float(actor.get("look_dx", 0.0)),
                        look_dy=float(actor.get("look_dy", 0.0)),
                        sweat_drop=bool(actor.get("sweat_drop", False)),
                    )
                    face_img = eng.add_rim_light_and_shadow(
                        face_img,
                        rim_color_bgr=c_data["rim_color"],
                        rim_strength=c_data["rim_strength"],
                    )
                    mdx, mdy, msc, mang = eng.animate_character_motion(
                        t_sec, style=actor.get("motion", "idle_bob"), phase=a_idx * 1.4
                    )
                    pop_sc = eng.ease_out_back(min(1.0, b_prog / 0.18)) if actor.get("enter_pop") else 1.0
                    eng.overlay_rgba(
                        frame,
                        face_img,
                        float(actor["cx"]) + mdx,
                        float(actor["cy"]) + mdy,
                        scale=float(actor.get("scale", 1.0)) * msc * pop_sc,
                        angle_deg=float(actor.get("angle", 0.0)) + mang,
                        flip_x=bool(actor.get("flip_x", False)),
                    )

                if beat.get("map_pin"):
                    mp = beat["map_pin"]
                    drop_t = max(0.0, 1.0 - max(0.0, t_sec - mp.get("drop_start", beat["start"])) / 0.25)
                    eng.draw_map_pin(frame, int(mp["x"]), int(mp["y"]), drop_t=drop_t)

                if beat.get("particles"):
                    frame = eng.draw_atmospheric_particles(frame, f_idx, kind=beat["particles"])
                if beat.get("speed_lines"):
                    frame = eng.draw_comic_speed_lines(frame, seed=f_idx // 2)
                if beat.get("impact_flash") and b_prog < 0.15:
                    frame = eng.draw_impact_flash(frame, b_prog / 0.15)

                # Transition blur on cut-in
                trans = beat.get("transition")
                if trans == "zoom_blur" and b_prog < 0.12:
                    frame = eng.radial_zoom_blur(frame, strength=0.14 * (1.0 - b_prog / 0.12))
                elif trans == "whip_pan" and b_prog < 0.12:
                    frame = eng.horiz_whip_blur(frame, ksize=35)

                frame = eng.apply_grade_and_vignette(frame, vignette, sepia=float(beat.get("sepia", 0.0)))

            # Single-word pop-in captions ALWAYS drawn last
            cap = next((c for c in captions if c["start"] <= t_sec < c["end"]), None)
            if cap:
                c_prog = (t_sec - cap["start"]) / max(0.05, cap["end"] - cap["start"])
                col = (255, 225, 45) if cap.get("highlight") else (255, 255, 255)
                frame = eng.draw_caption(frame, cap["word"], c_prog, color_rgb=col)

            if f_idx in qa_indices:
                qa_samples.append(cv2.resize(frame, (360, 640)))

            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        # Already closed stdin; communicate() would try to flush it again.
        proc.stdin = None
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg video encode failed: {err.decode('utf-8', errors='ignore')}")

        # Mux audio + video with faststart
        mux_cmd = [
            "ffmpeg", "-y", "-i", raw_mp4, "-i", mixed_wav,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-shortest", output_mp4_path,
        ]
        subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    if qa_sheet_path and qa_samples:
        while len(qa_samples) < 6:
            qa_samples.append(qa_samples[-1])
        row1 = np.hstack(qa_samples[:3])
        row2 = np.hstack(qa_samples[3:6])
        cv2.imwrite(qa_sheet_path, np.vstack([row1, row2]))

    return output_mp4_path
