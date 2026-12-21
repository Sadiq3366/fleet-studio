"""Reference mode: measure a simulation compilation (local MP4) with code only - no AI service - and turn it into a recipe.

  python runner/sims/reference.py analyse  video.mp4  --out report_dir        -> report.json, report.md, segment pictures
  python runner/sims/make.py --recipe report_dir/report.json ...              -> an ORIGINAL video built from the recipe

What it can measure reliably: where the simulations start and end, their length, how dark/colourful they are, where the
arena and the text are, how the number of objects / the filled area / the motion change over time, and the sound.
What it can NOT do: name a mechanic ("a flytrap eats balls"). It only guesses a FAMILY from the measured behaviour,
with a confidence; below 0.5 it says "not identified". Nothing of the reference (frames, sound, text, art) is reused.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import wave

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 5                                                       # analysis frames per second
W, H = 480, 270


def ffmpeg():
    return shutil.which("ffmpeg") or "ffmpeg"


def probe(path):
    out = subprocess.run([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-show_entries",
                          "format=duration:stream=codec_type,width,height,r_frame_rate", "-of", "json", path],
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"not a readable video: {out.stderr.strip()[:200]}")
    j = json.loads(out.stdout)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v:
        raise RuntimeError("the file has no video stream")
    a, b = (v.get("r_frame_rate") or "0/1").split("/")
    return {"duration": float(j["format"].get("duration", 0)), "width": v.get("width"), "height": v.get("height"),
            "fps": round(float(a) / max(1.0, float(b)), 2),
            "audio": any(s.get("codec_type") == "audio" for s in j.get("streams", []))}


# ------------------------------------------------------------------ 1. frames -> per-frame measurements
def frames(path, log):
    cmd = [ffmpeg(), "-v", "error", "-i", path, "-vf", f"fps={FPS},scale={2 * W}:{2 * H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = 4 * W * H * 3
    k = 0
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        k += 1
        if k % (FPS * 60) == 0:
            log(f"  read {k // FPS // 60} min")
        yield np.frombuffer(b, np.uint8).reshape(2 * H, 2 * W, 3)          # 960x540: small balls can be counted
    p.wait()


def blobs(rgb):
    """compact coloured or bright things (balls, pieces) - thin outlines, arcs and letters do not count;
    filled = share of the middle covered by solid colour (not by lines)"""
    hsv_ = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    solid = ((hsv_[..., 2] > 70) & ((hsv_[..., 1] > 70) | (hsv_[..., 2] > 170))).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))      # removes 1-px lines
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid, 8)
    a, w, h = st[1:, cv2.CC_STAT_AREA], st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]
    compact = (a >= 6) & (a <= 6000) & (np.maximum(w, h) <= 2.6 * np.minimum(w, h)) & (a >= .42 * w * h)
    # a pile of touching balls is one big blob: count it by its area in ball-sized units
    one = np.median(a[compact]) if compact.sum() >= 3 else 120.0
    big = a > 6000
    pile = (a[big] / max(8.0, one)).sum() if compact.sum() >= 15 else big.sum()    # many balls touching = a pile
    return int(compact.sum() + pile), float(solid.mean())


def measure(path, log):
    small, F = [], []
    prev = None
    prev_side = None
    for big in frames(path, log):
        nb, fill = blobs(big[:, W // 2:3 * W // 2])
        f = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        s = cv2.resize(f, (96, 54), interpolation=cv2.INTER_AREA)
        small.append(s)
        hsvf = cv2.cvtColor(f[:, int(W * .25):int(W * .75)], cv2.COLOR_RGB2HSV)
        col = hsvf[..., 1] > 90
        hue = np.bincount((hsvf[..., 0][col & (hsvf[..., 2] > 60)] // 15).ravel(), minlength=12)[:12]
        d = float(np.abs(g.astype(np.int16) - prev).mean()) if prev is not None else 0.0
        e = cv2.Canny(g, 60, 160)
        side = float(e[:, :int(W * .2)].mean() + e[:, int(W * .8):].mean()) / 255   # crack lines of a shatter transition
        prev = g.astype(np.int16)
        sd = np.concatenate([g[:, :int(W * .2)], g[:, int(W * .8):]], 1).astype(np.int16)
        sidemove = float(np.abs(sd - prev_side).mean()) if prev_side is not None else 0.0
        prev_side = sd
        lines = float((e[:, int(W * .25):int(W * .75)] > 0).mean())
        F.append({"diff": d, "side": side, "sidemove": sidemove, "lines": lines, "bright": float(g.mean()), "dark": float((f.max(2) < 40).mean()), "blobs": nb, "fill": fill,
                  "hue": hue.tolist(), "colourful": float(col.mean()),
                  "left": float((g[:, :int(W * .22)] > 150).mean()), "right": float((g[:, int(W * .78):] > 150).mean())})
    return np.array(small), F


# ------------------------------------------------------------------ 2. segments
def segment(small, F, min_len=8.0):
    """cuts: (1) a shatter/wipe transition = sudden lines in the side margins, (2) a fade through black,
    (3) only when a video has neither: the picture of the arena changes for good"""
    n = len(small)
    side = np.array([f["side"] for f in F])
    bright = np.array([f["bright"] for f in F])
    med = np.median(side) + 1e-6
    cand = [i for i in range(1, n - 1) if side[i] > 4.5 * med and side[i] >= side[i - 1] and side[i] >= side[i + 1]]
    cand += [i for i in range(FPS, n - FPS) if bright[i] < 3 and bright[max(0, i - 3 * FPS):i].max() > 6]
    cand.sort(key=lambda i: -(side[i] / med if bright[i] >= 3 else 99))
    cuts = []
    for i in cand:
        if all(abs(i - c) >= min_len * FPS for c in cuts):
            cuts.append(i)
    if len(cuts) >= max(2, n / FPS / 150):                    # the video uses transitions: trust them
        cuts = sorted(set([0] + [round(c / FPS) for c in cuts] + [n // FPS]))
        return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1) if cuts[k + 1] - cuts[k] >= 3]
    sec = [small[i:i + FPS].astype(np.float32).mean(0) for i in range(0, n, FPS)]
    sig = [cv2.GaussianBlur(s, (0, 0), 1.2) for s in sec]
    D = np.array([0.0] + [np.abs(sig[i] - sig[i - 1]).mean() for i in range(1, len(sig))])
    spikes = np.array([max(F[j]["diff"] for j in range(i * FPS, min(n, i * FPS + FPS))) for i in range(len(sec))])
    # long-term change: compare 3 s before with 3 s after
    L = np.zeros(len(sig))
    for i in range(3, len(sig) - 3):
        a = np.mean(sig[i - 3:i], 0)
        b = np.mean(sig[i + 1:i + 4], 0)
        L[i] = np.abs(a - b).mean()
    score = L / (np.median(L) + 1e-6) + .5 * spikes / (np.median(spikes) + 1e-6)
    cuts = [0]
    for i in np.argsort(-score):
        if score[i] < 2.6:
            break
        if all(abs(i - c) >= min_len for c in cuts):
            cuts.append(int(i))
    cuts = sorted(cuts) + [len(sig)]
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1) if cuts[k + 1] - cuts[k] >= 3]


# ------------------------------------------------------------------ 3. what happens in a segment
FAMILY_TO_OURS = {"fill": ["mix"], "multiply + fill": ["mix", "pins", "split"], "multiply": ["mission", "trillion", "split"],
                  "shrink/destroy": ["sculpture", "microwave", "blender", "slice", "eater", "dig"], "speed-up / escape": ["core", "shell", "freeze"],
                  "territory": ["paint", "turf", "fire"], "pattern": ["stamp", "rotor", "rainbow", "wheel"], "growth": ["rotor", "wheel", "stamp"]}


def trend(y):
    y = np.asarray(y, float)
    if len(y) < 4:
        return 0.0, y[0] if len(y) else 0, y[-1] if len(y) else 0
    k = max(1, len(y) // 6)
    a, b = np.median(y[:k]), np.median(y[-k:])
    return float(b - a), float(a), float(b)


def describe(t0, t1, small, F):
    seg = F[t0 * FPS:t1 * FPS]
    blobs_ = [f["blobs"] for f in seg]
    fill = [f["fill"] for f in seg]
    mot = [f["diff"] for f in seg]
    _, b0, b1 = trend(blobs_)
    _, f0, f1 = trend(fill)
    _, m0, m1 = trend(mot)
    hue = np.sum([f["hue"] for f in seg], 0)
    dark = float(np.mean([f["dark"] for f in seg]))
    colourful = float(np.mean([f["colourful"] for f in seg]))
    left = float(np.mean([f["left"] for f in seg]))
    right = float(np.mean([f["right"] for f in seg]))
    S = small[t0 * FPS:t1 * FPS].astype(np.float32)
    act = S.std(0).mean(2)                                    # where things move
    wide = float(np.mean([f["sidemove"] > 6 for f in seg]))   # things move in the side margins most of the time
    ys, xs = np.nonzero(act > max(6.0, np.percentile(act, 80)))
    box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [0, 0, 95, 53]
    m = (act > max(6.0, np.percentile(act, 80))).astype(np.uint8)
    cnt = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    shape = "unknown"
    if cnt:
        hull = cv2.convexHull(np.vstack(cnt))
        ar, pe = cv2.contourArea(hull), cv2.arcLength(hull, True)
        circ = 4 * math.pi * ar / (pe * pe + 1e-6)
        shape = "round" if circ > .82 else "boxy/polygon" if circ > .6 else "irregular"
    # ---- family guess from behaviour (honest: only patterns that clearly show)
    _, l0, l1 = trend([f["lines"] for f in seg])
    g = []
    few = max(b0, b1) <= 10
    if b0 >= 25 and b1 <= .35 * b0:
        g.append(("shrink/destroy", min(.85, .5 + (1 - b1 / b0) / 3)))
    if b1 >= 5 * max(3.0, b0) and b1 >= 40:
        g.append(("multiply + fill" if f1 - f0 > .2 else "multiply", min(.85, .5 + math.log10(b1 / max(3.0, b0)) / 4)))
    if f1 - f0 > .2 and b1 >= 15 and not g:
        g.append(("fill", min(.8, .45 + (f1 - f0))))
    if few:
        if f1 - f0 > .15:
            g.append(("growth", min(.75, .45 + (f1 - f0))))
        elif l1 > 1.6 * max(l0, .005) and l1 > .02:
            g.append(("pattern", .55))
        elif m1 > 1.4 * max(.3, m0):
            g.append(("speed-up / escape", min(.75, .45 + (m1 / max(.3, m0) - 1) / 4)))
        else:
            g.append(("single ball, rule unclear", .35))
    top = hue / max(1, hue.sum())
    if top.max() > .55 and colourful > .08 and f1 - f0 > .08:
        g.append(("territory", .5))
    g.sort(key=lambda x: -x[1])
    fam, conf = (g[0] if g else ("not identified", 0.0))
    if conf < .8:                                             # measured on a real compilation: weaker guesses were often wrong
        fam_out = "not identified"
    else:
        fam_out = fam
    # adverts / intros: bright full-frame pictures, or nothing moving
    kind = "simulation"
    if wide > .5 or (dark < .35 and colourful > .25):
        kind = "not a simulation (full-screen footage: advert or game?)"
    elif np.mean(mot) < .25:
        kind = "not a simulation (still picture / text?)"
    return {"start": t0, "end": t1, "seconds": t1 - t0, "kind": kind, "family": fam_out, "family_guess": fam, "confidence": round(conf, 2),
            "objects_start": int(b0), "objects_end": int(b1), "filled_start": round(f0, 2), "filled_end": round(f1, 2),
            "motion_start": round(m0, 2), "motion_end": round(m1, 2), "dark_share": round(dark, 2), "colourful": round(colourful, 2),
            "arena_box_96x54": box, "arena_shape": shape, "text_left": left > .004, "text_right": right > .004,
            "main_hues": [int(i * 15 * 2) for i in np.argsort(-hue)[:3]],
            "ours": [] if fam_out == "not identified" else FAMILY_TO_OURS.get(fam_out, [])}


# ------------------------------------------------------------------ 4. sound (measured, not heard)
def sound(path, work):
    wav = os.path.join(work, "ref_audio.wav")
    if subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "22050", wav]).returncode or not os.path.isfile(wav):
        return {"available": False}
    from scipy.signal import stft
    w = wave.open(wav)
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    sr = w.getframerate()
    w.close()
    os.remove(wav)
    if not len(x):
        return {"available": False}
    f, t, Z = stft(x, sr, nperseg=2048, noverlap=1536)
    A = np.abs(Z)
    fl = np.maximum(np.diff(np.log1p(A * 50), axis=1), 0).sum(0)
    on = np.nonzero((fl[1:-1] > np.median(fl) * 3) & (fl[1:-1] >= fl[:-2]) & (fl[1:-1] >= fl[2:]))[0] + 1
    sec = max(1, len(x) // sr)
    rms = np.sqrt((x[:sec * sr] ** 2).reshape(sec, sr).mean(1)) if len(x) >= sr else np.array([np.sqrt((x ** 2).mean())])
    flat = np.exp(np.log(A + 1e-9).mean(0)) / (A.mean(0) + 1e-9)
    pk = [f[A[5:, i].argmax() + 5] for i in on] or [0]
    return {"available": True, "hits_per_second": round(len(on) / sec, 1), "loudness_db": round(float(20 * np.log10(rms.mean() + 1e-9)), 1),
            "silent_seconds": int((rms < .003).sum()), "tonal": round(float(np.median(flat)), 3),
            "hit_pitch_hz": int(np.median(pk)), "note": "measured from the waveform; nobody listened to it",
            "kind": "musical notes on hits" if np.median(flat) < .12 else "noisy clicks / effects"}


# ------------------------------------------------------------------ 5. report + recipe
def analyse(path, out, log=print):
    if not os.path.isfile(path):
        raise RuntimeError(f"file not found: {path}")
    os.makedirs(out, exist_ok=True)
    info = probe(path)
    if info["duration"] < 20:
        raise RuntimeError("the video is shorter than 20 seconds - not a compilation")
    log(f"== reference: {os.path.basename(path)}  {info['duration'] / 60:.1f} min  {info['width']}x{info['height']} {info['fps']} fps")
    small, F = measure(path, log)
    segs = []
    for a, b in segment(small, F):
        s = describe(a, b, small, F)
        p = segs[-1] if segs else None
        if p and p["kind"] != "simulation" and s["kind"] == "simulation" and abs(p["colourful"] - s["colourful"]) < .1 \
                and abs(p["dark_share"] - s["dark_share"]) < .2 and s["arena_box_96x54"][2] - s["arena_box_96x54"][0] > 88:
            s["kind"] = p["kind"]                              # looks like the advert before it: the same advert
        if p and s["kind"] != "simulation" and p["kind"] == s["kind"]:      # one advert, not four pieces
            segs[-1].update(end=b, seconds=b - segs[-1]["start"])
            continue
        segs.append(s)
    log(f"  {len(segs)} sections found")
    cap = cv2.VideoCapture(path)
    for i, s in enumerate(segs):                               # one picture from the middle and the end of each section (for you only)
        pics = []
        for q in (.15, .55, .95):
            cap.set(cv2.CAP_PROP_POS_MSEC, (s["start"] + q * s["seconds"]) * 1000)
            ok, fr = cap.read()
            if ok:
                pics.append(cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA))
        if pics:
            p = os.path.join(out, f"section_{i + 1:02d}.jpg")
            cv2.imwrite(p, np.hstack(pics))
            s["picture"] = os.path.basename(p)
    cap.release()
    sims = [s for s in segs if s["kind"] == "simulation"]
    dark = float(np.mean([s["dark_share"] for s in sims])) if sims else .5
    rep = {"source": os.path.basename(path), "video": info, "sections": segs, "sound": sound(path, out) if info["audio"] else {"available": False},
           "summary": {"simulations": len(sims), "not_simulations": len(segs) - len(sims),
                       "average_seconds": round(float(np.mean([s["seconds"] for s in sims])), 1) if sims else 0,
                       "simulation_minutes": round(sum(s["seconds"] for s in sims) / 60, 1),
                       "dark_share": round(dark, 2), "families": {}}}
    for s in sims:
        rep["summary"]["families"][s["family"]] = rep["summary"]["families"].get(s["family"], 0) + 1
    rep["recipe"] = recipe(rep)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(markdown(rep))
    log(f"  report: {os.path.join(out, 'report.md')}")
    return rep


def recipe(rep):
    """what the generator takes from the reference: format, pacing, look and the MIX of families - never its content"""
    sims = [s for s in rep["sections"] if s["kind"] == "simulation"]
    sm = rep["summary"]
    style = "dark" if sm["dark_share"] > .7 else "glow" if sm["dark_share"] > .45 else "world"
    return {"clips": len(sims), "minutes": max(2.0, sm["simulation_minutes"]), "average_seconds": sm["average_seconds"], "style": style,
            "families": [s["family"] for s in sims], "text": "left" if sum(s["text_left"] for s in sims) >= len(sims) / 2 else "none",
            "counter": "right" if sum(s["text_right"] for s in sims) >= len(sims) / 2 else "none"}


def markdown(rep):
    sm, rc = rep["summary"], rep["recipe"]
    L = [f"# Reference analysis: {rep['source']}", "",
         f"- Length {rep['video']['duration'] / 60:.1f} min, {rep['video']['width']}x{rep['video']['height']}, {rep['video']['fps']} fps",
         f"- {sm['simulations']} simulation sections (+{sm['not_simulations']} other), about {sm['average_seconds']} s each, "
         f"{sm['simulation_minutes']} min of simulations",
         f"- Look: {int(sm['dark_share'] * 100)}% of the picture is near-black -> style '{rc['style']}'; text {rc['text']}, counter {rc['counter']}",
         "- Families (guessed from measured behaviour, not from understanding the picture): "
         + ", ".join(f"{k} x{v}" for k, v in sm["families"].items()), ""]
    s = rep["sound"]
    L.append("- Sound: " + (f"{s['kind']}, {s['hits_per_second']} hits/s, {s['loudness_db']} dB, hit pitch ~{s['hit_pitch_hz']} Hz ({s['note']})"
                            if s.get("available") else "no sound track found"))
    L += ["", "## Sections", ""]
    for i, x in enumerate(rep["sections"], 1):
        L.append(f"{i}. {x['start'] // 60}:{x['start'] % 60:02d}-{x['end'] // 60}:{x['end'] % 60:02d} ({x['seconds']} s) - {x['kind']}; "
                 f"family: **{x['family']}** (guess {x['family_guess']}, confidence {x['confidence']}); objects {x['objects_start']}->{x['objects_end']}, "
                 f"filled {x['filled_start']}->{x['filled_end']}, motion {x['motion_start']}->{x['motion_end']}, arena {x['arena_shape']}; "
                 + (f"ours: {', '.join(x['ours'])}" if x["ours"] else "ours: no confident match") + (f" - ![]({x['picture']})" if x.get("picture") else ""))
    L += ["", "## Limits", "",
          "- Mechanics are not recognised by name; families are guesses from object count, filled area and motion.",
          "- Tested on one 16-simulation compilation: section borders 16 of 17 right, but family guesses matched only about 5 of 16,",
          "  so only guesses with confidence 0.8+ are used, and even those can be wrong. Check the pictures.",
          "- Text and counter content are not read (no OCR installed); only their position is measured.",
          "- Nothing of the reference is copied: the generator only takes the number of clips, the pacing, the look and the family mix."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["analyse"])
    ap.add_argument("video")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.video)[0] + "_analysis"
    try:
        analyse(a.video, out)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
