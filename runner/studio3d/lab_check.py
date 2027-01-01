"""Checks a finished lab video and makes a small preview: lab_check.py WORK -> WORK/check/"""
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np


def run(*a):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-y", *a], capture_output=True, text=True, errors="replace")
    return p.returncode, p.stderr


def check(W):
    """every picture of the finished video is decoded once: broken, missing, black, frozen or silent parts"""
    V = os.path.join(W, "video.mp4")
    with open(os.path.join(W, "lab_plan.json"), encoding="utf-8") as f:
        P = json.load(f)
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration:format=duration,size",
                                      "-of", "json", V], capture_output=True, text=True).stdout)
    code, e = run("-i", V, "-vf", "blackdetect=d=0.4,freezedetect=n=-60dB:d=2", "-af", "silencedetect=n=-50dB:d=5,ebur128=peak=true", "-f", "null", "-")
    want = sum(r["frames"] for s in P["scenes"] for r in s["rounds"])
    got = next((int(s.get("nb_frames") or 0) for s in info["streams"] if s.get("width")), 0)
    return P, dict(info=info, frames_wanted=want, frames=got, decode_errors=len(re.findall(r"error|corrupt|Invalid", e)), code=code, black=re.findall(r"black_start:\S+", e),
                   frozen=re.findall(r"freeze_start: \S+|freeze_duration: \S+", e), silent=re.findall(r"silence_start: \S+", e),
                   loud=re.findall(r"I:\s+\S+ LUFS", e)[-1:], peak=re.findall(r"Peak:\s+\S+ dBFS", e)[-1:])


def gate(W):
    """stops the upload of a broken video"""
    P, r = check(W)
    bad = []
    v = next(s for s in r["info"]["streams"] if s.get("width"))
    want = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4k": (3840, 2160)}[P["res"]]
    a, b = (v["avg_frame_rate"] + "/1").split("/")[:2]       # a joined video can measure 30.00015 instead of 30: that is fine
    if (v["width"], v["height"]) != want or abs(float(a) / max(float(b), 1e-9) - P["fps"]) > .05:
        bad.append(f"wrong size or speed {v['width']}x{v['height']} {v['avg_frame_rate']}")
    still = [float(x.split()[1]) for x in r["frozen"] if "duration" in x]
    if still and max(still) > 6:
        bad.append(f"the picture stands still for {max(still):.0f} s")
    if r["silent"] and len(r["silent"]) > 3:
        bad.append(f"no sound at {len(r['silent'])} places")
    loud = float(r["loud"][0].split()[1]) if r["loud"] else -99
    if not -16 <= loud <= -12:
        bad.append(f"sound {loud} LUFS instead of -14")
    keys = [s["key"].split("@")[0] for s in P["scenes"] if not s.get("teaser")]
    if len(set(keys)) < len(keys):
        bad.append("a scene is in the video twice")
    if bad:
        raise RuntimeError("the finished video did not pass the check: " + "; ".join(bad))
    if r["code"] or r["decode_errors"] or r["black"] or r["frames"] != r["frames_wanted"]:
        raise RuntimeError(f"the finished video is broken: {r['frames']} of {r['frames_wanted']} pictures, {r['decode_errors']} errors, black {r['black'][:3]}")
    return r


def preview(W):
    V, C = os.path.join(W, "video.mp4"), os.path.join(W, "check")
    os.makedirs(C, exist_ok=True)
    P, rep = check(W)
    run("-i", V, "-vf", "scale=960:-2", "-c:v", "libx264", "-preset", "fast", "-crf", "30", "-c:a", "aac", "-b:a", "80k", os.path.join(C, "preview.mp4"))
    cap, t, rows = cv2.VideoCapture(V), 0, []
    for i, s in enumerate(P["scenes"]):
        pics = []
        for r in s["rounds"]:
            for q in (.35, .75) if len(s["rounds"]) < 5 else (.5,):
                cap.set(cv2.CAP_PROP_POS_FRAMES, t + int(r["frames"] * q))
                ok, im = cap.read()
                pics.append(cv2.resize(im, (360, 202), interpolation=cv2.INTER_AREA) if ok else np.zeros((202, 360, 3), np.uint8))
            t += r["frames"]
        pics = (pics + [np.zeros((202, 360, 3), np.uint8)] * 8)[:8]
        rows.append(np.hstack(pics))
    for k in range(0, len(rows), 10):
        cv2.imwrite(os.path.join(C, f"sheet{k // 10}.jpg"), np.vstack(rows[k:k + 10]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    for i in (0, len(P["scenes"]) // 2):                         # two pictures in full size
        f = sum(r["frames"] for s in P["scenes"][:i] for r in s["rounds"]) + 25
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if ok:
            cv2.imwrite(os.path.join(C, f"full{i}.png"), im)
    with open(os.path.join(C, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    preview(sys.argv[1])
