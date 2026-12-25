"""Render the professional scenes (pro.py) and check them.

  python pro_make.py --test --channel "My Channel"            15 s test of every upgraded scene + quality report
  python pro_make.py --test --only split --seed 3
  python pro_make.py --video --minutes 9 --out ..\\..\\out\\satisfy_motion_1      the full video, thumbnail.png, title.txt, report.json

Every seed is another scene. Without --seed several seeds are tried first (fast, no pictures) and the best one is rendered.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import notes  # noqa: E402
import pro  # noqa: E402
import style  # noqa: E402
import upgrade  # noqa: E402
import world  # noqa: E402
import worldplan  # noqa: E402

FF = shutil.which("ffmpeg") or "ffmpeg"
FPS = style.FPS


def x264():
    big = style.K > 1
    return ["-c:v", "libx264", "-preset", "veryfast" if big else "medium", "-crf", "18" if big else "16", "-pix_fmt", "yuv420p", "-g", str(FPS * 2)]


def pool(n):
    """fresh worker processes (a forked OpenCV can hang on Linux)"""
    return ProcessPoolExecutor(max(1, n), mp_context=get_context("spawn"))


def build(key, seed, seconds, lead, speed=1.0):
    if key.startswith("w|"):
        return world.World(key, seed, seconds, lead)
    if key.startswith("idea|"):
        import lab
        return lab.SCENES[int(key.split("|")[1])](seed, seconds, lead)
    if key in pro.SCENES:
        return pro.SCENES[key](seed, seconds, lead)
    return upgrade.Upgraded(key, seed, seconds, lead, speed)


def longest_gap(sc, end):
    """longest time without any event: no contact, no break, no new number"""
    t = sorted([c for c in sc.changes if c <= end] + [e[0] for e in sc.notes.ev if e[0] <= end] + [0, end])
    return max(b - a for a, b in zip(t, t[1:]))


def rehearse(job):
    """simulate one seed without pictures -> (penalty, facts): is it full in time, steady, never dull?"""
    key, seed, secs, lead = job[:4]
    speed = job[4] if len(job) > 4 else 1.0
    t0 = time.process_time()
    try:
        sc = build(key, seed, secs, lead, speed)
        marks, last, same, stuck = [], sc.number(), 0.0, 0.0
        while sc.live:
            sc.frame(1 / FPS)
            if key == "turf" or key.startswith("w|") and int(sc.t * FPS) % 6 == 0:
                sc.audit()
            elif sc.number() != last:
                marks.append(sc.t)
            same = same + 1 / FPS if sc.number() == last else 0.0
            stuck = max(stuck, same)
            last = sc.number()
            if time.process_time() - t0 > (500 if key.startswith("w|") else 150):                                 # computing time, not waiting time
                return 999, {"key": key, "seed": seed, "error": "too slow"}
    except Exception as e:  # noqa: BLE001
        return 999, {"key": key, "seed": seed, "error": repr(e)}
    total = sc.t + lead + style.HOLD
    dull = longest_gap(sc, sc.t)
    if key.startswith("w|"):
        p = sc.dull() + max(0, dull - 1.6) * 4 + (100 if dull > 3.3 or sc.t >= sc.limit or not 13 <= total <= 59 or sc.outside > 40 or sc.worst_wall * style.S1 > 1 else 0)
        return round(p, 2), {"key": key, "seed": seed, "speed": 1.0, "total": round(total, 1), "dull": round(dull, 2), "end": sc.number(), "landed": [round(max(c or [0]), 2) for c in sc.curves]}
    if key not in pro.SCENES and speed == 1.0 and not 26 <= total <= 46:        # natural pace too short / long: slower or faster motion
        return rehearse((key, seed, secs, lead, float(np.clip(total / 31, .6, 1.5))))
    late = sc.t - sc.climax
    steady = float(np.std(np.diff([0] + marks))) if key == "rings" else 0.0
    quiet = max(0.0, sc.t - max([e[0] for e in sc.notes.ev] or [0]))    # the last note belongs to the last movement
    p = 3 * max(0, quiet - .4) + max(0, dull - 1.2) * 3 + 4 * steady + (100 if sc.t >= sc.limit else 0)
    if key not in pro.SCENES:
        p += 4 * max(0.0, stuck - 2.5)                                  # the counter must not wait for a full arena
    if key in pro.SCENES:
        p += abs(late) * (1 if late < 0 else 3) * 15 / secs
    elif not 25 <= total <= 59:
        p += 100
    return round(p, 2), {"key": key, "seed": seed, "speed": round(speed, 3), "total": round(total, 1), "dull": round(dull, 2), "stuck": round(stuck, 2),
                         "quiet_end": round(quiet, 2), "steady": round(steady, 2), "end": sc.number()}


def render(job):
    """one whole scene -> picture (mp4 without sound), its notes and everything the quality check needs"""
    cv2.setNumThreads(2)
    style.setup(job.get("res", "1080p"))
    lead = 0 if job.get("first") else style.RULE_TIME
    sc = build(job["key"], job["seed"], job["seconds"], lead, job.get("speed", 1.0))
    st = style.Stage(job["channel"])
    base = os.path.join(job["out"], job.get("name") or sc.key)
    saved = job.get("name") and os.path.isfile(base + "_climax.png") and os.path.isfile(base + "_silent.mp4")     # picture is finished: only check it
    p = None if saved else subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{style.W}x{style.H}",
                          "-r", str(FPS), "-i", "-", "-an", *x264(), "-threads", str(job.get("threads", 3)), base + "_silent.mp4"], stdin=subprocess.PIPE)
    tall = None if saved or not job.get("tall") else subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{1080 * style.K}x{1920 * style.K}",
                          "-r", str(FPS), "-i", "-", "-an", *x264(), "-threads", "2", base + "_tall.mp4"], stdin=subprocess.PIPE)
    dt, wait = 1 / FPS, int(lead * FPS)
    n, prev, still, worst_still = 0, None, 0.0, 0.0
    start = climax = None
    before = sc.number()
    t0 = time.time()
    shown, since, stuck = before, 0.0, 0.0                           # how long the counter showed the same number
    end_fade = int(.25 * FPS)
    out_at = None
    while True:
        if n >= wait:
            sc.frame(dt)
            sc.audit()
            if sc.live:
                since = since + dt if sc.number() == shown else 0.0
                shown, stuck = sc.number(), max(stuck, since)
        draws = not saved or n % 15 == 0
        if draws:
            st.begin()
            sc.draw(st, dt)
            st.glow(sc.glow)
            if getattr(sc, "snap", None) is not None:                # a picture for the thumbnail in the middle of a round
                if not saved:
                    cv2.imwrite(f"{base}_snap{sc.snap}.png", cv2.cvtColor(st.img, cv2.COLOR_RGB2BGR))
                sc.snap = None
        else:
            sc.marks = []
        if start is None:
            start = st.img.copy()
        if climax is None and not sc.live and sc.t - sc.done_at > .3:
            climax = st.img.copy()
        if n % 15 == 0 and n >= wait:                                # does the arena change? (quarter seconds)
            g = cv2.resize(st.img, (240, 270), interpolation=cv2.INTER_AREA).astype(np.int16)
            if prev is not None:
                still = 0.0 if (np.abs(g - prev).max(2) > 12).sum() >= 6 else still + .25
                worst_still = max(worst_still, still)
            prev = g
        im = style.vertical(st.img, sc.rule, sc.label, sc.number()) if tall else None
        light = 1.0
        if not saved:
            st.ui(sc.rule, sc.label, sc.number(), dt)
        if not sc.live and sc.t - sc.done_at >= style.HOLD - end_fade / FPS:
            out_at = out_at if out_at is not None else n
            light = 1 - (n - out_at + 1) / end_fade
            st.fade(light)
        elif n < 9 and not job.get("first"):
            light = (n + 1) / 9
            st.fade(light)
        if tall:
            tall.stdin.write((im if light >= 1 else cv2.convertScaleAbs(im, alpha=max(0.0, light))).data)
        if p:
            p.stdin.write(st.full.data)
        n += 1
        if out_at is not None and n - out_at >= end_fade:
            break
    for q in (p, tall):
        if q:
            q.stdin.close()
            if q.wait():
                raise RuntimeError("ffmpeg failed")
    lead = wait / FPS
    sc.notes.ev = [(e[0] + lead, *e[1:]) for e in sc.notes.ev]
    y, onsets = sc.notes.render(n / FPS)
    if saved:                                                        # the same simulation again? otherwise the check would be worthless
        k = int(subprocess.run([FF.replace("ffmpeg", "ffprobe") if FF == "ffmpeg" else "ffprobe", "-v", "error", "-show_entries", "stream=nb_frames", "-of", "csv=p=0",
                                base + "_silent.mp4"], capture_output=True, text=True).stdout.strip().strip(",") or 0)
        if k != n or not np.array_equal(np.load(base + "_notes.npy"), y):
            os.remove(base + "_climax.png")
            return render(job)
    else:
        np.save(base + "_notes.npy", y)
    for name, im in () if saved else (("start", start), ("climax", climax)):
        cv2.imwrite(f"{base}_{name}.png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    facts = {"key": sc.key, "seed": sc.seed, "rule": sc.rule, "frames": n, "seconds": round(n / FPS, 2), "planned": job["seconds"], "climax_at": round(lead + sc.done_at, 2),
            "ended": "limit" if sc.done_at >= sc.limit else "goal", "before": before, "after": sc.number(),
            "longest_without_event_s": round(longest_gap(sc, sc.done_at + lead), 2), "outside_px": getattr(sc, "outside", 0), "name": job.get("name") or sc.key,
            "counter_same_for_s": round(stuck, 2), "title": getattr(sc, "title", sc.rule), "levels": getattr(sc, "thumb", None),
            "longest_still_picture_s": worst_still, "deepest_into_wall_px": round(max(0, sc.worst_wall) * style.S1, 2),
            "overlap_pct_typical_and_worst": [round(100 * float(f(sc.pairs_log or [0])), 1) for f in (np.median, np.max)], "notes": len(onsets),
            "most_notes_in_1s": max(sum(a <= b < a + 1 - 1e-6 for b in onsets) for a in onsets), "render_s": round(time.time() - t0)}
    if job.get("name"):
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(facts, f, indent=1)
    return facts


def finish(c, out, test):
    """add the mastered sound"""
    b = os.path.join(out, c["name"])
    final = b + ("_test15.mp4" if test else ".mp4")
    y = np.load(b + "_notes.npy")
    aac = ["-c:a", "aac", "-b:a", "256k", "-ar", str(notes.SR), "-movflags", "+faststart"]
    notes.master(FF, y, b + ".wav")
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", b + "_silent.mp4", "-i", b + ".wav", "-c:v", "copy", *aac, final], check=True)
    for q in ("_silent.mp4", ".wav", "_notes.npy"):
        os.remove(b + q)
    c["lufs"], c["true_peak_db"] = notes.loudness(FF, final)
    c["file"] = final
    return c


def problems(c):
    out = []
    if c["planned"] < 20:
        if abs(c["seconds"] - c["planned"]) > .12 * c["planned"]:
            out.append(f"length {c['seconds']} s instead of {c['planned']} s")
    elif not (13 if c["key"].startswith("w|") else 25) <= c["seconds"] <= 60:
        out.append(f"length {c['seconds']} s is outside 25-60 s")
    if c["outside_px"] > 40:
        out.append(f"{c['outside_px']} px of picture outside the arena")
    if c["ended"] != "goal":
        out.append("stopped by the time limit, not by its climax")
    if c["longest_without_event_s"] > (3.5 if c["key"].startswith("w|") else 2):
        out.append(f"nothing new for {c['longest_without_event_s']} s")
    if c["counter_same_for_s"] > 5 and not c["key"].startswith("w|"):
        out.append(f"counter shows the same number for {c['counter_same_for_s']} s")
    if c["longest_still_picture_s"] >= 1:
        out.append(f"frozen picture for {c['longest_still_picture_s']} s")
    if c["deepest_into_wall_px"] > 1:
        out.append(f"an object is {c['deepest_into_wall_px']} px inside a wall")
    if c["most_notes_in_1s"] > notes.RATE:
        out.append(f"{c['most_notes_in_1s']} notes in one second")
    if "lufs" in c and (abs(c["lufs"] - notes.LUFS) > .5 or c["true_peak_db"] > -.5):
        out.append(f"sound level {c['lufs']} LUFS, peak {c['true_peak_db']} dB")
    return out


def adjacent_ok(order):
    f = [upgrade.family(k["key"]) for k in order]
    return all(a != b for a, b in zip(f, f[1:]))


def plan_video(minutes, seed, used, procs, log, recipe=None):
    """rehearse many new scenes of the 2D library and keep the best ones. A scene that was in any video before never comes again"""
    rng = random.Random(seed)
    minutes = max(.5, minutes)
    n = max(5, int(minutes * 60 / 26 * 1.6))
    seen, best = list(used), {}
    for turn in range(4):
        keys = worldplan.candidates(rng, n if not turn else n // 2 + 1, seen, recipe)
        if not turn and not recipe and minutes > 3:
            keys += [k for k in ("idea|1", "idea|2", "idea|3") if k not in used][:1]     # the big hand-made ones, one in a video
        seen += keys
        jobs = [(k, rng.randrange(1, 10 ** 8), rng.uniform(30, 38), style.RULE_TIME) for k in keys]
        with pool(procs) as ex:
            for j, (p, f) in zip(jobs, ex.map(rehearse, jobs)):
                log(f"  {p:7} {f}")
                if p < 25:
                    best[j[0]] = (p, {"key": j[0], "seed": f["seed"], "seconds": j[2], "speed": f["speed"], "total": f["total"], "end": f["end"]})
        try:
            order = worldplan.choose(best, minutes, used, rng)
        except RuntimeError:
            continue
        if sum(c["total"] for c in order) >= minutes * 60:
            return order
    if not best:
        raise RuntimeError("no good scene found")
    return worldplan.choose(best, minutes, used, rng)


def join(clips, out):
    """all scenes in one H.264 file, one sound track mastered as a whole"""
    with open(os.path.join(out, "clips.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"file '{c['name']}_silent.mp4'\n" for c in clips)
    y = []
    for c in clips:
        a, n = np.load(os.path.join(out, c["name"] + "_notes.npy")), int(round(c["frames"] * notes.SR / FPS))
        y.append(np.vstack([a, np.zeros((max(0, n - len(a)), 2), np.float32)])[:n])
    wav, final = os.path.join(out, "sound.wav"), os.path.join(out, "video.mp4")
    notes.master(FF, np.vstack(y), wav)
    subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(out, "clips.txt"), "-i", wav, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", str(notes.SR), "-movflags", "+faststart", final], check=True)
    return final


def read_json(path, other):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return other


def write_json(path, x):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(x, f, indent=1)


def tags_of(clips):
    import make
    out = list(make.BASE_TAGS)
    for c in clips:
        out += [t for t in make.KEY_TAGS.get(c["key"], []) if t not in out]
    return out[:30]


def produce(work, minutes=None, seed=None, shorts=2, watermark="", memory=None, jobs=None, log=print, dry=False, res="4k", recipe=None):
    """a whole new video -> {"main", "shorts", "thumb", "meta", "clips"} (the same answer as make.produce)

    Finished scenes are kept in `work`: the same call again continues where it stopped."""
    import make
    os.makedirs(work, exist_ok=True)
    style.setup(res)
    seed = int(seed if seed is not None else random.SystemRandom().randrange(1, 2 ** 31))
    minutes = float(minutes or random.Random(seed).uniform(8.3, 9.7))
    used = read_json(memory, []) if memory else []
    cores = os.cpu_count() or 2
    path = os.path.join(work, "plan.json")
    if not os.path.isfile(path):
        log(f"== simulations: seed {seed}, {minutes:.1f} min, {style.W}x{style.H} 60 fps - trying scenes without pictures")
        write_json(path, plan_video(minutes, seed, used, max(1, min(6, cores - (2 if cores > 4 else 0))), log, recipe))
    plan = read_json(path, [])
    for i, c in enumerate(plan):
        log(f"{i + 1:2} {c['total']:5} s  {c['key']}  -> {c['end']}")
    log(f"{len(plan)} scenes, {sum(c['total'] for c in plan) / 60:.1f} min")
    if dry:
        return None
    # cloud jobs are killed after 6 hours: stop starting scenes in time to join and upload
    stop = time.time() + 3.8 * 3600 if os.environ.get("GITHUB_ACTIONS") else None
    talls = {i for i, c in enumerate(plan) if i == 0} | set(random.Random(seed).sample(range(1, len(plan)), min(len(plan) - 1, max(0, shorts - 1))))
    done, todo = {}, []
    for i, c in enumerate(plan):
        name = f"scene{c['seed']}"
        old = read_json(os.path.join(work, name + ".json"), None)
        if old:
            done[name] = old
        else:
            todo.append({**c, "channel": watermark, "out": work, "first": i == 0, "name": name, "threads": 2, "res": style.RES_NAME, "tall": bool(shorts) and i in talls})
    n = jobs or int(max(1, min(3, cores // 2, make.free_gb() // (3 if style.K > 1 else 1.5))))              # leave memory for the PC
    log(f"== rendering {len(todo)} scenes, {n} at a time")
    with pool(n) as ex:
        futs = {ex.submit(render, j): j for j in todo}
        for f in as_completed(futs):
            j = futs[f]
            if f.cancelled():
                continue
            if stop and time.time() > stop:
                for x in futs:
                    x.cancel()
            try:
                c = done[j["name"]] = f.result()
                log(f"  {c['key']}: {c['seconds']} s, {c['before']} -> {c['after']}, {problems(c) or 'ok'} (render {c['render_s']} s)")
            except Exception as e:                                       # noqa: BLE001 - one bad scene must not cost the whole video
                log(f"  {j['key']} failed, left out: {e}")
    clips = [done[f"scene{c['seed']}"] for c in plan if f"scene{c['seed']}" in done]
    if not clips:
        raise RuntimeError("no scene could be rendered")
    for c in clips:
        c["problems"] = problems(c)
    for c in [c for c in clips[1:] if c["problems"]]:                    # nobody watches the automatic videos first: a scene with a fault stays out
        log(f"  quality check: {c['key']} left out: {c['problems']}")
        clips.remove(c)
    if clips[0]["problems"] and len(clips) > 1:
        log(f"  quality check: first scene {clips[0]['key']} left out: {clips[0]['problems']}")
        clips.pop(0)
    lead = [c for c in clips if c["key"].startswith("w|") and "|cloth|" not in c["key"]] or [c for c in clips if c["key"].startswith("w|")]
    if lead and lead[0] is not clips[0]:                                 # the first scene gives title and thumbnail
        clips.remove(lead[0])
        clips.insert(0, lead[0])
    final = join(clips, work)
    lv = clips[0]["levels"]
    pics = [cv2.cvtColor(cv2.imread(os.path.join(work, f"{clips[0]['name']}_snap{k}.png")), cv2.COLOR_BGR2RGB) for k in range(len(lv)) if os.path.isfile(os.path.join(work, f"{clips[0]['name']}_snap{k}.png"))]
    thumb = os.path.join(work, "thumbnail.png")
    style.panels(pics, lv, thumb, seed)
    title = worldplan.title(clips, random.Random(seed), {k[6:] for k in used if k.startswith("title|")})
    with open(os.path.join(work, "title.txt"), "w", encoding="utf-8") as f:
        f.write(title + "\n")
    lufs, peak = notes.loudness(FF, final)
    chapters, t = [], 0.0
    for c in clips:
        chapters.append(f"{make.mmss(t)} {c['title']}")
        t += c["seconds"]
    desc = (f"{len(clips)} satisfying physics simulations in one video. Every note is a real touch, split or break.\n"
            f"{clips[0]['rule']} Turn the sound on, relax, and guess what happens in the next round!\n\n" + "\n".join(chapters) +
            "\n\nAll simulations are made from scratch with code: real 2D physics, generated sound.\n\n"
            "#satisfying #simulation #physics #oddlysatisfying #asmr")
    files, names = [], []
    for c in clips:
        tall = os.path.join(work, c["name"] + "_tall.mp4")
        if shorts and os.path.isfile(tall) and len(files) < shorts:
            wav, out = os.path.join(work, "short.wav"), os.path.join(work, f"short_{len(files) + 1}.mp4")
            notes.master(FF, np.load(os.path.join(work, c["name"] + "_notes.npy")), wav)
            subprocess.run([FF, "-y", "-loglevel", "error", "-i", tall, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                            "-shortest", "-movflags", "+faststart", out], check=True)
            files.append(out)
            names.append(f"{c['title']}: {c['rule']}"[:90])
    meta = {"title": title, "description": desc, "tags": tags_of(clips), "short_titles": names, "thumbnail_text": f"{lv[0]} | {lv[-1]}",
            "seed": seed, "chapters": chapters}
    write_json(os.path.join(work, "report.json"), {"title": title, "scenes": len(clips), "minutes": round(t / 60, 2), "lufs": lufs, "true_peak_db": peak,
                                                   "meta": meta, "clips": clips})
    if memory:
        write_json(memory, used + [c["key"] for c in clips if c["key"] not in used] + [f"open|{clips[0]['key']}", f"title|{title}"])      # oldest first, never delete
    if os.environ.get("GITHUB_ACTIONS"):            # the pieces are inside the finished files: do not store them twice
        for c in clips:
            for end in ("_silent.mp4", "_tall.mp4"):
                if os.path.isfile(os.path.join(work, c["name"] + end)):
                    os.remove(os.path.join(work, c["name"] + end))
    log(f"  video: {title}, {t / 60:.2f} min, {lufs} LUFS, peak {peak} dB, {len(files)} Shorts")
    return {"main": final, "shorts": files, "thumb": thumb, "meta": meta, "clips": clips}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--only", default="split,rings,turf")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--channel", default=style.CHANNEL, help="name for the watermark")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), "out", "pro_test"))
    ap.add_argument("--seconds", type=float, default=None, help="length of a scene (tests: 15)")
    ap.add_argument("--video", action="store_true", help="the full video")
    ap.add_argument("--res", default="4k", help="4k (3840x2160) | 1080p")
    ap.add_argument("--jobs", type=int, default=None, help="scenes rendered at the same time (default: as many as the memory allows)")
    ap.add_argument("--minutes", type=float, default=None, help="default: 8.3 to 9.7")
    ap.add_argument("--shorts", type=int, default=2, help="vertical Shorts, 1080x1920")
    ap.add_argument("--dry", action="store_true", help="only try the seeds")
    ap.add_argument("--tries", type=int, default=6)
    a = ap.parse_args()
    a.seconds = a.seconds or (15.0 if a.test else 32.0)
    os.makedirs(a.out, exist_ok=True)
    if a.video:
        return produce(a.out, a.minutes, a.seed, a.shorts, a.channel, os.path.join(os.path.dirname(os.path.dirname(HERE)), "fleet", "pro_memory.json"),
                       a.jobs, lambda q: print(q, flush=True), a.dry, a.res)
    keys = a.only.split(",")
    lead = {k: 0.0 if i == 0 and k == "split" else style.RULE_TIME for i, k in enumerate(keys)}
    base = random.SystemRandom().randrange(1, 10 ** 8)
    with ProcessPoolExecutor(min(6, os.cpu_count() or 2)) as ex:
        seeds = {k: [a.seed] if a.seed is not None else [base + i for i in range(a.tries)] for k in keys}
        res = list(ex.map(rehearse, [(k, q, a.seconds, lead[k]) for k in keys for q in seeds[k]])) if a.seed is None else []
    best = {k: a.seed for k in keys}
    for k in keys:
        mine = sorted((x for x in res if x[1]["key"] == k), key=lambda x: x[0])
        for x in mine:
            print("  tried", x, flush=True)
        if mine:
            best[k] = mine[0][1]["seed"]
    if a.dry:
        return
    jobs = [{"key": k, "seed": best[k], "channel": a.channel, "out": a.out, "first": lead[k] == 0, "seconds": a.seconds} for k in keys]
    with ProcessPoolExecutor(min(3, len(jobs))) as ex:
        clips = list(ex.map(render, jobs))
    for c in clips:
        finish(c, a.out, a.test)
        c["problems"] = problems(c)
        print(json.dumps(c, indent=1), flush=True)
        q = lambda s: cv2.cvtColor(cv2.imread(os.path.join(a.out, f"{c['key']}_{s}.png")), cv2.COLOR_BGR2RGB)  # noqa: E731,B023
        style.thumbnail(q("start"), q("climax"), c["before"], c["after"], os.path.join(a.out, f"thumbnail_{c['key']}.png"))
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(clips, f, indent=1)


if __name__ == "__main__":
    main()
