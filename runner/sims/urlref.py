"""Reference from a YouTube URL only - no download, no AI service, nothing to install.

Reads what YouTube shows on the video page: title, length, description, chapter names and times, and the small
preview pictures ("storyboard"). Chapter names say what each simulation does ("Every miss makes the shark faster"),
so simple keyword rules find the family; the previews give the look (how dark). The result is a recipe for
make.produce(recipe=...): same number of simulations, similar lengths, the same KINDS of mechanics - all ours.
Their names, text, pictures and order are never copied.

  python runner/sims/urlref.py https://www.youtube.com/watch?v=...
"""
import json
import re
import sys
import urllib.request

import numpy as np

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36",
      "Accept-Language": "en-US,en;q=0.9"}
ID = re.compile(r"(?:v=|youtu\.be/|shorts/|live/|embed/)([\w-]{11})")

# keyword -> (family, our templates). First match wins, so the specific words come first.
RULES = [
    (r"microwave", "destroy", ["microwave"]),
    (r"blender", "cut", ["blender"]),
    (r"weigh|scales?\b|as heavy|balance", "weigh", ["scale"]),
    (r"\brace\b|\bwins?\b|winner|first to", "race", ["race"]),
    (r"shark|chase|hunts?\b|\bmiss(?:es)?\b|survive", "chase", ["chase"]),
    (r"\bfire\b|flame|\bburn|extinguish|red-hot", "spread", ["fire"]),
    (r"\bpaint|colou?rs? (?:fight|war)|territory|\bzones?\b|claim", "territory", ["paint", "turf"]),
    (r"freez|frozen|turns? to stone|before (?:one|it) gets out", "escape", ["freeze"]),
    (r"faster|speeds? up|spiral|reach(?:es)? the (?:centre|center|core)|\brings?\b", "escape", ["core"]),
    (r"\bcracks?\b|geode|\bshell|breaks? (?:out|free|through)|\beggs?\b|inside one|the ice take", "break", ["shell"]),
    (r"\beats?\b|\bate\b|swallow|flytrap|devour|hungry", "eater", ["eater"]),
    (r"\bslices?\b|\bcuts?\b|halves|pieces", "cut", ["slice", "blender"]),
    (r"splits? into \d|becomes? \d|doubl|\bx[23]\b|multipl|quintillion|trillion|billion|opens? [\d,]+", "multiply", ["mission", "mix"]),
    (r"floors?\b|storeys?\b", "smash", ["floors"]),
    (r"laser|shoot|cannon|\bguns?\b|destroy every|bricks?\b|\bpops?\b|every last one", "shooter", ["mission", "dig"]),
    (r"\bdig|between (?:it|the|him|her) and|tunnel|mousetraps", "dig", ["dig"]),
    (r"crush|press|smash|tornado|\bmelt|torch|burst|avalanche|takes everything", "destroy", ["sculpture", "microwave"]),
    (r"\bsheds?\b|leaves? a|\bcop(?:y|ies)\b|stamp|trail", "pattern", ["stamp", "rainbow"]),
    (r"\barms?\b|spinn|rotor|\bsides?\b|polygon|\bgears?\b", "machine", ["rotor"]),
    (r"\bsand|grains|rainbow|dropped from one", "chaos", ["rainbow"]),
    (r"\bfills?\b|swallow all|until .* full|\bfit\b", "fill", ["mix"]),
]
NOT_SIM = re.compile(r"\b(intro|outro|promo|sponsor|my game|download|subscribe|warning|thanks)\b", re.I)


def fetch(url, timeout=25):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def page(vid):
    h = fetch(f"https://www.youtube.com/watch?v={vid}").decode("utf-8", "replace")
    m = re.search(r"ytInitialPlayerResponse\s*=\s*(\{.+?\});(?:var |</script>)", h)
    if not m:
        raise RuntimeError("YouTube did not send the video page (blocked or the video is private)")
    p = json.loads(m.group(1))
    if p.get("playabilityStatus", {}).get("status") not in (None, "OK"):
        raise RuntimeError(f"video not available: {p['playabilityStatus'].get('reason') or p['playabilityStatus'].get('status')}")
    d = p["videoDetails"]
    ch = [(json.loads(f'"{t}"'), int(ms) // 1000) for t, ms in
          re.findall(r'"chapterRenderer":\{"title":\{"simpleText":"((?:[^"\\]|\\.)*)"\},"timeRangeStartMillis":(\d+)', h)]
    sb = p.get("storyboards", {}).get("playerStoryboardSpecRenderer", {}).get("spec", "")
    return {"id": vid, "title": d.get("title", ""), "seconds": int(d.get("lengthSeconds", 0)),
            "description": d.get("shortDescription", ""), "chapters": list(dict.fromkeys(ch)), "storyboard": sb}


def chapters_from_text(desc):
    """YouTube makes chapters from '0:00 name' lines in the description (used when only the API is reachable)"""
    out = []
    for m in re.finditer(r"^\s*(?:(\d+):)?(\d{1,2}):(\d\d)\s*[-–|]?\s*(.+)$", desc, re.M):
        h, mi, s, name = m.groups()
        out.append((name.strip(), int(h or 0) * 3600 + int(mi) * 60 + int(s)))
    return out if len(out) >= 3 and out[0][1] == 0 else []


def storyboard_frames(spec, seconds, log=print):
    """the small preview pictures YouTube shows when you move over the timeline -> [(second, rgb image)]"""
    try:
        import cv2
        parts = spec.split("|")
        base = parts[0]
        lv = len(parts) - 2                                     # the largest previews
        w, h, count, cols, rows, interval, name, sigh = parts[-1].split("#")
        w, h, count, cols, rows = map(int, (w, h, count, cols, rows))
        per = cols * rows
        step = (int(interval) / 1000) if int(interval) else seconds / max(1, count)
        out = []
        for sheet in range((count + per - 1) // per):
            u = base.replace("$L", str(lv)).replace("$N", name.replace("$M", str(sheet))) + ("&" if "?" in base else "?") + "sigh=" + sigh
            img = cv2.imdecode(np.frombuffer(fetch(u), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                break
            for k in range(per):
                i = sheet * per + k
                if i >= count:
                    break
                r, c = divmod(k, cols)
                out.append((i * step, img[r * h:(r + 1) * h, c * w:(c + 1) * w, ::-1].copy()))
        return out
    except Exception as e:  # noqa: BLE001
        log(f"  previews not readable ({e}) - look taken from the defaults")
        return []


def family_of(name):
    low = name.lower()
    for rx, fam, ours in RULES:
        if re.search(rx, low):
            return fam, ours
    return "not identified", []


def analyse(url, log=print, info=None):
    m = ID.search(url or "")
    if not m:
        raise RuntimeError("not a YouTube video link")
    info = info or page(m.group(1))
    ch = info["chapters"] or chapters_from_text(info["description"])
    log(f"== reference: {info['title']}  ({info['seconds'] // 60}:{info['seconds'] % 60:02d}, {len(ch)} chapters)")
    secs = []
    for i, (name, t0) in enumerate(ch):
        t1 = ch[i + 1][1] if i + 1 < len(ch) else info["seconds"]
        fam, ours = family_of(name)
        secs.append({"name": name, "start": t0, "end": t1, "seconds": t1 - t0, "family": fam, "ours": ours,
                     "kind": "not a simulation" if NOT_SIM.search(name) else "simulation"})
    frames = storyboard_frames(info["storyboard"], info["seconds"], log) if info.get("storyboard") else []
    dark = None
    if frames:
        d = [float((f.max(2) < 40).mean()) for t, f in frames]
        dark = round(float(np.mean(d)), 2)
        for s in secs:
            v = [float((f.max(2) < 40).mean()) for t, f in frames if s["start"] <= t < s["end"]]
            s["dark_share"] = round(float(np.mean(v)), 2) if v else None
    sims = [s for s in secs if s["kind"] == "simulation"]
    if not sims:                                              # no chapters: only the count in the title and the length
        n = int((re.search(r"\b(\d{1,2})\b", info["title"]) or [0, 0])[1] or 0) or max(8, info["seconds"] // 28)
        log(f"  no chapters: {n} simulations taken from the title/length, mechanics unknown")
        sims = [{"name": "", "start": 0, "end": 0, "seconds": info["seconds"] / n, "family": "not identified", "ours": [],
                 "kind": "simulation"} for _ in range(n)]
        secs = sims
    total = sum(s["seconds"] for s in sims)
    style = "glow" if dark is None else "dark" if dark > .7 else "glow" if dark > .45 else "world"
    known = sum(s["family"] != "not identified" for s in sims)
    rep = {"source": info["title"], "url": f"https://www.youtube.com/watch?v={info['id']}", "video": {"duration": info["seconds"]},
           "sections": secs,
           "summary": {"simulations": len(sims), "not_simulations": len(secs) - len(sims), "average_seconds": round(total / max(1, len(sims)), 1),
                       "simulation_minutes": round(total / 60, 1), "dark_share": dark, "recognised": known,
                       "families": {f: sum(s["family"] == f for s in sims) for f in dict.fromkeys(s["family"] for s in sims)}}}
    rep["recipe"] = {"clips": len(sims), "minutes": max(2.0, total / 60), "average_seconds": rep["summary"]["average_seconds"], "style": style,
                     "families": [s["family"] for s in sims]}
    log(f"  {len(sims)} simulations, ~{rep['summary']['average_seconds']:.0f} s each, look {style}"
        f"{'' if dark is None else f' ({int(dark * 100)}% dark)'}; mechanics recognised from the chapter names: {known} of {len(sims)}")
    for s in sims:
        log(f"    {s['start'] // 60}:{s['start'] % 60:02d} {s['name'][:48]:48s} -> {s['family']}" + (f" (ours: {', '.join(s['ours'])})" if s["ours"] else ""))
    return rep


if __name__ == "__main__":
    r = analyse(sys.argv[1])
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1, ensure_ascii=False)
