"""Facebook Page publishing for Fleet Studio (Graph API, free).

One finished video becomes a WEEK of Facebook posts, one per day, all scheduled on Facebook's side right away:
  day +1 main video   day +2 image post (thumbnail)   day +3 Reel 1   day +4 fact card   day +5 Reel 2   day +6 question
Day 0 = the moment the video goes public on YouTube. Every post gets its own day and is scheduled at once; days already
used by another video are skipped, so 2 videos a week never put two posts on one day (posts move to the next free day).

Every post is ALWAYS delivered: if Facebook refuses or is down, or the day is too far ahead to schedule, the file is parked
in the repository's GitHub Release "fb-media" and the autopilot (every 2 hours) tries again until it is posted.
After a post is public and the YouTube video is public, the YouTube link is added as the first comment.

Page login: fleet/tokens/fb_<channel>.txt  (sealed by the website, opened with secret FLEET_VAULT_KEY)
            JSON {"page_id", "page_name", "token"}  - a Page token from a long-lived user token never expires.
"""
import datetime as dt
import os
import random
import re
import shutil
import subprocess
import tempfile
import time

import requests
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

import ai
import render

GRAPH_V = os.environ.get("FB_GRAPH_VERSION", "v23.0")
GRAPH = f"https://graph.facebook.com/{GRAPH_V}"
GRAPH_VIDEO = f"https://graph-video.facebook.com/{GRAPH_V}"
MAX_AHEAD = dt.timedelta(days=int(os.environ.get("FB_MAX_AHEAD_DAYS", "28")))   # Facebook schedules at most ~30 days ahead
MIN_AHEAD = dt.timedelta(minutes=20)                                          # and at least 10 minutes ahead
RELEASE = "fb-media"
DEFAULT_MINUTE = 17 * 60                                                      # 17:00 UTC = noon New York, 17:00 London

# (kind, day after the YouTube release, core?)  - every post is core: each gets its own day and is scheduled on
# Facebook right away (no more "reserve"); if two videos meet, the later posts simply move on to the next free day.
ORDER = [("video", 1, True), ("photo", 2, True), ("reel1", 3, True), ("fact", 4, True), ("reel2", 5, True),
         ("question", 6, True)]
LABEL = {"video": "main video", "photo": "image post", "reel1": "Reel 1", "reel2": "Reel 2", "fact": "fact card",
         "question": "question post"}
CORE = {k: core for k, _, core in ORDER}
CLAIM = dt.timedelta(hours=30)          # a reserved filler post takes its day this long before (if still free)


class FBError(Exception):
    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.code = code

    @property
    def login(self):            # token expired / removed, or a permission is missing -> needs "Reconnect Facebook"
        return self.code in (190, 102, 10, 200) or (isinstance(self.code, int) and 200 <= self.code < 300)

    @property
    def transient(self):
        return self.code in (None, 1, 2, 4, 17, 32, 341, 368, 6000, 6001, 351, 390)


def now():
    return dt.datetime.now(dt.timezone.utc)


def iso(t):
    return t.isoformat(timespec="seconds") if t else None


def parse(s):
    return dt.datetime.fromisoformat(s) if s else None


# ------------------------------------------------------------------ Graph API
def _call(url, token, data=None, files=None, method="POST", timeout=300, tries=4, headers=None, raw=None):
    last = None
    for n in range(tries):
        try:
            if raw is not None:
                r = requests.post(url, headers=headers, data=raw, timeout=timeout)
            else:
                d = dict(data or {})
                d["access_token"] = token
                r = requests.request(method, url, params=d if method == "GET" else None,
                                     data=None if method == "GET" else d, files=files, timeout=timeout)
            try:
                j = r.json()
            except ValueError:
                j = {"error": {"message": r.text[:300] or f"HTTP {r.status_code}"}}
            if isinstance(j, dict) and j.get("error"):
                e = j["error"]
                err = FBError(f"Facebook: {e.get('message', 'error')} (code {e.get('code')}"
                              f"{', ' + str(e.get('error_subcode')) if e.get('error_subcode') else ''})", e.get("code"))
                if r.status_code >= 500 and err.code is None:
                    err.code = 2
                raise err
            if r.status_code >= 400:
                raise FBError(f"Facebook: HTTP {r.status_code}", 2 if r.status_code >= 500 else 100)
            return j
        except FBError as e:
            last = e
            if not e.transient:
                raise
        except requests.RequestException as e:      # dropped connection
            last = FBError(f"Facebook unreachable: {str(e)[:150]}")
        time.sleep(15 * (n + 1))
    raise last


def _when(at):
    """Facebook parameters for 'publish at this time' (or right now)."""
    if at and at > now() + dt.timedelta(minutes=11):
        return {"published": "false", "scheduled_publish_time": str(int(at.timestamp()))}
    return {"published": "true"}


def upload_video(page, path, title, desc, at, thumb, log):
    """Chunked (resumable) Page video upload - works for long documentaries (several GB)."""
    pid, tok = page["page_id"], page["token"]
    size = os.path.getsize(path)
    log(f"  uploading main video to Facebook ({size / 1e6:.0f} MB)")
    s = _call(f"{GRAPH_VIDEO}/{pid}/videos", tok, {"upload_phase": "start", "file_size": str(size)})
    sess, vid = s["upload_session_id"], s.get("video_id")
    a, b, last = int(s["start_offset"]), int(s["end_offset"]), -10
    with open(path, "rb") as f:
        while a < b:
            f.seek(a)
            chunk = f.read(b - a)
            r = _call(f"{GRAPH_VIDEO}/{pid}/videos", tok, {"upload_phase": "transfer", "upload_session_id": sess,
                                                           "start_offset": str(a)},
                      files={"video_file_chunk": ("chunk.bin", chunk, "application/octet-stream")}, tries=8)
            a, b = int(r["start_offset"]), int(r["end_offset"])
            pct = int(100 * a / size)
            if pct >= last + 20:
                last = pct
                log(f"  facebook upload {pct}%")
    _call(f"{GRAPH_VIDEO}/{pid}/videos", tok, {"upload_phase": "finish", "upload_session_id": sess,
                                               "title": title[:250], "description": desc, **_when(at)})
    if thumb and vid:
        try:
            with open(thumb, "rb") as t:
                _call(f"{GRAPH}/{vid}/thumbnails", tok, {"is_preferred": "true"},
                      files={"source": (os.path.basename(thumb), t.read())}, tries=2)
        except FBError as e:
            log(f"  facebook thumbnail not set ({str(e)[:120]}) - Facebook picks a frame")
    return vid


def upload_reel(page, path, desc, at, log):
    """Reels publishing API: start -> upload bytes -> finish (scheduled or published)."""
    pid, tok = page["page_id"], page["token"]
    s = _call(f"{GRAPH}/{pid}/video_reels", tok, {"upload_phase": "start"})
    vid = s["video_id"]
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = _call(s.get("upload_url") or f"https://rupload.facebook.com/video-upload/{GRAPH_V}/{vid}", tok,
                  headers={"Authorization": f"OAuth {tok}", "offset": "0", "file_size": str(size)}, raw=f.read(),
                  timeout=600)
    if not r.get("success", True):
        raise FBError(f"Facebook Reel upload refused: {str(r)[:200]}", 2)
    w = _when(at)
    state = {"video_state": "SCHEDULED", "scheduled_publish_time": w["scheduled_publish_time"]} \
        if w["published"] == "false" else {"video_state": "PUBLISHED"}
    _call(f"{GRAPH}/{pid}/video_reels", tok, {"upload_phase": "finish", "video_id": vid, "description": desc, **state})
    return vid


def post_photo(page, path, caption, at):
    with open(path, "rb") as f:
        r = _call(f"{GRAPH}/{page['page_id']}/photos", page["token"], {"caption": caption, **_when(at)},
                  files={"source": (os.path.basename(path), f.read())})
    return r.get("post_id") or r.get("id")


def comment(obj, page, text):
    return _call(f"{GRAPH}/{obj}/comments", page["token"], {"message": text}, tries=2).get("id")


# ------------------------------------------------------------------ texts (AI)
def texts(meta, transcript, info, lang, secrets, log):
    """Facebook-native captions: short, emotional, 1-3 hashtags, no links (the link goes in the first comment)."""
    subject = (info or {}).get("subject") or ""
    prompt = f"""You run a successful Facebook Page that posts documentaries. Write Facebook posts for ONE new video,
in the SAME LANGUAGE as the transcript ({lang or 'auto'}). Facebook readers scroll fast: the first line must stop them.
Video title: {meta.get('title', '')}
Main subject: {subject}
YouTube description: {meta.get('description', '')[:1200]}
Transcript (start): {transcript[:5000]}

Return JSON with keys:
"video_title": title for the Facebook video, max 80 characters, curiosity, no clickbait lies,
"video_caption": 2-4 short lines: a hook line, one surprising detail, a question to the reader. Max 400 characters,
"photo_caption": 2-3 short lines for an image post of the thumbnail: a gripping hook about the story + "Full story on our page",
"reel_captions": 2 different one-or-two-line hooks for vertical Reels made from the video, max 150 characters each,
"fact_card": ONE true, surprising fact from the transcript, max 22 words, as a statement (shown big on an image),
"fact_caption": 1-2 lines that add context to that fact and invite a comment,
"question_card": ONE engaging question about the story for readers to answer, max 14 words (shown big on an image),
"question_caption": 1 line asking readers to answer in the comments,
"comment": one short line introducing the YouTube link (the link is added after it), e.g. "Watch the full documentary on YouTube:",
"hashtags": 3 hashtags with #.
Rules: no links, no emojis spam (max 1 emoji per text), never invent facts that are not in the transcript."""
    j = ai.llm_json(prompt, secrets, log) or {}

    def s(k, default, n=600):
        v = j.get(k)
        return (v.strip() if isinstance(v, str) and v.strip() else default)[:n]

    title = meta.get("title", "").split(" | ")[0]
    hook = (meta.get("description") or "").split("\n")[0][:300]
    tags = [h if h.startswith("#") else "#" + h for h in (j.get("hashtags") or meta.get("hashtags") or [])
            if isinstance(h, str) and h.strip()][:3]
    rc = [x for x in (j.get("reel_captions") or []) if isinstance(x, str) and x.strip()]
    rc += [t for t in meta.get("short_titles") or [] if isinstance(t, str)] + [title, title]
    words = re.findall(r"\S+", transcript)
    return {
        "video_title": s("video_title", title, 100),
        "video_caption": s("video_caption", hook or title),
        "photo_caption": s("photo_caption", f"{title}\nFull story on our page."),
        "reel_captions": [r.split(" | ")[0].replace("#shorts", "").strip()[:200] for r in rc[:2]],
        "fact_card": s("fact_card", " ".join(words[:20]) or title, 200),
        "fact_caption": s("fact_caption", title),
        "question_card": s("question_card", f"What do you think about {subject or 'this story'}?", 120),
        "question_caption": s("question_caption", "Tell us in the comments."),
        "comment": s("comment", "Watch the full documentary on YouTube:", 150),
        "hashtags": " ".join(tags),
    }


# ------------------------------------------------------------------ image cards (4:5 portrait, best size in the feed)
def _fit_text(draw, text, font_fn, max_w, max_h, start, stop=34):
    for size in range(start, stop - 1, -4):
        font = font_fn(size)
        lines, cur = [], ""
        for w in text.split():
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=font) <= max_w or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        lh = int(size * 1.22)
        if lh * len(lines) <= max_h and all(draw.textlength(x, font=font) <= max_w for x in lines):
            return font, lines, lh
    return font, lines, lh


def card(out, bg, headline, kicker, footer, blur=0, seed=0):
    """Image post in the same documentary look as the videos' thumbnails: the story's photo in the warm duotone
    colour mood, vignette, gold kicker, big worn-print headline, thin gold line with a diamond, film grain."""
    import numpy as np
    W, H = 1080, 1350
    gold = (226, 168, 56)
    try:
        with Image.open(bg) as im:
            base = ImageOps.fit(im.convert("RGB"), (W, H), Image.LANCZOS, centering=(0.5, 0.35))
        base = ImageOps.autocontrast(base.filter(ImageFilter.GaussianBlur(blur or 1.4)), cutoff=1)
    except Exception:                                    # noqa: BLE001
        base = render._smoke(W, H, seed)
    base = render._duotone(base)
    y = np.linspace(0, 1, H)[:, None, None]
    x = np.linspace(-1, 1, W)[None, :, None]
    if blur:                                             # question card: evenly dark, text in the middle
        shade = 0.42 * (1 - 0.30 * x ** 2) * (1 - 0.30 * (y * 2 - 1) ** 2)
    else:                                                # fact card: picture on top, dark text area below
        shade = (1 - 0.78 * np.clip((y - 0.30) / 0.55, 0, 1)) * (1 - 0.30 * x ** 2) * (1 - 0.25 * y ** 6)
    base = Image.fromarray((np.asarray(base, np.float32) * shade).clip(0, 255).astype(np.uint8))
    glow = Image.new("L", (W, H), 0)                     # soft golden light from the top right, like the thumbnails
    ImageDraw.Draw(glow).ellipse([W * 0.45, -H * 0.25, W * 1.3, H * 0.4], fill=70)
    base.paste(Image.new("RGB", (W, H), (255, 170, 60)), (0, 0), glow.filter(ImageFilter.GaussianBlur(150)))
    base = base.convert("RGBA")

    d = ImageDraw.Draw(base)
    pad = 84
    font, lines, lh = _fit_text(d, headline, render._serif, W - 2 * pad, 600, 96)
    block = lh * len(lines)
    top = H - 230 - block if not blur else (H - block) // 2 + 20
    kf = render._font(46)                                # gold kicker, letter-spaced
    kx = pad
    for ch in kicker.upper():
        d.text((kx, top - 120), ch, font=kf, fill=gold)
        kx += d.textlength(ch, font=kf) + 6
    txt = Image.new("L", (W, H), 0)                      # headline: deep shadow + worn print texture
    td = ImageDraw.Draw(txt)
    for i, ln in enumerate(lines):
        td.text((pad, top + i * lh), ln, font=font, fill=255)
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh.putalpha(ImageChops.offset(txt, 6, 8).filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.85)))
    base.alpha_composite(sh)
    worn = ImageChops.multiply(txt, render._grunge((W, H), seed))
    col = Image.new("RGBA", (W, H), (240, 234, 222, 0))
    col.putalpha(worn)
    base.alpha_composite(col)
    d = ImageDraw.Draw(base)
    ly, x0 = top + block + 34, pad                       # thin gold line with a diamond, as under the thumbnail words
    x1 = min(W - pad, pad + max(int(d.textlength(ln, font=font)) for ln in lines))
    cx = (x0 + x1) / 2
    d.line([(x0, ly), (cx - 26, ly)], fill=gold, width=3)
    d.line([(cx + 26, ly), (x1, ly)], fill=gold, width=3)
    d.polygon([(cx, ly - 14), (cx + 14, ly), (cx, ly + 14), (cx - 14, ly)], outline=gold, width=3)
    for ex in (x0, x1):
        d.ellipse([ex - 4, ly - 4, ex + 4, ly + 4], fill=gold)
    if footer:
        ff = render._font(32)
        d.text((pad, H - 96), footer.upper(), font=ff, fill=(214, 196, 162))
    rng = np.random.default_rng(seed)                    # film grain
    arr = np.asarray(base.convert("RGB"), np.float32) + rng.normal(0, 5, (H, W, 1))
    Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(out, "JPEG", quality=92)
    return out


def _archive_photo(work, exclude=None):
    best, bw = None, 0
    for root, _, names in os.walk(os.path.join(work, "photos")):
        for n in names:
            p = os.path.join(root, n)
            try:
                with Image.open(p) as im:
                    if im.width >= 800 and im.width * im.height > bw and p != exclude:
                        best, bw = p, im.width * im.height
            except Exception:                            # noqa: BLE001
                pass
    return best


# ------------------------------------------------------------------ the week plan
def plan(taken, anchor, kinds, minute):
    """kinds = available kinds. Returns {kind: datetime}. taken = set of 'YYYY-MM-DD' already used on this Page."""
    taken = set(taken)
    base = anchor.astimezone(dt.timezone.utc).date()
    out, last = {}, base
    for kind, off, core in ORDER:
        if core and kind in kinds:
            d = max(base + dt.timedelta(days=off), last + dt.timedelta(days=1))
            while d.isoformat() in taken:
                d += dt.timedelta(days=1)
            out[kind], last = d, d
            taken.add(d.isoformat())
    first = out.get("video", base)
    end = max(base + dt.timedelta(days=7), last)
    for kind, off, core in ORDER:
        if core or kind not in kinds:
            continue
        want = base + dt.timedelta(days=off)
        free = [first + dt.timedelta(days=k) for k in range(1, (end - first).days + 1)]
        free = [d for d in free if d.isoformat() not in taken]
        if not free:
            continue                                     # week is full (2 videos) -> filler skipped
        d = min(free, key=lambda x: (abs((x - want).days), x))
        out[kind] = d
        taken.add(d.isoformat())
    at = {}
    for k, d in out.items():
        t = dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=minute)
        at[k] = max(t, now() + MIN_AHEAD + dt.timedelta(minutes=5)).replace(second=0, microsecond=0)
    return at


# ------------------------------------------------------------------ parking files in a GitHub Release
def _gh(*args, check=True):
    repo = os.environ.get("GITHUB_REPOSITORY")
    cmd = ["gh", *args] + (["-R", repo] if repo else [])
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def stash(path, name, log):
    if not shutil.which("gh") or not os.environ.get("GH_TOKEN"):
        raise RuntimeError("cannot keep the file for a later Facebook retry (gh CLI / GH_TOKEN missing)")
    if _gh("release", "view", RELEASE, check=False).returncode:
        _gh("release", "create", RELEASE, "--title", "Facebook media waiting to be posted",
            "--notes", "Files the cloud keeps until Facebook accepts them. Deleted automatically after posting.",
            "--prerelease", check=False)
    tmp = os.path.join(tempfile.mkdtemp(prefix="stash_"), name)
    shutil.copy(path, tmp)
    r = _gh("release", "upload", RELEASE, tmp, "--clobber", check=False)
    shutil.rmtree(os.path.dirname(tmp), ignore_errors=True)
    if r.returncode:
        raise RuntimeError(f"could not keep {name} for the Facebook retry: {r.stderr[:200]}")
    log(f"  kept {name} in release '{RELEASE}' for the retry")
    return name


def unstash(name, folder):
    r = _gh("release", "download", RELEASE, "-p", name, "-D", folder, "--clobber", check=False)
    p = os.path.join(folder, name)
    if r.returncode or not os.path.isfile(p):
        raise RuntimeError(f"parked file {name} not found ({r.stderr[:150]})")
    return p


def unstash_delete(name):
    _gh("release", "delete-asset", RELEASE, name, "-y", check=False)


# ------------------------------------------------------------------ posting one post
def _publish(page, p, path):
    at = parse(p["at"])
    k, cap = p["kind"], p.get("caption", "")
    if k == "video":
        return upload_video(page, path, p.get("title") or "", cap, at, p.get("_thumb"), p["_log"])
    if k.startswith("reel"):
        return upload_reel(page, path, cap, at, p["_log"])
    return post_photo(page, path, cap, at)


def _attempt(page, p, path, item_id, log):
    """Try to publish p now. On failure the file is parked and the post waits for the next autopilot run."""
    at = parse(p["at"])
    if at - now() > MAX_AHEAD:
        p["status"], p["error"] = "pending", f"scheduled more than {MAX_AHEAD.days} days ahead - posted later"
        p["retry_at"] = iso(at - MAX_AHEAD + dt.timedelta(hours=1))
        if not p.get("asset"):
            p["asset"] = stash(path, f"{item_id}-{p['kind']}{os.path.splitext(path)[1]}", log)
        log(f"  {LABEL[p['kind']]}: {at:%a %d %b %H:%M} UTC is too far ahead -> waits, posted automatically later")
        return False
    if at < now() + MIN_AHEAD:                           # was waiting too long -> publish in a few minutes
        at = (now() + MIN_AHEAD + dt.timedelta(minutes=5)).replace(second=0, microsecond=0)
        p["at"] = iso(at)
    try:
        if page is None:
            raise FBError("Facebook not connected for this channel (Channels -> Connect Facebook)", 190)
        p["_log"] = log
        p["id"] = _publish(page, p, path)
        p.update(status="scheduled", error=None, retry_at=None, tries=p.get("tries", 0) + 1)
        if p.get("asset"):
            unstash_delete(p.pop("asset"))
        log(f"  facebook {LABEL[p['kind']]}: scheduled {at:%a %d %b %H:%M} UTC (id {p['id']})")
        return True
    except Exception as e:                               # noqa: BLE001
        tries = p.get("tries", 0) + 1
        login = isinstance(e, FBError) and e.login
        wait = dt.timedelta(hours=6 if login else min(24, 2 ** min(tries, 5)))
        p.update(status="pending", error=str(e)[:300], tries=tries, retry_at=iso(now() + wait))
        log(f"  facebook {LABEL[p['kind']]} not posted yet: {str(e)[:200]} -> retry {now() + wait:%d %b %H:%M} UTC")
        if not p.get("asset"):
            try:
                p["asset"] = stash(path, f"{item_id}-{p['kind']}{os.path.splitext(path)[1]}", log)
            except Exception as e2:                      # noqa: BLE001
                p.update(status="error", error=f"{str(e)[:150]} / {str(e2)[:150]}")
        return False
    finally:
        p.pop("_log", None)
        p.pop("_thumb", None)


# ------------------------------------------------------------------ called by fleet.produce after YouTube
def publish_item(item_id, c, cs, res, work, meta, transcript, info, lang, main, shorts, thumb, page_fn, secrets, log):
    """Plans the week, writes captions, makes the image cards and schedules everything on the Page.
    Never raises: a Facebook problem must not undo the finished YouTube upload."""
    try:
        fb = res.setdefault("facebook", {})
        fb["channel"] = c["id"]
        page = None
        try:
            page = page_fn(c["id"])
            log(f"  Page: {page.get('page_name') or page['page_id']}")
        except Exception as e:                           # noqa: BLE001
            log(f"  {e} - every post waits and is posted as soon as the Page is connected")
        yt = next((y for y in res.get("youtube") or [] if y["kind"] == "video"), None)
        fb["youtube"] = yt["id"] if yt else None
        fb["youtube_public"] = (yt or {}).get("publish")

        files = {"video": main, "photo": thumb}
        for n, sv in enumerate(shorts[:2]):
            files[f"reel{n + 1}"] = sv
        if not fb.get("posts"):                          # first time: plan the week + texts
            fill = c.get("fb_fill", True)
            kinds = {k for k in files if files[k]} | ({"photo", "fact", "question"} if fill else set())
            if not thumb:
                kinds.discard("photo")
            anchor = parse(fb["youtube_public"]) or now()
            times = plan(cs.get("fb_days", []), anchor, kinds, int(c.get("fb_minute", DEFAULT_MINUTE)))
            tx = texts(meta, transcript, info, lang, secrets, log)
            tags = ("\n\n" + tx["hashtags"]) if tx["hashtags"] else ""
            cap = {"video": tx["video_caption"], "photo": tx["photo_caption"], "fact": tx["fact_caption"],
                   "question": tx["question_caption"], "reel1": tx["reel_captions"][0], "reel2": tx["reel_captions"][1]}
            posts = []
            for kind, _, core in ORDER:
                if kind in times:                        # fillers wait in reserve until ~30 h before their day
                    posts.append({"kind": kind, "at": iso(times[kind]), "status": "new" if core else "reserve",
                                  "caption": cap[kind] + tags, **({"title": tx["video_title"]} if kind == "video" else {})})
            fb.update(posts=posts, comment=tx["comment"], card_texts={"fact": tx["fact_card"], "question": tx["question_card"]})
            days = {t.date().isoformat() for k, t in times.items() if CORE[k]}
            keep = (now() - dt.timedelta(days=3)).date().isoformat()
            cs["fb_days"] = sorted({d for d in cs.get("fb_days", []) if d >= keep} | days)
            log("  week plan: " + ", ".join(f"{LABEL[p['kind']]} {parse(p['at']):%a %d %b}" for p in posts))
        ct = fb.get("card_texts") or {}
        name = (page or {}).get("page_name") or c.get("fb_page") or c.get("name") or ""
        seed = sum(map(ord, item_id))
        if any(p["kind"] == "fact" for p in fb["posts"]):
            bg = _archive_photo(work) or thumb
            files["fact"] = card(os.path.join(work, "fb_fact.jpg"), bg, ct.get("fact", ""), "Did you know?", name, seed=seed)
        if any(p["kind"] == "question" for p in fb["posts"]):
            files["question"] = card(os.path.join(work, "fb_question.jpg"), thumb or _archive_photo(work),
                                     ct.get("question", ""), "Your turn", (name + "  ·  answer in the comments").strip(" ·"),
                                     blur=18, seed=seed + 1)
        for p in fb["posts"]:
            path = files.get(p["kind"])
            if not path:
                continue
            if p["status"] == "reserve":
                if parse(p["at"]) - now() <= CLAIM:
                    if _claim(cs, p, log):
                        _attempt(page, p, path, item_id, log)
                elif not p.get("asset"):
                    try:
                        p["asset"] = stash(path, f"{item_id}-{p['kind']}{os.path.splitext(path)[1]}", log)
                        log(f"  facebook {LABEL[p['kind']]}: reserved for {parse(p['at']):%a %d %b} (posted if the day stays free)")
                    except Exception as e:               # noqa: BLE001 - cannot keep it -> take the day now
                        log(f"  {str(e)[:150]}")
                        if _claim(cs, p, log):
                            _attempt(page, p, path, item_id, log)
                continue
            if p["status"] not in ("new", "pending", "error"):
                continue
            if p["kind"] == "video":
                p["_thumb"] = thumb
            _attempt(page, p, path, item_id, log)
        _status(fb)
    except Exception as e:                               # noqa: BLE001
        import traceback
        traceback.print_exc()
        res.setdefault("facebook", {})["status"] = "error"
        res["facebook"]["error"] = f"Facebook step failed: {str(e)[:300]}"
        log(res["facebook"]["error"])


def _claim(cs, p, log):
    """A reserved filler post takes its day only if no main video / Reel of a newer video needs it."""
    day = parse(p["at"]).date().isoformat()
    days = set(cs.get("fb_days", []))
    if day in days:
        p.update(status="skipped", error=None)
        if p.get("asset"):
            unstash_delete(p.pop("asset"))
        log(f"  facebook {LABEL[p['kind']]}: {day} is needed by another video -> left out")
        return False
    cs["fb_days"] = sorted(days | {day})
    return True


def _status(fb):
    st = {p["status"] for p in fb.get("posts", [])}
    fb["status"] = "error" if "error" in st else "pending" if ("pending" in st or "new" in st) else "done"
    fb["error"] = next((p.get("error") for p in fb.get("posts", []) if p.get("error")), None)


# ------------------------------------------------------------------ every autopilot run
def maintain(state, page_fn, log=print):
    """Every autopilot run: posts parked files that are due (failed earlier, or reserved filler posts whose day has come)
    and adds the YouTube link as first comment to posts that are public.
    Returns (ids of items changed, ids of channels whose Facebook calendar changed)."""
    changed, chans, pages, folder = set(), set(), {}, tempfile.mkdtemp(prefix="fbretry_")

    def page_for(cid):
        if cid not in pages:
            try:
                pages[cid] = page_fn(cid)
            except Exception as e:                       # noqa: BLE001
                pages[cid] = e
        return pages[cid]

    def post_parked(pg, p, item_id, title):
        if isinstance(pg, Exception):
            p.update(status="pending", error=str(pg)[:300], retry_at=iso(now() + dt.timedelta(hours=6)))
            return
        try:
            path = unstash(p["asset"], folder)
        except Exception as e:                           # noqa: BLE001
            p.update(status="error", error=str(e)[:300])
            return
        log(f"facebook: {title[:60]} - {LABEL[p['kind']]}")
        _attempt(pg, p, path, item_id, log)
        try:
            os.remove(path)
        except OSError:
            pass

    try:
        for item_id, res in state.get("items", {}).items():
            fb = res.get("facebook")
            if not fb or not fb.get("posts") or not fb.get("channel"):
                continue
            cid, title = fb["channel"], res.get("title") or item_id
            pg = page_for(cid)
            for p in fb["posts"]:
                at = parse(p["at"])
                due = not p.get("retry_at") or parse(p["retry_at"]) <= now()
                if p["status"] == "reserve":             # old plans: reserved posts take their day now
                    changed.add(item_id)
                    chans.add(cid)
                    if not p.get("asset"):
                        p.update(status="skipped")
                    elif _claim(state["channels"].setdefault(cid, {}), p, log):
                        post_parked(pg, p, item_id, title)
                elif p["status"] == "pending" and due and p.get("asset") and at - now() <= MAX_AHEAD:
                    changed.add(item_id)
                    post_parked(pg, p, item_id, title)
                elif p["status"] == "scheduled" and at + dt.timedelta(minutes=10) <= now():
                    p["status"] = "posted"
                    changed.add(item_id)
                if (p["status"] == "posted" and p.get("id") and fb.get("youtube") and not p.get("comment")
                        and not isinstance(pg, Exception)
                        and (not fb.get("youtube_public") or parse(fb["youtube_public"]) <= now())):
                    try:
                        comment(p["id"], pg, f"{fb.get('comment') or 'Watch the full video on YouTube:'} "
                                             f"https://youtu.be/{fb['youtube']}")
                        p["comment"] = "done"
                        log(f"facebook: YouTube link commented on {LABEL[p['kind']]} of {title[:50]}")
                    except FBError as e:
                        p["ctries"] = p.get("ctries", 0) + 1
                        if e.login or p["ctries"] >= 6:  # missing pages_manage_engagement -> stop trying
                            p["comment"] = "skipped"
                            log(f"facebook comment skipped: {str(e)[:150]}")
                    changed.add(item_id)
            if item_id in changed:
                _status(fb)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return changed, chans
