"""Fleet Studio cloud production runner (runs inside GitHub Actions).

  python runner/fleet.py produce  --item <id>      make one queued video now
  python runner/fleet.py autopilot                  make the next videos for channels with autopilot on
  python runner/fleet.py import   --channel <id> --handle @name   put every video of a reference channel in the queue

Repo files:  fleet/channels.json  fleet/queue.json  (written by the website)
             fleet/state.json                       (written by this runner: results, schedule slots)
Secrets:     YT_TOKEN_<CHANNELID>  (Google refresh token JSON, saved by the website)   YT_COOKIES (optional)
Facebook:    fleet/tokens/fb_<channel>.txt (sealed Page login) -> runner/facebook.py posts the video, 2 Reels and the
             week's image/fact/question posts; the autopilot retries waiting posts and adds the YouTube link comments.
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import ai  # noqa: E402
import broll  # noqa: E402
import documentary  # noqa: E402
import dossier  # noqa: E402
import facebook  # noqa: E402
import render  # noqa: E402
import speech  # noqa: E402

FLEET = os.path.join(ROOT, "fleet")
OUT = os.path.join(ROOT, "out")
LOCALES = {"es": "es-ES", "pt": "pt-BR", "fr": "fr-FR", "de": "de-DE", "it": "it-IT", "hi": "hi-IN", "id": "id-ID",
           "ru": "ru-RU", "tr": "tr-TR", "pl": "pl-PL", "nl": "nl-NL", "ja": "ja-JP", "ko": "ko-KR", "zh": "zh-CN"}
GAPS = {"auto48": 48, "auto72": 72, "auto96": 96}
AHEAD = int(os.environ.get("FLEET_AHEAD", "3"))          # scheduled videos kept waiting per channel
PER_RUN = int(os.environ.get("FLEET_PER_RUN", "2"))      # videos per autopilot run (YouTube quota ~6 uploads/day)
SECRETS = {k: os.environ[k] for k in ("PEXELS_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "YT_COOKIES", "FLEET_VAULT_KEY") if os.environ.get(k)}
SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly"]


# ------------------------------------------------------------------ repo files
def rj(name, default):
    try:
        with open(os.path.join(FLEET, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def wj(name, data):
    with open(os.path.join(FLEET, name), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)


def git(*a, check=True):
    return subprocess.run(["git", *a], cwd=ROOT, check=check, capture_output=True, text=True)


def commit(msg, paths):
    """Commit + push, re-applying our change if the website pushed meanwhile."""
    git("add", "-A", *paths)
    if not git("diff", "--cached", "--quiet", check=False).returncode:
        return
    git("commit", "-m", msg)
    for _ in range(6):
        if not git("push", check=False).returncode:
            return
        git("pull", "--rebase", "-X", "theirs", check=False)
        time.sleep(3)
    raise RuntimeError("could not push results to the repository")


def now():
    return dt.datetime.now(dt.timezone.utc)


def iso(t):
    return t.isoformat(timespec="seconds") if t else None


def parse(s):
    return dt.datetime.fromisoformat(s) if s else None


def summary(md):
    p = os.environ.get("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write(md + "\n")
    print(md)


# ------------------------------------------------------------------ YouTube API
def youtube(channel_id):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    raw = vault_token(channel_id)
    creds = Credentials.from_authorized_user_info(json.loads(raw), SCOPES)
    creds.refresh(Request())
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def vault_token(channel_id):
    """YouTube login of a channel: fleet/tokens/<id>.txt, sealed by the website with the vault PUBLIC key.
    Only the private key (secret FLEET_VAULT_KEY) can open it - same method GitHub uses for its secrets."""
    return vault_open(f"{channel_id}.txt", "YouTube not connected for this channel (website -> Channels -> Connect YouTube)")


def fb_page(channel_id):
    """Facebook Page login of a channel (sealed the same way): {"page_id", "page_name", "token"}."""
    page = json.loads(vault_open(f"fb_{channel_id}.txt",
                                 "Facebook not connected for this channel (website -> Channels -> Connect Facebook)"))
    if not page.get("page_id") or not page.get("token"):
        raise RuntimeError("Facebook login is incomplete - Channels -> Reconnect Facebook")
    return page


def fb_wanted(it, c):
    """Per video choice (Produce form) wins; otherwise the channel's 'Post to Facebook' switch. Only for uploads."""
    return bool(it.get("upload")) and bool(it["facebook"] if "facebook" in it else c.get("facebook"))


def vault_open(fname, missing):
    import base64
    from nacl.public import PrivateKey, SealedBox
    p = os.path.join(FLEET, "tokens", fname)
    if not os.path.isfile(p):
        raise RuntimeError(missing)
    if not SECRETS.get("FLEET_VAULT_KEY"):
        raise RuntimeError("secret FLEET_VAULT_KEY missing - connect YouTube again on the website")
    box = SealedBox(PrivateKey(base64.b64decode(SECRETS["FLEET_VAULT_KEY"])))
    with open(p, encoding="utf-8") as f:
        return box.decrypt(base64.b64decode(f.read().strip())).decode("utf-8")


def video_meta(yt, vid):
    items = yt.videos().list(part="snippet,contentDetails", id=vid).execute().get("items") or []
    if not items:
        return {"title": "", "description": "", "tags": []}
    s = items[0]["snippet"]
    return {"title": s.get("title", ""), "description": s.get("description", ""), "tags": (s.get("tags") or [])[:30],
            "lang": s.get("defaultAudioLanguage") or s.get("defaultLanguage")}


def channel_uploads(yt, handle):
    h = handle.strip()
    if "youtube.com/" in h:
        h = h.split("youtube.com/")[1].split("/")[0]
    if h.startswith("channel/") or h.startswith("UC"):
        req = {"id": h.replace("channel/", "")}
    else:
        req = {"forHandle": h if h.startswith("@") else "@" + h}
    ch = yt.channels().list(part="contentDetails,snippet", **req).execute().get("items") or []
    if not ch:
        raise RuntimeError(f"channel {handle} not found")
    pl = ch[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    out, tok = [], None
    while True:
        r = yt.playlistItems().list(part="contentDetails,snippet", playlistId=pl, maxResults=50, pageToken=tok).execute()
        for i in r.get("items", []):
            vid = i["contentDetails"]["videoId"]
            out.append({"id": vid, "title": i["snippet"].get("title", ""), "url": f"https://www.youtube.com/watch?v={vid}"})
        tok = r.get("nextPageToken")
        if not tok:
            return out


def clean_text(s, max_bytes, single_line=False):
    """YouTube rejects '<' and '>' , control characters, and descriptions over 5000 BYTES (not characters)."""
    s = (s or "").replace("<", "‹").replace(">", "›")
    s = "".join(ch for ch in s if ch in "\n\t" or (ch.isprintable() and ch not in "﻿​  "))
    if single_line:
        s = " ".join(s.split())
    s = s.strip()
    while len(s.encode("utf-8")) > max_bytes:
        s = s[:-max(1, (len(s.encode("utf-8")) - max_bytes) // 3)]
    return s.strip()


def upload(yt, path, title, desc, tags, publish_at, thumb, log, lang=None, style=None):
    import seo9
    from googleapiclient.http import MediaFileUpload
    title = clean_text(title, 300, True)[:100]
    desc = clean_text(desc, 4800)
    tags = [clean_text(t, 100, True).replace(",", " ") for t in tags if t]
    status = {"selfDeclaredMadeForKids": False}
    if publish_at:
        status.update(privacyStatus="private", publishAt=publish_at.strftime("%Y-%m-%dT%H:%M:%S.000Z"))
    else:
        status["privacyStatus"] = "public"
    snip = {"title": title[:100], "description": desc, "tags": [t for t in tags if t][:30], "categoryId": seo9.CATEGORY.get(style, "22")}
    if lang:
        snip["defaultLanguage"] = snip["defaultAudioLanguage"] = lang
    req = yt.videos().insert(part="snippet,status", body={"snippet": snip, "status": status},
                             media_body=MediaFileUpload(path, chunksize=16 * 1024 * 1024, resumable=True))
    req.headers["slug"] = seo9.file_name(title) + os.path.splitext(path)[1]        # the file name that YouTube sees
    log(f"  uploading {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.0f} MB)")
    resp, fails, last = None, 0, -10
    while resp is None:
        try:
            st, resp = req.next_chunk(num_retries=3)
            fails = 0
            if st and int(st.progress() * 100) >= last + 10:
                last = int(st.progress() * 100)
                log(f"  upload {last}%")
        except Exception as e:                       # noqa: BLE001 - dropped connection: resume where it stopped
            msg = str(e)
            if "quota" in msg.lower() or "uploadLimitExceeded" in msg or ("HttpError 4" in repr(e) and "429" not in msg):
                raise
            fails += 1
            if fails > 10:
                raise
            log(f"  upload interrupted ({msg[:100]}) - resuming in {10 * fails} s (try {fails}/10)")
            time.sleep(10 * fails)
    vid = resp["id"]
    log(f"  uploaded https://youtu.be/{vid} " + (f"(public at {publish_at:%Y-%m-%d %H:%M} UTC)" if publish_at else "(public)"))
    if thumb:
        try:
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(thumb)).execute()
            log("  winning thumbnail attached")
        except Exception as e:                       # noqa: BLE001
            log(f"  thumbnail not attached: {str(e)[:200]}  (verify the channel at youtube.com/verify)")
            try:
                keep_thumb(vid, thumb, log)
            except Exception as e2:                  # noqa: BLE001  the video is up: never fail because of its thumbnail
                log(f"  thumbnail could not be kept: {e2}")
    return vid


THUMBS = os.path.join(FLEET, "thumbs")                   # <channel>_<video id>.jpg: refused thumbnails, sent again by the autopilot
UPLOADER = {"channel": ""}                               # the channel produce() works for


def keep_thumb(vid, thumb, log=print):
    """YouTube refuses thumbnails until the channel is verified by phone: keep the picture and try again later"""
    from PIL import Image
    os.makedirs(THUMBS, exist_ok=True)
    with Image.open(thumb) as im:
        im.convert("RGB").save(os.path.join(THUMBS, f"{UPLOADER['channel']}_{vid}.jpg"), quality=92)
    log("  thumbnail kept: it is sent again every few hours until YouTube takes it")


def resend_thumbs(state, connect=None, log=print):
    """every waiting thumbnail once more, one refused try per channel is enough -> True when something changed"""
    from googleapiclient.http import MediaFileUpload
    changed, shut = False, {}
    for p in sorted(glob.glob(os.path.join(THUMBS, "*.jpg"))):
        cid, vid = os.path.basename(p)[:-4].split("_", 1)
        cs = state["channels"].setdefault(cid, {})
        if cid in shut:
            continue
        try:
            yt = (connect or youtube)(cid)
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(p)).execute()
            log(f"thumbnail sent again: https://youtu.be/{vid}")
            os.remove(p)
            cs.pop("thumb_error", None)
            changed = True
        except Exception as e:                           # noqa: BLE001
            msg = str(e)
            log(f"thumbnail of {vid} still refused: {msg[:160]}")
            if "videoNotFound" in msg or "404" in msg:       # the video is gone: nothing to wait for
                os.remove(p)
                changed = True
                continue
            shut[cid] = True
            if cs.get("thumb_error") is None:
                cs["thumb_error"] = "YouTube refuses thumbnails: verify this channel by phone at youtube.com/verify"
                changed = True
    return changed


# ------------------------------------------------------------------ downloads
def ytdlp(url, work, what, log):
    """Cloud servers are often blocked by YouTube - that is why the website can send the MP3 itself."""
    import yt_dlp
    o = {"quiet": True, "no_warnings": True, "noprogress": True}
    if SECRETS.get("YT_COOKIES"):
        ck = os.path.join(work, "cookies.txt")
        with open(ck, "w", encoding="utf-8") as f:
            f.write(SECRETS["YT_COOKIES"])
        o["cookiefile"] = ck
    if what == "audio":
        o.update(format="bestaudio[ext=m4a]/bestaudio", outtmpl=os.path.join(work, "ref_audio.%(ext)s"))
    else:
        o.update(format="bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]", outtmpl=os.path.join(work, "ref_video.%(ext)s"))
    with yt_dlp.YoutubeDL(o) as y:
        y.download([url])
    pre = "ref_audio." if what == "audio" else "ref_video."
    for n in os.listdir(work):
        if n.startswith(pre) and not n.endswith(".part"):
            log(f"downloaded reference {what}")
            return os.path.join(work, n)
    raise RuntimeError(f"reference {what} not downloaded")


def repo_file(rel):
    if not rel:
        return None
    p = os.path.join(ROOT, rel)
    if os.path.isfile(p):
        return p
    parts = sorted(glob.glob(glob.escape(p) + ".part[0-9][0-9][0-9]"))
    if not parts:                                        # big uploads arrive in parts: join them outside the repo
        return None
    joined = os.path.join(tempfile.mkdtemp(prefix="joined_"), os.path.basename(p))
    with open(joined, "wb") as out:
        for part in parts:
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out)
    return joined


# ------------------------------------------------------------------ one video
def next_slot(st, gap_h):
    t = now() + dt.timedelta(minutes=30)
    last = parse(st.get("last_slot"))
    return (max(t, last + dt.timedelta(hours=gap_h)) if last else t).replace(second=0, microsecond=0)


def link_words(it, c, log):
    """a reference link -> (its title + description, its length in minutes). Read by the cloud itself, nothing runs on the user's PC:
    the official YouTube API, else YouTube's public title service. ("", None) without a link"""
    m = re.search(r"(?:v=|youtu\.be/|shorts/|live/|embed/)([\w-]{11})", it.get("ref_url") or "")
    if not m:
        return "", None
    try:
        v = youtube(c["id"]).videos().list(part="snippet,contentDetails", id=m.group(1)).execute()["items"][0]
        q = re.match(r"P(?:\d+D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", v["contentDetails"]["duration"])
        secs = sum(int(x or 0) * k for x, k in zip(q.groups(), (3600, 60, 1)))
        log(f"  reference read: {secs // 60}:{secs % 60:02d} min")
        return v["snippet"].get("title", "") + "\n" + v["snippet"].get("description", ""), secs / 60
    except Exception as e:  # noqa: BLE001
        log(f"  reference not readable with the YouTube API ({str(e)[:120]}) - reading its title only")
    try:
        import requests
        return requests.get("https://www.youtube.com/oembed", params={"url": f"https://www.youtube.com/watch?v={m.group(1)}", "format": "json"}, timeout=20).json()["title"], None
    except Exception as e:  # noqa: BLE001
        log(f"  reference not readable ({str(e)[:120]}) - making a video with own ideas")
    return "", None


def produce_sims(it, c, work, log):
    """2D challenge videos (runner/sims/show.py): guess the picture 1 ball builds, what is behind the wall, who survives.
    A reference link sets the type, the theme and the length; the levels, pictures and words are always our own and new."""
    from sims import show
    seed = it.get("seed") or (sum(map(ord, it["id"])) * 7919 + int(time.time())) % (2 ** 31 - 1)
    text, long = link_words(it, c, log)
    minutes = it.get("minutes") or c.get("minutes") or (min(10.0, max(5.0, long)) if long else None)
    r = show.produce(os.path.join(work, "sims"), minutes=minutes, seed=seed, shorts=2 if it.get("shorts", True) else 0, memory=os.path.join(FLEET, "pro_memory.json"), log=log,
                     res=str(it.get("res") or c.get("res") or "4k"), text=text)
    meta = r["meta"]
    if it.get("title"):
        meta["title"] = it["title"]
    log(f"  title: {meta['title']}")
    thumb = repo_file(it.get("thumb"))
    thumb = shutil.copy(thumb, os.path.join(work, "thumbnail" + os.path.splitext(thumb)[1])) if thumb else r["thumb"]
    return r["main"], r["shorts"], meta, thumb


STYLES_3D = ("marble", "space", "lab", "arena")                       # runner/studio3d (Blender)
AUTO_STYLES = ("sims",) + STYLES_3D                     # need no reference video -> autopilot queues them itself


def settings_3d(it, c):
    """dashboard settings of a 3D video: the queue item overrides the channel."""
    def g(k, d=None):
        for src in (it, c):
            if src.get(k) not in (None, ""):
                return src[k]
        return d
    opts = {k: g(k) for k in ("theme", "count", "speed", "camera", "light", "stars", "scenes", "loops", "background") if g(k) not in (None, "")}
    return {"category": it.get("style") or c.get("style"), "minutes": g("minutes"), "fps": int(g("fps", 30)),
            "res": g("res", "1080p"), "aspect": g("aspect", "16:9"),
            "shorts": int(g("shorts3d", 1)) if it.get("shorts", True) else 0,
            "music": g("music", True) not in (False, "off", "0", 0), "opts": opts, "seed": it.get("seed")}


def plan_3d(it, c, work, log=print):
    from studio3d import make as m3
    s = settings_3d(it, c)
    seed = s["seed"] or (sum(map(ord, it["id"])) * 7919 + int(time.time())) % (2 ** 31 - 1)
    return m3.plan(s["category"], work, s["minutes"], seed, s["fps"], s["res"], s["aspect"], s["opts"], s["shorts"],
                   music=s["music"], log=log)


def produce_3d(it, c, work, log):
    """Marble Run / Space & Universe. GitHub: the frames were rendered by the render3d.yml machines and are only
    joined here (STUDIO3D_WORK). On a PC: everything is rendered here (needs Blender)."""
    from studio3d import make as m3
    pre = os.environ.get("STUDIO3D_WORK")
    if pre:
        r = m3.finish(m3.load_plan(pre), pre, log)
    else:
        w = os.path.join(work, "studio3d")
        P = plan_3d(it, c, w, log)
        for ch in P["chunks"]:
            m3.render_chunk(P, ch["id"], w, log)
        r = m3.finish(P, w, log)
    meta = r["meta"]
    if it.get("title"):
        meta["title"] = it["title"]
    log(f"  title: {meta['title']}")
    thumb = repo_file(it.get("thumb"))
    thumb = shutil.copy(thumb, os.path.join(work, "thumbnail" + os.path.splitext(thumb)[1])) if thumb else r["thumb"]
    return r["main"], r["shorts"], meta, thumb


LAB_USED = os.path.join(FLEET, "lab_used.json")
COSMOS_USED = os.path.join(FLEET, "cosmos_used.json")         # space topics that were already made


def lab_recipe(it, c, log):
    """the idea of the reference video. Best: read by the Local Audio Bridge on the user's PC (saved with the queue item).
    Else the title and description from the official YouTube API: they name the kinds of scenes. Else None = own ideas"""
    if (it.get("recipe") or {}).get("scenes") if isinstance(it.get("recipe"), dict) else None:
        return it["recipe"]
    if not it.get("ref_url"):
        return None
    from studio3d import lab_ref
    text = link_words(it, c, log)[0]
    try:
        return lab_ref.from_words(*(text.split("\n", 1) + [""])[:2], log) if text else None
    except Exception as e:                               # noqa: BLE001
        log(f"  no kinds of scenes in the reference ({str(e)[:150]}) - making a video with own ideas")
    return None


MEM_3D = os.path.join(FLEET, "arena_memory.json")


def read_list(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def kind_3d(it, c, log=print):
    """the one option "3D marble race" makes every kind of 3D video -> "arena" (challenge), "race" or "lab" (soft, glass, paint ... tests).
    The link decides; without a link the kinds take turns. Own race settings (theme, number of marbles ...) mean a race"""
    style = it.get("style") or c.get("style")
    if style != "marble":
        return {"space": "cosmos"}.get(style, style)
    text = link_words(it, c, log)[0].lower()
    if text:
        import re as _re
        head = text.split("\n")[0]
        if _re.search(r"marble (run|race)|\brac(e|es|ing)\b", head):
            return "race"
        # a challenge only when the link really is one; everything else is the realistic studio: soft, thick, glass, brushes ...
        return "arena" if _re.search(r"guess|\bquiz|flags?\b|surviv|battle|last .{0,20}standing|\bvs\b.{0,30}\bwins?\b|who wins|country|countries|eliminat|1 ball (builds|makes)", head) else "lab"
    # "pexels", "video" and "image" come from the hidden box of the talking videos: the website sends one with every video
    if it.get("theme") or it.get("count") or it.get("background") not in (None, "", "pexels", "video", "image"):
        return "race"
    past = [u for u in read_list(MEM_3D) if u.startswith("3d|")]
    return ("lab", "lab", "lab", "arena")[len(past) % 4]


def remember_3d(keys, item):
    save_memory(MEM_3D, lambda: wj("arena_memory.json", read_list(MEM_3D) + list(keys)), item)


def plan_arena(it, c, work, log=print):
    """3D challenge video (runner/studio3d/arena3d.py)"""
    from studio3d import arena3d
    seed = it.get("seed") or (sum(map(ord, it["id"])) * 7919 + int(time.time())) % (2 ** 31 - 1)
    text, long = link_words(it, c, log)
    minutes = float(it.get("minutes") or c.get("minutes") or (min(5.0, max(3.0, long)) if long else 4))
    P = arena3d.plan(work, minutes, seed, it.get("res") or c.get("res") or "4k", read_list(os.path.join(FLEET, "pro_memory.json")) + read_list(MEM_3D), text, log=log)
    remember_3d(arena3d.keys(P) + ["3d|arena"], it["id"])
    return P


def plan_any3d(it, c, work, log=print):
    """-> (kind, list of parts for the drawing machines, words for the summary)"""
    kind = kind_3d(it, c, log)
    log(f"== 3D video, kind: {kind}")
    if kind == "cosmos":
        P = plan_cosmos(it, c, work, log)
        return kind, list(range(len(P["chunks"]) + 2)), f"Space video: {P['title']}, {P['frames'] / 1800:.1f} min\n\n" + "\n".join(f"- {q['ask']}" for q in P["chapters"])
    if kind == "arena":
        P = plan_arena(it, c, work, log)
        return kind, list(range(len(P["chunks"]) + 1)), f"3D challenge '{P['kind']}' with {P['theme']}: {P['title']}\n\n" + "\n".join(f"- {j['grade']}: {j['chapter']}" for j in P["levels"])
    if kind == "lab":
        P = plan_lab(it, c, work, log)
        if it.get("style") == "marble" or c.get("style") == "marble":
            remember_3d(["3d|lab"], it["id"])
        return kind, list(range(len(P["chunks"]) + 1)), f"3D tests: {len(P['scenes'])} scenes, {P['seconds'] / 60:.1f} min\n\n" + "\n".join(f"- {s['name']}" for s in P["scenes"])
    from studio3d import make as m3
    if (it.get("style") or c.get("style")) == "marble":
        if not (it.get("minutes") or c.get("minutes")):
            it = dict(it, minutes=3)
        it = dict(it, res="1080p", fps=30)                   # a race picture takes 100 s in Full HD: 4K would run for days
        remember_3d(["3d|race"], it["id"])
    P = plan_3d(it, c, work, log)
    return kind, [ch["id"] for ch in P["chunks"]], f"3D plan: {len(P['clips'])} clips in {len(P['chunks'])} parts - about {m3.estimate_hours(P):.1f} h on 20 machines"


def plan_cosmos(it, c, work, log=print):
    """space & universe: true sizes, speeds and numbers (runner/cosmos). The next unused topic of the 10-year plan; a link chooses the kind"""
    from cosmos import video as cosmos
    seed = it.get("seed") or (sum(map(ord, it["id"])) * 7919 + int(time.time())) % (2 ** 31 - 1)
    res = it.get("res") or c.get("res") or "4k"
    P = cosmos.plan(work, min(10.0, max(.5, float(it.get("minutes") or c.get("minutes") or 4))), seed, res if res in cosmos.SIZE else "4k", read_list(COSMOS_USED), text=link_words(it, c, log)[0], log=log)
    save_memory(COSMOS_USED, lambda: cosmos.remember(COSMOS_USED, P), it["id"])
    return P


def produce_cosmos(it, c, work, log):
    from cosmos import video as cosmos
    w = os.environ.get("STUDIO3D_WORK")
    if not w:
        w = os.path.join(work, "cosmos")
        for i in range(cosmos.parts(plan_cosmos(it, c, w, log))):
            cosmos.chunk(w, i, log)
    r = cosmos.finish(w, log)                            # checks the files too: a broken video is never uploaded
    meta = r["meta"]
    if it.get("title"):
        meta["title"] = it["title"]
    thumb = repo_file(it.get("thumb")) or r["thumb"]
    thumb = shutil.copy(thumb, os.path.join(work, "thumbnail" + os.path.splitext(thumb)[1]))
    return r["main"], r["shorts"] if it.get("shorts", True) else [], meta, thumb


def produce_any3d(it, c, work, log):
    pre = os.environ.get("STUDIO3D_WORK")
    if (pre and os.path.isfile(os.path.join(pre, "cosmos_plan.json"))) or (not pre and kind_3d(it, c, log) == "cosmos"):
        return produce_cosmos(it, c, work, log)
    if not pre:
        pre = os.path.join(work, "arena")
        if kind_3d(it, c, log) != "arena":
            return (produce_lab if kind_3d(it, c, log) == "lab" else produce_3d)(it, c, work, log)
        from studio3d import arena3d
        P = plan_arena(it, c, pre, log)
        for i in range(len(P["chunks"]) + 1):
            arena3d.chunk(pre, i, log)
    if os.path.isfile(os.path.join(pre, "lab_plan.json")):
        return produce_lab(it, c, work, log)
    if not os.path.isfile(os.path.join(pre, "arena_plan.json")):
        return produce_3d(it, c, work, log)
    from studio3d import arena3d
    r = arena3d.finish(pre, log=log)
    meta = r["meta"]
    if it.get("title"):
        meta["title"] = it["title"]
    log(f"  title: {meta['title']}")
    thumb = repo_file(it.get("thumb")) or r["thumb"]
    thumb = shutil.copy(thumb, os.path.join(work, "thumbnail" + os.path.splitext(thumb)[1]))
    return r["main"], r["shorts"] if it.get("shorts", True) else [], meta, thumb


def remember_lab(P, item):
    """the ideas of a planned video are used up: no other video may show them. Two videos can be planned at the same time, so
    ours are always ADDED to the newest list on GitHub (a normal merge could drop the other video's ideas)"""
    from studio3d import lab_video
    save_memory(LAB_USED, lambda: lab_video.remember(LAB_USED, P), item)


def save_memory(path, add, item):
    """add() writes the new entries into the newest version of the file"""
    if item == "test":
        return None
    if not os.environ.get("GITHUB_ACTIONS"):
        return add()
    br = git("rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip() or "main"
    for n in range(12):
        git("fetch", "-q", "origin", br)
        git("reset", "-q", "--hard", f"origin/{br}")
        add()
        git("add", os.path.relpath(path, ROOT))
        git("commit", "-q", "-m", f"3D ideas used by {item}")
        if not git("push", "-q", "origin", br, check=False).returncode:
            return None
        time.sleep(2 + 3 * n)
    raise RuntimeError("could not save the list of used 3D ideas")


def plan_lab(it, c, work, log=print):
    from studio3d import lab_video
    seed = it.get("seed") or (sum(map(ord, it["id"])) * 7919 + int(time.time())) % (2 ** 31 - 1)
    P = lab_video.plan(work, float(it.get("minutes") or c.get("minutes") or 4), seed, it.get("res") or c.get("res") or "4k", 30, LAB_USED,
                       recipe=lab_recipe(it, c, log), log=log)
    remember_lab(P, it["id"])
    return P


def produce_lab(it, c, work, log):
    """3D physics tests (runner/studio3d/lab_*.py). GitHub: the parts were drawn by render3d.yml and are joined here"""
    from studio3d import lab_check, lab_video
    w = os.environ.get("STUDIO3D_WORK")
    if not w:
        w = os.path.join(work, "lab")
        P = plan_lab(it, c, w, log)
        for i in range(len(P["chunks"]) + 1):
            lab_video.chunk(w, i, log=log)
    meta = lab_video.finish(w, log)
    lab_check.gate(w)                                    # a broken video is never uploaded
    short = lab_video.short(w, log=log) if it.get("shorts", True) else None
    if it.get("title"):
        meta["title"] = it["title"]
    thumb = repo_file(it.get("thumb")) or os.path.join(w, "thumbnail.jpg")
    thumb = shutil.copy(thumb, os.path.join(work, "thumbnail" + os.path.splitext(thumb)[1]))
    return os.path.join(w, "video.mp4"), [short] if short else [], meta, thumb


def dispatch_3d(it, res, log, extra=()):
    """One GitHub machine cannot render minutes of 3D: render3d.yml splits the frames over up to 20 machines and
    calls `fleet.py finish3d` at the end (join + upload)."""
    ref = os.environ.get("GITHUB_REF_NAME") or "main"
    if it.get("style") == "lab" and not extra:
        extra = ["-f", "style=lab"]
    cmd = ["gh", "workflow", "run", "render3d.yml", "--ref", ref, "-f", f"item={it['id']}", *extra]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError("could not start the 3D render: " + (p.stderr or p.stdout)[:300])
    res.update(status="rendering", dispatched=iso(now()), error=None)
    log("== 3D render started on the render machines (workflow '3D Render'); the video is uploaded when it is done")


def produce(it, c, state):
    cs = state["channels"].setdefault(c["id"], {})
    res = state["items"].setdefault(it["id"], {})
    work = os.path.join(OUT, it["id"])
    os.makedirs(work, exist_ok=True)
    logs = []

    def log(m):
        print(m, flush=True)
        logs.append(m)

    res.update(status="running", run=os.environ.get("GITHUB_RUN_ID"), started=iso(now()), error=None)
    try:
        style0 = it.get("style") or c.get("style")
        if style0 in STYLES_3D and os.environ.get("GITHUB_ACTIONS") and not os.environ.get("STUDIO3D_WORK"):
            dispatch_3d(dict(it, style=style0), res, log)
            return True
        UPLOADER["channel"] = c["id"]
        yt = youtube(c["id"]) if (it.get("upload") or it.get("video_id")) else None
        if style0 == "sims":
            main, shorts, meta, thumb = produce_sims(it, c, work, log)
            suffix = (c.get("title_suffix") or "").strip()
            transcript, info, lang = meta["description"], {}, "en"
        elif style0 in STYLES_3D:
            main, shorts, meta, thumb = produce_any3d(it, c, work, log)
            suffix = (c.get("title_suffix") or "").strip()
            transcript, info, lang = meta["description"], {}, "en"
        else:
            aspect = it.get("aspect", "16:9")
            ref = {"title": it.get("title") or "", "description": "", "tags": []}
            if it.get("video_id") and yt:
                ref = video_meta(yt, it["video_id"])
            log(f"== reference: {ref['title'] or it['id']}")
            audio = repo_file(it.get("audio"))
            if not audio:
                log("== getting audio from the reference video")
                audio = ytdlp(it["ref_url"], work, "audio", log)
            total = render.audio_length(audio, log)
            if total < 1:
                raise RuntimeError("the audio file is empty or broken")
            avatar = repo_file(it.get("speaker")) or repo_file(c.get("avatar"))
            if avatar and (it.get("style") or c.get("style") or "viral") != "documentary":
                avatar = render.cutout(avatar, work, log)                 # transparent avatar, no background box

            log("== 1. speech to text")
            segments, lang = speech.transcribe(audio, total, log, SECRETS.get("GROQ_API_KEY"))
            # voice only: no music-only intro/outro (Content ID claims), and long videos lose ~2.5 min of whole paragraphs
            cut = it.get("cut_seconds", c.get("cut_seconds", 150))
            keep = speech.plan_cuts(segments, total, cut_middle=float(cut or 0), log=log)
            if keep != [(0.0, total)]:
                audio = render.cut_audio(audio, keep, os.path.join(work, "voice_edit.m4a"), log)
                segments = speech.shift_segments(segments, keep)
                total = render.audio_length(audio, log)
            transcript = " ".join(s["text"] for s in segments)

            log("== 2. new title, description, tags, hashtags (AI)")
            meta = ai.metadata(ref, transcript, segments, total, lang, SECRETS, log)
            if it.get("title"):
                meta["title"] = it["title"]
            suffix = (c.get("title_suffix") or c.get("speaker") or "").strip()
            if suffix and suffix.lower() not in meta["title"].lower():      # "... | Walter Riso"
                meta["title"] = f"{meta['title'][:100 - len(suffix) - 3].rstrip(' |-')} | {suffix}"
            log(f"  title: {meta['title']}")
            log(f"  thumbnail text: {meta['thumbnail_text']}")

            mode = it.get("background") or "pexels"
            px = broll.Pexels(SECRETS["PEXELS_API_KEY"], os.path.join(work, "clips"), log) if SECRETS.get("PEXELS_API_KEY") else None
            if mode == "pexels" and not px:
                log("  no PEXELS_API_KEY secret -> plain dark background (add the free key in Settings)")
            topic_q = meta.get("thumb_query") or "cinematic nature"
            scenes = speech.scenes_from(segments, total)
            # never the reference channel's thumbnail in our video (it is their artwork -> copyright claims)
            still = render._blank(work, 1920, 1080)
            if mode == "video" and it.get("ref_url"):
                try:
                    bgv = ytdlp(it["ref_url"], work, "video", log)
                    for sc in scenes:
                        sc.update(clip=bgv, clip_dur=total * 10, offset=sc["start"])
                except Exception as e:                   # noqa: BLE001
                    log(f"  reference video blocked ({str(e)[:120]}) - using Pexels/thumbnail")
                    mode = "pexels"
            style = it.get("style") or c.get("style") or "viral"
            # look: documentary -> "dossier" (prints on a desk, new) or "classic" (full-screen photos);
            #       viral/motivational -> "viral" (push-in, punch on every cut, cinematic grade) or "classic"
            look = it.get("look") or c.get("look") or ("dossier" if style == "documentary" else "viral")
            if look == "classic":
                look = None
            elif style == "documentary" and look != "dossier":
                look = "dossier"
            elif style != "documentary":
                look = "viral"
            documentary.PRINTS = look == "dossier"
            music = repo_file(c.get("music"))                # channel music (any style), ducked under the voice
            mvol = 0.06
            if music and render.has_background(audio, total):
                log("  the narration already has background music/sound -> no extra music added")
                music = None
            elif music:
                mvol = render.music_volume(audio, music)
                log(f"  background music volume {mvol:.3f} (about 24 dB under the voice)")
            portrait, credits = None, []
            queries, per, info = None, None, {}
            if style == "documentary":
                avatar = None                                  # documentaries: subtitles only, no avatar
                log(f"== 3. documentary: real archive photos & film for {len(scenes)} sentences")
                info = ai.documentary_info(transcript, it.get("subject") or c.get("subject") or "", SECRETS, log)
                log(f"  subject: {info.get('subject')} ({info.get('subject_type')}, {info.get('years', '')}); "
                    f"other people: {', '.join(info.get('people', [])[:6]) or '-'}")
                per = ai.documentary_scenes(scenes, info, SECRETS, log)
                os.environ["FLEET_WORK"] = work
                scenes, credits, portrait = documentary.plan(scenes, info, per, px, aspect, log,
                                                             report=os.path.join(work, "clip_matches.txt"))
            elif mode == "pexels" and px:
                log(f"== 3. stock clips for {len(scenes)} scenes (Pexels)")
                queries, english = ai.scene_queries(scenes, meta["title"], SECRETS, log)
                if not english:
                    px.locale = LOCALES.get(lang)
                broll.plan(scenes, queries, topic_q, px, aspect, log, report=os.path.join(work, "clip_matches.txt"))

            broll.fill_gaps(scenes, log)                       # no empty/black scene anywhere in the video
            sfx, seed = None, sum(map(ord, it["id"])) % 997 + 1
            if look == "dossier":
                log("== 3b. dossier desk: prints, labels, date cards, camera path, sound effects")
                events = dossier.prepare(scenes, per, info, aspect, seed, log)
                sfx = dossier.sfx_track(events, total, os.path.join(work, "sfx.wav"), render.mean_db(audio, 0, 600), log)
            log(f"== 4. video {aspect} ({look or 'classic'} look) with subtitles{' + avatar' if avatar else ''}"
                f"{' + music' if music else ''}{' + sound effects' if sfx else ''} ({total / 60:.1f} min)")
            main = broll.compose(work, scenes, segments, audio, os.path.join(work, "video.mp4"), aspect, still, avatar,
                                 log=log, px=px, music=music, music_vol=mvol, look=look, sfx=sfx, desk_seed=seed)
            if credits:
                meta["description"] += "\n\n" + documentary.credits_text(credits)

            log("== 5. thumbnail")
            thumb = repo_file(it.get("thumb"))
            if thumb:
                thumb = shutil.copy(thumb, os.path.join(work, "thumbnail" + os.path.splitext(thumb)[1]))
            else:
                photo = None
                if portrait:                                   # documentary: best real portrait of the subject
                    tmp = {"image": portrait}
                    photo = tmp["image_file"] if broll._fetch_image(tmp, os.path.join(work, "x")) else None
                if not photo and px:
                    photo = px.photo(topic_q)
                if style != "documentary":                 # reference style: avatar left, hook sentence right, name
                    thumb = render.thumbnail_v2(work, meta["thumbnail_text"], avatar, (c.get("speaker") or "").strip() or None,
                                                log=log, seed=it["id"])
                else:                                      # documentary: 2-3 big words + the person + story background
                    words = (meta.get("thumb_words") or " ".join((info.get("subject") or meta["title"]).split()[-2:]))
                    bgp = px.photo(meta.get("thumb_scene") or info.get("topic_stock") or "dark dramatic sky") if px else None
                    if not bgp:                            # no stock photo -> the biggest archive photo of the film itself
                        best = 0
                        for f in glob.glob(os.path.join(work, "photos", "*.img")):
                            try:
                                with Image.open(f) as im:
                                    if im.width > im.height and im.width > best:
                                        bgp, best = f, im.width
                            except Exception:              # noqa: BLE001
                                pass
                    log(f"  thumbnail words: {words}")
                    thumb = render.thumbnail_doc(work, words, photo if portrait else None, bgp, log=log, seed=it["id"])

            shorts = []
            if it.get("shorts"):
                log("== 6. vertical Shorts")
                # search words per sentence: viral = the clip queries, documentary = the stock words of each sentence
                sq = queries or ([[x for x in (q.get("stock"), q.get("archive")) if x] for q in per] if per else None)
                for n, (a, b) in enumerate(broll.pick_short_windows(segments, total)):
                    idx = [k for k, sc in enumerate(scenes) if sc["end"] > a and sc["start"] < b]
                    sscenes = [dict(scenes[k]) for k in idx]
                    if style == "documentary":            # the same real archive photos/films as the long video
                        log(f"  short {n + 1}: the long video's archive pictures for {len(sscenes)} sentences")
                    elif px and sq:                       # viral: own VERTICAL HD videos matching each sentence
                        log(f"  short {n + 1}: vertical HD videos for {len(sscenes)} sentences")
                        plan_s = [dict(sc, clip=None, image=None, pexels=None) for sc in sscenes]
                        broll.plan(plan_s, [sq[k] for k in idx], topic_q, px, "9:16", log)
                        # Pexels search limit used up -> keep the long video's clip for that sentence
                        sscenes = [p if (p.get("clip") or p.get("image")) else o for p, o in zip(plan_s, sscenes)]
                    broll.fill_gaps(sscenes, log)
                    s_sfx = None
                    if look == "dossier":                 # vertical desk: its own camera path for 1080x1920
                        sper = [per[k] for k in idx] if per else None
                        ev = dossier.prepare(sscenes, sper, info, "9:16", seed + n + 1, log)
                        s_sfx = dossier.sfx_track(ev, total, os.path.join(work, f"sfx_short{n + 1}.wav"),
                                                  render.mean_db(audio, 0, 600), log)
                    shorts.append(broll.compose(work, sscenes, segments, audio, os.path.join(work, f"short_{n + 1}.mp4"),
                                                "9:16", still, None, a, b, log, tag=f"short{n + 1}", px=px,
                                                music=music, music_vol=mvol, look=look, sfx=s_sfx,
                                                desk_seed=seed + n + 1))   # Shorts: no avatar
            shutil.rmtree(os.path.join(work, "clips"), ignore_errors=True)

        if style0 in AUTO_STYLES:
            import seo9
            meta = seo9.ready(meta, style0, log)
        yt_ids = list(res.get("youtube") or [])            # a retry after the daily limit skips what is already up
        done = {y["kind"] for y in yt_ids}
        if it.get("upload"):
            log("== 7. uploading to YouTube")
            desc = ((c.get("credit") or "") + "\n\n" + meta["description"]).strip()
            gap = GAPS.get(it.get("schedule"))
            prev = next((y for y in yt_ids if y["kind"] == "video"), None)
            slot = parse(prev["publish"]) if prev and prev.get("publish") else (next_slot(cs, gap) if gap else None)
            if "video" not in done:
                vid = upload(yt, main, meta["title"], desc, meta["tags"], slot, thumb, log, lang, style0)
                yt_ids.append({"kind": "video", "id": vid, "publish": iso(slot)})
                res["youtube"] = yt_ids
                if slot:
                    cs["last_slot"] = iso(slot)
                    cs["slots"] = [s for s in cs.get("slots", []) if parse(s) > now() - dt.timedelta(days=30)] + [iso(slot)]
            for n, sv in enumerate(shorts):
                kind = f"short {n + 1}"
                if kind in done:
                    continue
                when = slot + dt.timedelta(hours=gap * (n + 1) / 3) if slot else None
                st = (meta["short_titles"][n] if n < len(meta["short_titles"]) else meta["title"]).split(" | ")[0]
                st = re.sub(r"\s*#shorts\b", "", st, flags=re.I)        # it is added once, below
                st = (f"{st[:100 - len(suffix) - 12]} | {suffix}" if suffix else st[:88]) + " #shorts"
                sid = upload(yt, sv, st, meta.get("short_description") or desc, meta["tags"], when, None, log, lang, style0)
                yt_ids.append({"kind": kind, "id": sid, "publish": iso(when)})
                res["youtube"] = yt_ids
        if fb_wanted(it, c):
            log("== 8. Facebook Page: main video, Reels and the week's posts")
            facebook.publish_item(it["id"], c, cs, res, work, meta, transcript, info, lang, main, shorts, thumb,
                                  fb_page, SECRETS, log)
        res.update(status="done", finished=iso(now()), youtube=yt_ids, title=meta["title"])
        for p in (res.get("facebook") or {}).get("posts") or []:
            summary(f"- Facebook {facebook.LABEL[p['kind']]}: {p['status']} {p['at'][:16].replace('T', ' ')} UTC"
                    + (f" - {p['error'][:120]}" if p.get("error") else ""))
        summary(f"### ✅ {meta['title']}\n" + "".join(f"- {y['kind']}: https://youtu.be/{y['id']} "
                                                       f"{'(public ' + y['publish'] + ')' if y['publish'] else '(public now)'}\n" for y in yt_ids))
        for k in ("audio", "thumb", "speaker"):          # inbox files are not needed any more
            rel = it.get(k)
            if rel and rel.replace("\\", "/").startswith("inbox/"):
                base = os.path.join(ROOT, rel)
                for q in [base, *glob.glob(glob.escape(base) + ".part[0-9][0-9][0-9]")]:
                    if os.path.isfile(q):
                        os.remove(q)
        return True
    except Exception as e:                               # noqa: BLE001
        msg = str(e)
        traceback.print_exc()
        quota = "quota" in msg.lower() or "uploadLimitExceeded" in msg
        res.update(status="waiting" if quota else "error", finished=iso(now()), error=msg[:400],
                   retry_at=iso(now() + dt.timedelta(hours=24)) if quota else None)
        summary(f"### ❌ {it.get('title') or it['id']}\n{msg[:400]}")
        return False
    finally:
        res["log"] = logs[-40:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["produce", "autopilot", "import", "test", "plan3d", "finish3d"])
    ap.add_argument("--item")
    ap.add_argument("--channel")
    ap.add_argument("--handle")
    a = ap.parse_args()
    git("config", "user.name", "fleet-studio-bot")
    git("config", "user.email", "fleet-studio-bot@users.noreply.github.com")
    channels = {c["id"]: c for c in rj("channels.json", [])}
    state = rj("state.json", {})
    state.setdefault("channels", {})
    state.setdefault("items", {})

    if a.mode == "test" and os.environ.get("TEST_STYLE") in STYLES_3D:     # 3D sample: rendered by render3d.yml
        res = state["items"].setdefault("test", {})
        dispatch_3d({"id": "test"}, res, print, ["-f", f"style={os.environ['TEST_STYLE']}",
                                                 "-f", f"minutes={os.environ.get('TEST_MINUTES') or '0.6'}"])
        summary("3D sample started: see the '3D Render' workflow run (its Artifacts hold the video).")
        return

    if a.mode in ("plan3d", "finish3d"):
        work3d = os.environ.get("STUDIO3D_WORK") or os.path.join(ROOT, "out3d")
        if a.item == "test":                               # sample: settings from the workflow inputs, no upload
            it = {"id": "test", "channel_id": "test", "style": os.environ.get("TEST_STYLE") or "marble",
                  "minutes": float(os.environ.get("TEST_MINUTES") or 0.6), "res": os.environ.get("RES") or "1080p", "shorts": True, "upload": False,
                  "shorts3d": 1}
            tc = {"id": "test", "name": "test"}
        else:
            it = next((q for q in rj("queue.json", []) if q["id"] == a.item), None)
            if not it:
                raise SystemExit(f"queue item {a.item} not found")
            tc = channels.get(it["channel_id"]) or {"id": it["channel_id"], "name": ""}
        if a.mode == "plan3d":
            _, parts, words = plan_any3d(it, tc, work3d)
            if os.environ.get("GITHUB_OUTPUT"):
                with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
                    f.write("chunks=" + json.dumps(parts) + "\n")
            summary(words)
            return
        os.environ["STUDIO3D_WORK"] = work3d
        if a.item == "test":
            ok = produce(it, tc, state)
            log = state["items"]["test"].get("log", [])
            summary("3D sample video, Short and thumbnail are in this run's Artifacts.\n\n```\n" + "\n".join(log[-25:]) + "\n```")
            sys.exit(0 if ok else 1)
        state = latest_state()
        state.setdefault("channels", {})
        state.setdefault("items", {})
        ok = produce(it, tc, state)
        state = merge_state(state, it["id"], tc["id"])
        wj("state.json", state)
        commit(f"run: {state['items'][it['id']].get('status')} {it['id']}", ["fleet", "inbox"])
        sys.exit(0 if ok else 1)

    if a.mode == "test" and os.environ.get("TEST_STYLE") == "sims":   # 1.5 min simulation sample + 2 Shorts, no upload
        it = {"id": "test", "channel_id": "test", "style": "sims", "minutes": 1.5, "shorts": True, "upload": False}
        tc = dict(channels.get(a.channel) or {"name": "test"}, id="test")
        ok = produce(it, tc, state)
        log = state["items"]["test"].get("log", [])
        summary("Sample video, Shorts and thumbnail are in this run's Artifacts.\n\n```\n" + "\n".join(log[-25:]) + "\n```")
        sys.exit(0 if ok else 1)

    if a.mode == "test":                                  # sample video, no upload: check clip matching quality
        text = a.handle or ("La disciplina es el puente entre tus metas y tus logros. Cada mañana un hombre sale a correr "
                            "por la playa antes del amanecer. Una mujer estudia en la biblioteca con sus libros abiertos. "
                            "Los grandes campeones entrenan en el gimnasio todos los días. Cuando sientas que quieres "
                            "rendirte, mira a tu familia y recuerda por qué empezaste. El éxito es como subir una montaña: "
                            "paso a paso hasta llegar a la cima.")
        doc = os.environ.get("TEST_STYLE") == "documentary"
        if doc and not a.handle:
            text = ("Michael Jackson was born in Gary, Indiana, in 1958. As a child he became the lead singer of the "
                    "Jackson 5 with his brothers. Motown Records signed the group in 1968 in Detroit. "
                    "In 1982 he released Thriller, the best-selling album of all time. "
                    "The music video for Thriller was shown again and again on MTV. "
                    "In 1984 President Ronald Reagan honored him at the White House. His famous moonwalk amazed "
                    "audiences around the world. During the Dangerous World Tour in 1992 he performed for millions of "
                    "fans. He died in Los Angeles in 2009, and the whole world mourned the King of Pop.")
        os.makedirs(os.path.join(ROOT, "inbox"), exist_ok=True)
        voice = os.environ.get("TEST_VOICE") or ("en-US-GuyNeural" if doc else "es-MX-JorgeNeural")
        if doc and voice.startswith("es-") and not a.handle:
            voice = "en-US-GuyNeural"
        subprocess.run([sys.executable, "-m", "edge_tts", "--voice", voice, "--text", text,
                        "--write-media", os.path.join(ROOT, "inbox", "test-audio.mp3")], check=True)
        it = {"id": "test", "channel_id": "test", "audio": "inbox/test-audio.mp3", "aspect": "16:9", "shorts": doc,
              "upload": False, "background": "pexels", "title": "", "style": os.environ.get("TEST_STYLE") or "viral",
              "subject": os.environ.get("TEST_SUBJECT") or ""}
        tc = dict(channels.get(a.channel) or {"name": "test"}, id="test")   # test with a real channel's avatar/name
        ok = produce(it, tc, state)
        log = state["items"]["test"].get("log", [])
        summary("Test video and clip_matches.txt are in this run's Artifacts.\n\n```\n" + "\n".join(log[-25:]) + "\n```")
        sys.exit(0 if ok else 1)

    if a.mode == "import":
        c = channels[a.channel]
        vids = channel_uploads(youtube(c["id"]), a.handle or c.get("reference", ""))
        queue = rj("queue.json", [])
        have = {q.get("video_id") for q in queue}
        added = 0
        for v in reversed(vids):
            if v["id"] in have:
                continue
            queue.append({"id": "i" + v["id"].replace("-", "x").replace("_", "y").lower()[:11] + c["id"][:4],
                          "channel_id": c["id"], "ref_url": v["url"], "video_id": v["id"], "title": v["title"],
                          "aspect": c.get("aspect", "16:9"), "shorts": c.get("shorts", True), "upload": True,
                          "schedule": c.get("schedule", "auto72"), "background": "pexels", "created": iso(now())})
            added += 1
        wj("queue.json", queue)
        state["channels"].setdefault(c["id"], {})["import_msg"] = f"{iso(now())[:16]} imported {added} new of {len(vids)} videos"
        wj("state.json", state)
        commit(f"import {added} videos for {c['name']}", ["fleet"])
        summary(f"Imported **{added}** new videos ({len(vids)} on the reference channel).")
        return

    if a.mode == "autopilot":
        state = fb_maintenance(state)
        if resend_thumbs(state):
            wj("state.json", state)
            commit("thumbnails sent again", ["fleet"])
    queue = rj("queue.json", [])
    if a.mode == "autopilot":
        queue = sims_autoqueue(queue, channels, state)
    if a.mode == "produce":
        todo = [q for q in queue if q["id"] == a.item]
    else:
        todo, per_chan = [], {}
        for q in queue:
            r = state["items"].get(q["id"], {})
            c = channels.get(q["channel_id"])
            if not c or not c.get("autopilot") or r.get("status") in ("done", "error"):
                continue
            if r.get("status") == "rendering" and r.get("dispatched") and parse(r["dispatched"]) > now() - dt.timedelta(hours=72):
                continue
            if r.get("retry_at") and parse(r["retry_at"]) > now():
                continue
            slots = state["channels"].get(c["id"], {}).get("slots", [])
            ahead = sum(1 for s in slots if parse(s) > now()) + per_chan.get(c["id"], 0)
            if ahead < AHEAD:
                todo.append(q)
                per_chan[c["id"]] = per_chan.get(c["id"], 0) + 1
            if len(todo) >= PER_RUN:
                break
    if not todo:
        summary("Nothing to do (queue empty, autopilot off, or enough videos already scheduled).")
        return
    for it in todo:
        c = channels.get(it["channel_id"])
        if not c:
            continue
        if a.mode != "produce" and latest_state()["items"].get(it["id"], {}).get("status") == "done":
            print(f"{it['id']} was already made by another run - skipped")
            continue
        produce(it, c, state)
        state = merge_state(state, it["id"], c["id"])
        wj("state.json", state)
        commit(f"run: {state['items'][it['id']].get('status')} {it['id']}", ["fleet", "inbox"])


def sims_autoqueue(queue, channels, state):
    """Simulation / 3D channels need no reference video: with autopilot on, a new item is queued whenever none is waiting."""
    added = []
    for c in channels.values():
        if c.get("style") not in AUTO_STYLES or not c.get("autopilot"):
            continue
        waiting = [q for q in queue if q["channel_id"] == c["id"]
                   and state["items"].get(q["id"], {}).get("status") not in ("done", "error")]
        if waiting:
            continue
        it = {"id": "s" + os.urandom(6).hex(), "channel_id": c["id"], "style": c["style"], "aspect": c.get("aspect") or "16:9",
              "shorts": c.get("shorts", True), "upload": True, "schedule": c.get("schedule", "auto72"), "created": iso(now())}
        queue.append(it)
        added.append(c["name"])
    if added:
        wj("queue.json", queue)
        commit(f"queue new simulation videos: {', '.join(added)}", ["fleet"])
    return queue


def fb_maintenance(state):
    """Facebook posts that wait (Page not connected yet, Facebook refused, too far ahead) + YouTube link comments."""
    try:
        changed, chans = facebook.maintain(state, fb_page)
    except Exception as e:                               # noqa: BLE001 - never stops the video autopilot
        traceback.print_exc()
        summary(f"Facebook maintenance failed: {str(e)[:300]}")
        return state
    if not changed:
        return state
    s = latest_state()
    for iid in changed:
        s["items"].setdefault(iid, {})["facebook"] = state["items"][iid]["facebook"]
    for cid in chans:
        s["channels"].setdefault(cid, {})["fb_days"] = state["channels"].get(cid, {}).get("fb_days", [])
    wj("state.json", s)
    commit(f"facebook: {len(changed)} item(s) updated", ["fleet"])
    summary(f"Facebook: updated {len(changed)} video(s) (retries / YouTube link comments).")
    return s


def latest_state():
    """state.json as it is NOW on GitHub (other runs may have saved results since this run started)."""
    git("fetch", "-q", "origin", check=False)
    br = git("rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip() or "main"
    try:
        s = json.loads(git("show", f"origin/{br}:fleet/state.json", check=False).stdout)
    except ValueError:
        s = rj("state.json", {})
    s.setdefault("items", {})
    s.setdefault("channels", {})
    return s


def merge_state(mine, item_id, chan_id):
    """Only OUR video's result (and our channel's schedule) go into the newest state - before, the whole old copy
    was written back, results of other runs were lost and a finished video could be made + uploaded twice."""
    s = latest_state()
    s["items"][item_id] = mine["items"].get(item_id, {})
    s["channels"].setdefault(chan_id, {}).update(mine["channels"].get(chan_id, {}))
    return s


if __name__ == "__main__":
    main()
