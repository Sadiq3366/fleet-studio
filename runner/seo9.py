"""Search texts: the last step before every 2D, 3D and space upload. One place for the rules, the same for all videos:
main search words in the title, the first lines, the tags and the file name; about 4 lines of text; true words only;
clean chapter times; few hashtags; the right category. Nothing here may stop an upload."""
import re

CATEGORY = {"space": "27", "sims": "24", "lab": "24", "marble": "24", "arena": "24"}     # 27 = Education, 24 = Entertainment
SMALL = {"a", "an", "the", "of", "and", "to", "in", "vs", "video", "with", "for", "from", "3d", "2d", "4k"}
STAMP = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d\d) +\S", re.M)


def words(t):
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", t.lower())} - SMALL


def times(desc):
    return [int(h or 0) * 3600 + int(m) * 60 + int(s) for h, m, s in STAMP.findall(desc)]


def file_name(title):
    """earth-vs-the-biggest-stars.mp4: YouTube shows this name in Studio"""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:90] or "video"


def hashtags(desc, most=12):
    """every hashtag once, and not too many"""
    seen = set()

    def keep(m):
        t = m.group(0).lower()
        if t in seen or len(seen) >= most:
            return ""
        seen.add(t)
        return m.group(0)
    return re.sub(r"[ \t]+$", "", re.sub(r"(?<!\S)#[^\W_]\w*", keep, desc), flags=re.M)


def good_times(desc):
    """YouTube shows chapters only if the first time is 0:00, there are 3 or more, and each is 10 s or longer"""
    t = times(desc)
    return len(t) >= 3 and t[0] == 0 and all(b - a >= 10 for a, b in zip(t, t[1:]))


def ready(meta, style, log=print):
    """-> the same texts, complete. Says in the log what was checked"""
    try:
        m = dict(meta)
        tags = [t for t in m.get("tags") or [] if t]
        desc = m.get("description") or ""
        key = next((t for t in tags if len(t.split()) > 1), tags[0] if tags else "")      # the main search words
        top = "\n".join(desc.split("\n")[:3])
        if key and key.lower() not in top.lower():
            a, _, b = desc.partition("\n")
            say = {"sims": "a 2D physics simulation video", "lab": "a satisfying 3D animation"}.get(style, "a 3D animation video")
            desc = f"{a}\n{key[0].upper() + key[1:]}: {say}, made with real physics.\n{b}".replace("3d ", "3D ").replace("2d ", "2D ")
        desc = hashtags(desc)
        m["description"] = desc
        if not m.get("short_description"):                   # the times of the long video are wrong under a Short
            hot = re.findall(r"(?<!\S)#\w+", desc)[:5]
            m["short_description"] = desc.split("\n")[0] + "\n\n" + " ".join(["#shorts"] + [h for h in hot if h.lower() != "#shorts"])
        title = m.get("title", "")
        every = set().union(*[words(t) for t in tags]) if tags else set()
        ok = {"title says the topic": bool(words(title) & every), "title 100 letters or less": len(title) <= 100, "main words in the first lines": key.lower() in "\n".join(desc.split("\n")[:3]).lower(),
              "description": len(desc) >= 250, "tags": 8 <= len(tags) and sum(len(t) + 3 for t in tags) <= 500, "hashtags": 3 <= len(re.findall(r"(?<!\S)#[^\W_]\w*", desc)) <= 12,
              "chapter times": good_times(desc), "thumbnail text": bool(m.get("thumbnail_text")) or style == "space", "category": style in CATEGORY}
        log(f"  SEO check: {sum(ok.values())} of {len(ok)} good, main search words: {key}" + "".join(f"; look at: {k}" for k, v in ok.items() if not v))
        m["seo"] = ok
        return m
    except Exception as e:                                   # noqa: BLE001
        log(f"  SEO check skipped: {e!r}"[:200])
        return meta
