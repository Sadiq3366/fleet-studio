"""The idea list (fleet/ideas.csv) and its memory: an idea is used in ONE video and never again.

  python ideas.py            how many ideas are built, used and left
A scene may only be built for an idea that is marked "keep". take() refuses used ideas, repeats and rejects.
"""
import csv
import datetime as dt
import os

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fleet", "ideas.csv")


def load(path=FILE):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def save(rows, path=FILE):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(next(iter(rows.values()))))
        w.writeheader()
        w.writerows(rows[i] for i in sorted(rows))
    os.replace(tmp, path)


def why_not(row):
    if row["decision"] != "keep":
        return f"{row['decision']}: {row['reason']}"
    if row["status"] == "used":
        return f"already used in {row['used_in_video']}"
    return ""


def free(rows, built):
    """ids that have code and were never used"""
    return [i for i in sorted(built) if i in rows and not why_not(rows[i])]


def take(ids, video, path=FILE):
    """mark ideas as used in this video; refuses everything that would be a repeat"""
    rows = load(path)
    if len(set(ids)) != len(ids):
        raise ValueError("the same idea twice in one video")
    for i in ids:
        if why_not(rows[i]):
            raise ValueError(f"idea {i} cannot be used: {why_not(rows[i])}")
    for i in ids:
        rows[i].update(status="used", used_in_video=video, used_date=dt.date.today().isoformat())
    save(rows, path)


def order(ids, rows, first=None):
    """never the same physics type twice in a row -> new order, or None when that is impossible"""
    left, out = list(ids), []
    if first is not None:
        left.remove(first)
        out.append(first)
    while left:
        count = {}
        for i in left:
            count.setdefault(rows[i]["physics_type"], []).append(i)
        last = rows[out[-1]]["physics_type"] if out else None
        ok = [t for t in count if t != last]
        if not ok:
            return None
        i = count[max(ok, key=lambda t: len(count[t]))][0]
        left.remove(i)
        out.append(i)
    return out


if __name__ == "__main__":
    import lab
    R = load()
    k = [r for r in R.values() if r["decision"] == "keep"]
    print(f"{len(k)} ideas to use, {len(lab.SCENES)} have code, {sum(r['status'] == 'used' for r in k)} used, {len(free(R, lab.SCENES))} ready")
