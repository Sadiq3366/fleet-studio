"""Entry point inside Blender:  blender -b --factory-startup -P run.py -- job.json

job.json: {"category": "marble"|"space", "seed", "seconds", "fps", "res": [W, H], "engine": "CYCLES"|"EEVEE",
           "samples", "opts": {...}, "out": dir, "f0", "f1" (frames to render, 0-based, f1 exclusive or null),
           "info_only": bool, "save_blend": bool}
Writes <out>/info.json (always) and <out>/f_00000.png ... for the frames asked for.
"""
import importlib
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    with open(argv[0], encoding="utf-8") as f:
        job = json.load(f)
    import bpy
    import common
    common.reset()
    sc = common.setup_render(job)
    t0 = time.time()
    cat = importlib.import_module(job["category"])
    scene = cat.build(job)
    sc.frame_end = scene.frames
    out = job["out"]
    os.makedirs(out, exist_ok=True)
    info = dict(scene.info, frames=scene.frames, build_s=round(time.time() - t0, 1))
    with open(os.path.join(out, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f)
    print(f"[studio3d] built {job['category']} in {info['build_s']}s, {scene.frames} frames", flush=True)
    if job.get("save_blend"):
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "scene.blend"))
    if job.get("info_only"):
        return
    f0 = int(job.get("f0") or 0)
    f1 = int(job.get("f1") or scene.frames)
    f1 = min(f1, scene.frames)
    frames = job.get("frame_list") or range(f0, f1)
    for fr in frames:
        path = os.path.join(out, f"f_{fr:05d}.png")
        if os.path.isfile(path) and os.path.getsize(path) > 0:      # resume after a crash
            continue
        t = time.time()
        sc.frame_set(fr + 1)
        scene.update(fr)
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f"[studio3d] frame {fr} {time.time() - t:.2f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:                                    # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
