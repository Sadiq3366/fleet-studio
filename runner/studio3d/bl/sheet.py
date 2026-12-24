"""Quick look at many scenes in one Blender: sheet.py -- list.json   [{scene, sim, frame, out}]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy  # noqa: E402
import common  # noqa: E402
import lab  # noqa: E402

for q in json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8")):
    common.reset()
    lab.CACHE.clear()
    job = dict(category="lab", scene=q["scene"], sim=q["sim"], fps=30, res=[480, 270], engine="EEVEE", samples=8, motion_blur=False, look="AgX - Medium High Contrast")
    sc = common.setup_render(job)
    s = lab.build(job)
    s.update(min(q["frame"], s.frames - 1))
    sc.render.filepath = os.path.abspath(q["out"])
    bpy.ops.render.render(write_still=True)
