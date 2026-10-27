"""对比旧（无 NORMAL）与新（含 NORMAL + 减面后平滑）肺段 GLB 的渲染效果。"""
import os
import sys

import trimesh

sys.path.insert(0, r"E:\lung3D\07_肺段训练\脚本")
from render_smooth_compare import render  # noqa: E402

OLD = r"E:\lung3d_publish\out_segfix\case_001_ct.nii.gz\upload\segments\seg%02d.glb"
NEW = r"E:\lung3d_publish\out_smooth\case_001_ct.nii.gz\upload\segments\seg%02d.glb"
OUT = r"E:\lung3D\03_模型\评估\渲染"


def load(p):
    m = trimesh.load(p, process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate([g for g in m.geometry.values()])
    return m


def main():
    seg = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.makedirs(OUT, exist_ok=True)
    cells = []
    for tag, path, flat in (("旧_flat", OLD, True), ("旧_phong", OLD, False),
                            ("新_phong", NEW, False)):
        m = load(path % seg)
        p = os.path.join(OUT, "glb%02d_%s.png" % (seg, tag))
        render(m, p, flat=flat, size=(720, 720), zoom=1.9)
        cells.append((tag, p))
        print(" ", tag, "%d 面" % len(m.faces), "->", os.path.basename(p))

    from PIL import Image, ImageDraw, ImageFont
    ims = [Image.open(p) for _, p in cells]
    w, h = ims[0].size
    sheet = Image.new("RGB", (w * 3, h), "white")
    for i, im in enumerate(ims):
        sheet.paste(im, (i * w, 0))
    d = ImageDraw.Draw(sheet)
    font = None
    for f in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc"):
        if os.path.exists(f):
            font = ImageFont.truetype(f, 24)
            break
    for i, (tag, _) in enumerate(cells):
        d.text((i * w + 14, 10), tag, fill=(20, 20, 20), font=font)
    out = os.path.join(OUT, "新旧对比_seg%02d.png" % seg)
    sheet.save(out)
    print("拼图:", out)


if __name__ == "__main__":
    main()
