"""对比肺段网格的不同平滑参数：面数 / 锯齿程度 / 体积 / 文件大小。

锯齿程度用"相邻面二面角"衡量：共面处接近 0°，台阶处会很大。
平滑曲面 p90 应该在个位数度，台阶状网格 p90 常在 15° 以上。

用法:
    python diag_smooth.py                 # 全 18 段
    python diag_smooth.py --segs 4,11     # 只比几段
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

# 必须先 torch 后 nibabel
import torch  # noqa: F401
import nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402
import lung3d_mesh_vtk as mv  # noqa: E402
import trimesh  # noqa: E402

CASE = r"E:\lung3d_publish\out_20261025_175236\case_001_14090000"
CACHE = r"E:\lung3D\03_模型\评估\segvol_14090000.nii.gz"


def load_vol():
    """预测或读缓存，返回 ((x,y,z) uint8 标签体, affine)。"""
    if os.path.exists(CACHE):
        im = nib.load(CACHE)
        print("读缓存标签体:", CACHE)
        return np.asarray(im.dataobj).astype(np.uint8), im.affine

    ct = nib.load(os.path.join(CASE, "ct.nii.gz"))
    shape = ct.shape
    lobe_files = {}
    ld = os.path.join(CASE, "seg_lobes")
    for k in lseg.LOBE_TO_MODEL:
        p = os.path.join(ld, k + ".nii.gz")
        if os.path.exists(p):
            lobe_files[k] = p
    lobe = lseg.make_lobe_label(lobe_files, shape, log=print)
    masks = {}
    for k, f in (("airway", "lung_airways"), ("artery", "lung_arteries"),
                 ("vein", "lung_veins")):
        masks[k] = np.asarray(nib.load(os.path.join(
            CASE, "seg_totalseg", f + ".nii.gz")).dataobj) > 0
    pred, meta = lseg.predict(dict(lung=(lobe > 0), lobe=lobe, **masks),
                              ct.affine, log=print)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    nib.save(nib.Nifti1Image(pred, ct.affine), CACHE)
    print("已缓存标签体:", CACHE, "present", len(meta["present"]))
    return pred, ct.affine


def metrics(mesh, vox_cm3):
    ang = np.degrees(np.abs(mesh.face_adjacency_angles))
    e = mesh.edges_unique_length
    return {
        "faces": len(mesh.faces),
        "verts": len(mesh.vertices),
        "ang_mean": round(float(ang.mean()), 2),
        "ang_p90": round(float(np.percentile(ang, 90)), 2),
        "ang_p99": round(float(np.percentile(ang, 99)), 2),
        "edge_med": round(float(np.median(e)), 2),
        "edge_p99": round(float(np.percentile(e, 99)), 2),
        "vol_mesh": round(abs(float(mesh.volume)) / 1000.0, 1),
        "vol_vox": round(vox_cm3, 1),
        "vol_ratio": round(abs(float(mesh.volume)) / 1000.0 / max(vox_cm3, 1e-6), 4),
        "kb": round(mesh_bytes(mesh) / 1024.0, 1),
    }


def mesh_bytes(mesh, include_normals=True):
    fd, p = tempfile.mkstemp(suffix=".glb")
    os.close(fd)
    try:
        mesh.export(p, include_normals=include_normals)
        return os.path.getsize(p)
    finally:
        try:
            os.remove(p)
        except OSError:
            pass


def grow(mesh, offset):
    v = np.asarray(mesh.vertices) + np.asarray(mesh.vertex_normals) * float(offset)
    return trimesh.Trimesh(v, np.asarray(mesh.faces), process=False)


VARIANTS = [
    # 名称, smooth, passband, budget, post_it, post_pb, offset
    ("P_3500_30",  6, 0.10, 3500, 30, 0.09, 0.5),
    ("Q_3000_30",  6, 0.10, 3000, 30, 0.09, 0.5),
    ("R_2500_35",  6, 0.10, 2500, 35, 0.09, 0.5),
    ("S_2000_35",  6, 0.10, 2000, 35, 0.10, 0.5),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segs", default="", help="逗号分隔，留空=1..18")
    a = ap.parse_args()
    want = ([int(x) for x in a.segs.split(",")] if a.segs
            else list(range(1, 19)))

    vol, affine = load_vol()
    vox = float(abs(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000.0

    old_pb = os.environ.get(mv.ENV_PASSBAND)
    old_fb = os.environ.get(mv.ENV_FACE_BUDGET)
    results = {}
    try:
        for name, sm, pb, budget, post, postpb, off in VARIANTS:
            # 面数预算靠 env 传给 mask_to_trimesh 的 face_budget()
            os.environ[mv.ENV_FACE_BUDGET] = "segment:%d" % int(budget)
            os.environ[mv.ENV_PASSBAND] = str(float(pb))
            rows, tot = [], dict(faces=0, kb=0.0, vol=0.0)
            for c in range(1, 19):
                if c not in want:
                    continue
                m = (vol == c)
                # 只留最大连通域，与 mesh_segments 的行为保持一致
                lab, nl = ndi.label(m)
                if nl > 1:
                    sizes = np.bincount(lab.ravel())[1:]
                    m = (lab == (int(np.argmax(sizes)) + 1))
                nvox = int(m.sum())
                if nvox < 200:
                    continue
                mesh = mv.mask_to_trimesh(m, affine, ds_factor=1, smooth=sm,
                                          key="segment", role="segment",
                                          post_smooth=post, post_passband=postpb)
                if mesh is None:
                    continue
                if off:
                    mesh = grow(mesh, off)
                r = metrics(mesh, nvox * vox)
                r.update(seg=c, key=lseg.SEG_KEYS[c])
                rows.append(r)
                tot["faces"] += r["faces"]
                tot["kb"] += r["kb"]
                tot["vol"] += r["vol_mesh"]
            results[name] = dict(params=dict(smooth=sm, passband=pb, budget=budget,
                                             post=post, post_pb=postpb, offset=off),
                                 rows=rows, total=tot)
            print("\n=== %s  smooth=%d pb=%.2f budget=%d post=%d/%.2f ===" % (
                name, sm, pb, budget, post, postpb))
            for r in rows:
                print("  %-6s %5d面 二面角 均%5.2f° p90 %5.2f° p99 %6.2f°  "
                      "边长中位%4.2f 体积%6.1f(比%.3f) %6.1fKB" % (
                          r["key"], r["faces"], r["ang_mean"], r["ang_p90"],
                          r["ang_p99"], r["edge_med"], r["vol_mesh"],
                          r["vol_ratio"], r["kb"]))
            ar = np.mean([r["ang_p90"] for r in rows])
            print("  合计 %d 面 / %.2f MB / 平均体积比 %.3f / p90 均值 %.2f°"
                  % (tot["faces"], tot["kb"] / 1024.0,
                     np.mean([r["vol_ratio"] for r in rows]), ar))
    finally:
        if old_pb is None:
            os.environ.pop(mv.ENV_PASSBAND, None)
        else:
            os.environ[mv.ENV_PASSBAND] = old_pb
        if old_fb is None:
            os.environ.pop(mv.ENV_FACE_BUDGET, None)
        else:
            os.environ[mv.ENV_FACE_BUDGET] = old_fb

    out = r"E:\lung3D\03_模型\评估\平滑参数对比.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n已写", out)


if __name__ == "__main__":
    main()
