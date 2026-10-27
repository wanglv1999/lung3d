"""诊断：预测的 18 段有多少体素落在解剖学不允许的肺叶/对侧肺。

用法:
    python diag_region.py --case <含 seg_totalseg + seg_lobes 的病例目录>
"""
import argparse
import json
import os
import sys

import numpy as np

# 必须先 torch 后 nibabel，否则 c10.dll 初始化失败
import torch  # noqa: F401
import nibabel as nib

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

# 每段解剖学允许的肺叶（模型 0-5 标签）
ALLOW = {}
for c in (1, 2, 3):
    ALLOW[c] = {1}       # 右上叶
for c in (4, 5):
    ALLOW[c] = {2}       # 右中叶
for c in range(6, 11):
    ALLOW[c] = {3}       # 右下叶
for c in range(11, 15):
    ALLOW[c] = {4}       # 左上叶
for c in range(15, 19):
    ALLOW[c] = {5}       # 左下叶
SIDE = {1: "R", 2: "R", 3: "R", 4: "L", 5: "L"}


def read(p):
    im = nib.load(p)
    return np.asarray(im.dataobj), im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    case = a.case

    ct, im = read(os.path.join(case, "ct.nii.gz"))
    affine = im.affine
    shape = ct.shape

    lobe_files = {}
    ld = os.path.join(case, "seg_lobes")
    for k in lseg.LOBE_TO_MODEL:
        p = os.path.join(ld, k + ".nii.gz")
        if os.path.exists(p):
            lobe_files[k] = p
    print("肺叶文件:", len(lobe_files), sorted(os.path.basename(v) for v in lobe_files.values()))
    lobe = lseg.make_lobe_label(lobe_files, shape, log=print)

    masks = {}
    fname = {"airway": "lung_airways", "artery": "lung_arteries", "vein": "lung_veins"}
    for k in ("airway", "artery", "vein"):
        p = os.path.join(case, "seg_totalseg", fname[k] + ".nii.gz")
        v, _ = read(p)
        masks[k] = v > 0
        print("  %-7s %d 体素" % (k, int(masks[k].sum())))

    lung = (lobe > 0)
    print("肺叶并集:", int(lung.sum()), "体素")

    arrays = dict(lung=lung, lobe=lobe, **masks)
    pred, meta = lseg.predict(arrays, affine, log=print)
    print("present:", meta["present"])
    print("missing:", meta["missing"])

    vox = float(abs(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000.0
    rows = []
    for c in range(1, 19):
        m = (pred == c)
        n = int(m.sum())
        if n == 0:
            continue
        lm = lobe[m]
        allow = np.isin(lm, list(ALLOW[c]))
        wrong = int((~allow).sum())
        # 落错的肺叶分布
        u, ct2 = np.unique(lm, return_counts=True)
        dist = {int(x): int(y) for x, y in zip(u, ct2)}
        # 对侧体素数
        opp = 0
        for l, k in dist.items():
            if l > 0 and SIDE.get(l) != SIDE.get(ALLOW[c].copy().pop()):
                opp += k
        # 连通域（>=1000 体素的大块）
        from scipy import ndimage as ndi
        lab, nl = ndi.label(m)
        sizes = np.bincount(lab.ravel())[1:]
        big = int((sizes >= 1000).sum())
        rows.append(dict(
            seg=c, key=lseg.SEG_KEYS[c], name=lseg.SEG_CN[c],
            vox=n, cm3=round(n * vox, 1),
            wrong_vox=wrong, wrong_pct=round(100.0 * wrong / n, 1),
            opp_vox=opp, opp_pct=round(100.0 * opp / n, 1),
            n_cc=int(nl), big_cc=big, lobe_dist=dist,
        ))

    hdr = "%-5s %-7s %8s %8s %9s %9s %6s %6s" % (
        "seg", "key", "cm3", "错误", "错误%", "对侧%", "连通域", "大块")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print("%-5d %-7s %8.1f %8d %8.1f%% %8.1f%% %6d %6d" % (
            r["seg"], r["key"], r["cm3"], r["wrong_vox"],
            r["wrong_pct"], r["opp_pct"], r["n_cc"], r["big_cc"]))

    tot = sum(r["vox"] for r in rows)
    wr = sum(r["wrong_vox"] for r in rows)
    op = sum(r["opp_vox"] for r in rows)
    multi = [r["key"] for r in rows if r["big_cc"] > 1]
    print("\n总体：%d 体素 / 错叶 %.1f%% / 对侧 %.1f%%" % (tot, 100.0 * wr / tot, 100.0 * op / tot))
    print("出现 >2 个大块的段:", multi if multi else "无")

    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(case=case, rows=rows, meta=meta), f,
                      ensure_ascii=False, indent=2)
        print("已写", a.out)


if __name__ == "__main__":
    main()
