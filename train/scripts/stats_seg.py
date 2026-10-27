"""段指标统计（快）：体积 / 每叶分布 / 跨叶率 / 连通域。

段×肺叶的联合直方图用 code = seg*8 + lobe 一次算完（bincount），
连通域只在各段包围盒内做，避免对全分辨率数组反复 label。

用法:
    python stats_seg.py <vol1.nii.gz> [vol2.nii.gz ...]
"""
import os
import sys

import numpy as np

import torch  # noqa: F401
import nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

CASE = r"E:\lung3d_publish\out_20261025_175236\case_001_14090000"

ALLOW = {}
for c in (1, 2, 3):
    ALLOW[c] = 1
for c in (4, 5):
    ALLOW[c] = 2
for c in range(6, 11):
    ALLOW[c] = 3
for c in range(11, 15):
    ALLOW[c] = 4
for c in range(15, 19):
    ALLOW[c] = 5
OPP = {1: (4, 5), 2: (4, 5), 3: (4, 5), 4: (1, 2, 3), 5: (1, 2, 3)}


def load_lobe(shape):
    lf = {}
    for k in lseg.LOBE_TO_MODEL:
        p = os.path.join(CASE, "seg_lobes", k + ".nii.gz")
        if os.path.exists(p):
            lf[k] = p
    return lseg.make_lobe_label(lf, shape)


def measure(vol, lobe, vox):
    # 段×肺叶联合直方图
    code = (vol.astype(np.int32) * 8 + lobe.astype(np.int32)).ravel()
    hist = np.bincount(code, minlength=19 * 8).reshape(19, 8)
    out = {}
    for c in range(1, 19):
        n = int(hist[c].sum())
        if not n:
            continue
        wrong = n - int(hist[c, ALLOW[c]])
        opp = int(hist[c, list(OPP[ALLOW[c]])].sum())
        m = vol == c
        pos = np.argwhere(m)
        lo, hi = pos.min(0), pos.max(0) + 1
        sub = m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        lab, nl = ndi.label(sub)
        sz = np.bincount(lab.ravel())[1:]
        out[c] = dict(vox=n, cm3=n * vox, wrong=100.0 * wrong / n,
                      opp=100.0 * opp / n,
                      big=int((sz >= 800).sum()), ncc=int(nl))
    return out


def main():
    paths = sys.argv[1:]
    if not paths:
        print("用法: python stats_seg.py <vol.nii.gz> [more...]")
        return
    im0 = nib.load(paths[0])
    lobe = load_lobe(im0.shape)
    vox = float(abs(np.linalg.det(np.asarray(im0.affine)[:3, :3]))) / 1000.0

    res = []
    for p in paths:
        v = np.asarray(nib.load(p).dataobj).astype(np.uint8)
        res.append(measure(v, lobe, vox))
        nz = int((v > 0).sum())
        tw = sum(r["wrong"] * r["vox"] for r in res[-1].values())
        print("%s  非零 %d 体素 / %.1f cm3 / 加权跨叶 %.1f%%"
              % (os.path.basename(p), nz, nz * vox, tw / nz))

    hdr = "%-7s" % "seg"
    for p in paths:
        hdr += " %9s %6s %6s %5s" % ("cm3", "跨叶%", "对侧%", "块")
    print("\n" + hdr)
    for c in range(1, 19):
        line = "%-7s" % lseg.SEG_KEYS[c]
        for r in res:
            d = r.get(c)
            if not d:
                line += " %9s %6s %6s %5s" % ("-", "-", "-", "-")
            else:
                line += " %9.1f %6.1f %6.1f %5d" % (d["cm3"], d["wrong"], d["opp"],
                                                    d["big"])
        if len(res) == 2 and c in res[0] and c in res[1]:
            d = 100.0 * (res[1][c]["vox"] - res[0][c]["vox"]) / res[0][c]["vox"]
            line += "  %+6.1f%%" % d
        print(line)


if __name__ == "__main__":
    main()
