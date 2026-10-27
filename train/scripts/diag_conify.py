"""验证段界锥形化：体积 / 跨叶率 / 连通域 / 相邻段咬合程度。

用法:
    python diag_conify.py [--save]
"""
import argparse
import json
import os
import sys

import numpy as np

import torch  # noqa: F401
import nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

VOL = r"E:\lung3D\03_模型\评估\segvol_14090000.nii.gz"
OUT = r"E:\lung3D\03_模型\评估\segvol_14090000_conify.nii.gz"
CASE = r"E:\lung3d_publish\out_20261025_175236\case_001_14090000"

ALLOW = {}
for c in (1, 2, 3):
    ALLOW[c] = {1}
for c in (4, 5):
    ALLOW[c] = {2}
for c in range(6, 11):
    ALLOW[c] = {3}
for c in range(11, 15):
    ALLOW[c] = {4}
for c in range(15, 19):
    ALLOW[c] = {5}


def load_lobe(shape):
    lf = {}
    ld = os.path.join(CASE, "seg_lobes")
    for k in lseg.LOBE_TO_MODEL:
        p = os.path.join(ld, k + ".nii.gz")
        if os.path.exists(p):
            lf[k] = p
    return lseg.make_lobe_label(lf, shape)


def stats(vol, lobe, vox, tag):
    print("\n=== %s ===" % tag)
    print("%-6s %9s %8s %8s %7s %6s" % ("seg", "cm3", "跨叶%", "对侧%", "连通域", "大块"))
    tot = wrong = opp = 0
    rows = []
    for c in range(1, 19):
        m = vol == c
        n = int(m.sum())
        if not n:
            continue
        lm = lobe[m]
        allow = np.isin(lm, list(ALLOW[c]))
        w = int((~allow).sum())
        opp_lobes = {1, 2, 3} if ALLOW[c] == {1} or ALLOW[c] == {2} \
            or ALLOW[c] == {3} else {4, 5}
        o = int(np.isin(lm, list(opp_lobes)).sum())
        lab, nl = ndi.label(m)
        sz = np.bincount(lab.ravel())[1:]
        big = int((sz >= 1000).sum())
        rows.append((c, n * vox, 100.0 * w / n, 100.0 * o / n, nl, big))
        tot += n
        wrong += w
        opp += o
        print("%-6s %9.1f %8.1f %8.1f %7d %6d"
              % (lseg.SEG_KEYS[c], n * vox, 100.0 * w / n, 100.0 * o / n, nl, big))
    print("合计 %.1f cm3 / 跨叶 %.1f%% / 对侧 %.1f%%" % (tot * vox, 100.0 * wrong / tot,
                                                    100.0 * opp / tot))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    im = nib.load(VOL)
    vol = np.asarray(im.dataobj).astype(np.uint8)
    aff = im.affine
    vox = float(abs(np.linalg.det(np.asarray(aff)[:3, :3]))) / 1000.0
    sp = np.sqrt((np.asarray(aff)[:3, :3] ** 2).sum(0))[::-1]  # (z,y,x)

    lobe = load_lobe(vol.shape)

    # 缓存是 (x,y,z)，_conify 要 (z,y,x)
    zxy = np.transpose(vol, (2, 1, 0))
    new_zxy = lseg._conify(zxy, sp, log=lambda s: print(s))
    new = np.transpose(new_zxy, (2, 1, 0))
    print("锥形化完成，非零体素 %d → %d" % (int((vol > 0).sum()), int((new > 0).sum())))

    r0 = stats(vol, lobe, vox, "锥形化前")
    r1 = stats(new, lobe, vox, "锥形化后")

    print("\n=== 每段体积变化 ===")
    print("%-7s %9s %9s %7s" % ("seg", "前", "后", "变化%"))
    for x, y in zip(r0, r1):
        d = 100.0 * (y[1] - x[1]) / max(x[1], 1e-6)
        flag = "  <<<" if abs(d) > 25 else ""
        print("%-7s %9.1f %9.1f %+7.1f%s" % (lseg.SEG_KEYS[x[0]], x[1], y[1], d, flag))

    if a.save:
        nib.save(nib.Nifti1Image(new, aff), OUT)
        print("\n已保存", OUT)


if __name__ == "__main__":
    main()
