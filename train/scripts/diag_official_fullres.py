"""决定性问题：官方数据在「原始分辨率 -> 裁剪 -> 128^3 -> 回投」整条路径上是否正常。

测试病例/ 是官方 LBAN 的完整分辨率病例（512x512x315, 0.822mm），
lobe.nii.gz 直接就是模型用的 1-5 标签，无需换算。
它没有金标准肺段，所以只统计跨叶率；跨叶率若接近 0 说明路径没问题。
"""
import os
import sys

import numpy as np

import torch  # noqa: F401
import nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

D = r"E:\lung3D\07_肺段训练\测试病例"
ALLOW = {1: {1}, 2: {1}, 3: {1}, 4: {2}, 5: {2}}
for c in range(6, 11):
    ALLOW[c] = {3}
for c in range(11, 15):
    ALLOW[c] = {4}
for c in range(15, 19):
    ALLOW[c] = {5}


def cross(pred, lobe):
    bad = tot = 0
    for c in range(1, 19):
        m = pred == c
        n = int(m.sum())
        if n == 0:
            continue
        bad += int((~np.isin(lobe[m], list(ALLOW[c]))).sum())
        tot += n
    return 100.0 * bad / max(tot, 1), tot


def main():
    lobe = np.asarray(nib.load(os.path.join(D, "lobe.nii.gz")).dataobj).astype(np.uint8)
    u = np.unique(lobe)
    print("lobe 取值:", u)
    if lobe.max() > 5:  # 若是 6-10 的 TotalSegmentator 编码
        remap = {6: 4, 7: 5, 8: 1, 9: 2, 10: 3}
        lobe = np.vectorize(lambda x: remap.get(int(x), int(x)))(lobe).astype(np.uint8)
        print("已从 TotalSegmentator 编码重映射到 1-5")
    for i in range(1, 6):
        print("  肺叶 %d: %d 体素" % (i, int((lobe == i).sum())))

    arrays = dict(lung=lobe > 0, lobe=lobe)
    for k, f in (("airway", "airway"), ("artery", "artery"), ("vein", "vein")):
        arrays[k] = np.asarray(nib.load(os.path.join(D, f + ".nii.gz")).dataobj) > 0
        print("  %-7s %d" % (k, int(arrays[k].sum())))

    pred, meta = lseg.predict(arrays, nib.load(os.path.join(D, "lobe.nii.gz")).affine)
    p, tot = cross(pred, lobe)
    print("\n原始分辨率路径：跨叶 %.1f%%  前景 %.2f M" % (p, tot / 1e6))
    print("present", meta["present"])
    # 连通块统计
    big = []
    for c in range(1, 19):
        m = pred == c
        if m.sum() == 0:
            continue
        _, nl = ndi.label(m)
        sizes = np.bincount(ndi.label(m)[0].ravel())[1:]
        big.append((c, int((sizes >= 1000).sum())))
    print("每段 >=1000 体素的大块数:", big)


if __name__ == "__main__":
    main()
