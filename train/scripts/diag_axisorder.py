"""验证轴序假设：nibabel 数组是 (x,y,z)，训练缓存用 sitk 是 (z,y,x)。
把 nibabel 数组转置成 (z,y,x) 再喂给 predict，看跨叶率是否下降。
"""
import os
import sys

import numpy as np

import torch  # noqa: F401
import nibabel as nib

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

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
    return 100.0 * bad / max(tot, 1)


def run(tag, paths, order_zyx):
    arrays = {}
    for k, p in paths.items():
        a = np.asarray(nib.load(p).dataobj)
        if k in ("airway", "artery", "vein"):
            a = a > 0
        if order_zyx:
            a = np.transpose(a, (2, 1, 0))
        arrays[k] = a
    lobe = arrays["lobe"].astype(np.uint8)
    if lobe.max() > 5:
        remap = {6: 4, 7: 5, 8: 1, 9: 2, 10: 3}
        lobe = np.vectorize(lambda x: remap.get(int(x), int(x)))(lobe).astype(np.uint8)
    arrays["lobe"] = lobe
    arrays["lung"] = lobe > 0
    pred, _ = lseg.predict(arrays, np.eye(4))
    if order_zyx:
        pred = np.transpose(pred, (2, 1, 0))
        lobe_chk = np.transpose(lobe, (2, 1, 0))
    else:
        lobe_chk = lobe
    print("%-28s 跨叶 %5.1f%%" % (tag, cross(pred, lobe_chk)), flush=True)


if __name__ == "__main__":
    D = r"E:\lung3D\07_肺段训练\测试病例"
    off = {k: os.path.join(D, f + ".nii.gz") for k, f in
           (("airway", "airway"), ("artery", "artery"), ("vein", "vein"), ("lobe", "lobe"))}
    run("官方原始分辨率 (x,y,z)", off, False)
    run("官方原始分辨率 (z,y,x)", off, True)

    C = r"E:\lung3d_publish\out_20261025_175236\case_001_14090000"
    mine = {"airway": os.path.join(C, "seg_totalseg", "lung_airways.nii.gz"),
            "artery": os.path.join(C, "seg_totalseg", "lung_arteries.nii.gz"),
            "vein": os.path.join(C, "seg_totalseg", "lung_veins.nii.gz")}
    lobe_path = os.path.join(C, "seg_lobes", "lung_upper_lobe_right.nii.gz")
    shape = nib.load(lobe_path).shape
    lb = lseg.make_lobe_label({k: os.path.join(C, "seg_lobes", k + ".nii.gz")
                               for k in lseg.LOBE_TO_MODEL}, shape)
    tmp = os.path.join(os.environ.get("TEMP", "."), "lobe_tmp.nii.gz")
    nib.save(nib.Nifti1Image(lb, nib.load(lobe_path).affine), tmp)
    mine["lobe"] = tmp
    run("自家病例 (x,y,z)", mine, False)
    run("自家病例 (z,y,x)", mine, True)
