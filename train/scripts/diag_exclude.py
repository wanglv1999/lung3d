"""排除性试验：动静脉互换 / 血管并集 / 血管细径化 / 肺叶补洞，看哪个能显著降低跨叶率。"""
import os
import sys

import numpy as np

import torch  # noqa: F401
import nibabel as nib
from scipy import ndimage as ndi

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

CASE = r"E:\lung3d_publish\out_20261025_175236\case_001_14090000"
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


def thin(m, r_mm=1.6, sp=(0.589, 0.589, 1.0)):
    """按距离变换细径化：只保留半径 >= r_mm 的血管芯。"""
    dt = ndi.distance_transform_edt(m, sampling=sp)
    return dt >= r_mm


def main():
    shape = nib.load(os.path.join(CASE, "ct.nii.gz")).shape
    lobe = lseg.make_lobe_label(
        {k: os.path.join(CASE, "seg_lobes", k + ".nii.gz") for k in lseg.LOBE_TO_MODEL},
        shape)
    lung = lobe > 0
    fn = {"airway": "lung_airways", "artery": "lung_arteries", "vein": "lung_veins"}
    r = {k: np.asarray(nib.load(os.path.join(CASE, "seg_totalseg", f + ".nii.gz")).dataobj) > 0
         for k, f in fn.items()}

    # 肺叶闭运算补小洞（叶间裂处常有 1~2 体素缝）
    lobe_fill = np.zeros_like(lobe)
    for i in range(1, 6):
        m = (lobe == i)
        m = ndi.binary_closing(m, ndi.generate_binary_structure(3, 1), iterations=2) & (lung | True)
        lobe_fill[m] = i

    variants = [
        ("原样", dict(airway=r["airway"], artery=r["artery"], vein=r["vein"], lobe=lobe)),
        ("动静脉互换", dict(airway=r["airway"], artery=r["vein"], vein=r["artery"], lobe=lobe)),
        ("动静脉并集", dict(airway=r["airway"], artery=r["artery"] | r["vein"],
                        vein=r["artery"] | r["vein"], lobe=lobe)),
        ("血管细径1.6mm", dict(airway=r["airway"], artery=thin(r["artery"]),
                          vein=thin(r["vein"]), lobe=lobe)),
        ("无血管", dict(airway=np.zeros_like(r["airway"]), artery=np.zeros_like(r["artery"]),
                     vein=np.zeros_like(r["vein"]), lobe=lobe)),
        ("肺叶闭运算", dict(airway=r["airway"], artery=r["artery"], vein=r["vein"],
                       lobe=lobe_fill)),
    ]
    for name, kw in variants:
        arrays = dict(lung=kw["lobe"] > 0, **kw)
        pred, _ = lseg.predict(arrays, np.eye(4))
        print("%-14s 跨叶 %5.1f%%" % (name, cross(pred, kw["lobe"])), flush=True)


if __name__ == "__main__":
    main()
