"""对比官方训练集（缓存）与自家病例的 9 个输入通道统计。"""
import os
import sys

import numpy as np

import torch  # noqa: F401
import nibabel as nib

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

CACHE = r"E:\lung3D\07_肺段训练\缓存"
CASE = r"E:\lung3d_publish\out_20261025_175236\case_001_14090000"


def official(n=40):
    pids = sorted(os.listdir(CACHE))[:n]
    acc = {k: [] for k in ("airway", "artery", "vein")}
    lobe_frac = []
    for p in pids:
        z = np.load(os.path.join(CACHE, p))
        lung = z["lobe"] > 0
        nl = max(int(lung.sum()), 1)
        for k in acc:
            acc[k].append(float((z[k] > 0).sum()) / nl)
        lobe_frac.append([float((z["lobe"] == i).sum()) / nl for i in range(1, 6)])
    out = {k: (float(np.mean(v)), float(np.std(v))) for k, v in acc.items()}
    out["lobe"] = np.mean(np.array(lobe_frac), axis=0).tolist()
    return out, len(pids)


def mine():
    shape = nib.load(os.path.join(CASE, "ct.nii.gz")).shape
    lobe = lseg.make_lobe_label(
        {k: os.path.join(CASE, "seg_lobes", k + ".nii.gz") for k in lseg.LOBE_TO_MODEL},
        shape)
    lung = lobe > 0
    nl = int(lung.sum())
    fn = {"airway": "lung_airways", "artery": "lung_arteries", "vein": "lung_veins"}
    out = {}
    for k, f in fn.items():
        a = np.asarray(nib.load(os.path.join(CASE, "seg_totalseg", f + ".nii.gz")).dataobj) > 0
        out[k] = (float(a.sum()) / nl, 0.0)
    out["lobe"] = [float((lobe == i).sum()) / nl for i in range(1, 6)]
    return out, nl


a, n = official()
b, nl = mine()
print("官方缓存 %d 例（体素占肺比例，均值±标准差）" % n)
for k in ("airway", "artery", "vein"):
    print("  %-7s %.4f ± %.4f" % (k, a[k][0], a[k][1]))
print("  肺叶占比", ["%.3f" % x for x in a["lobe"]])
print("\n自家病例（14090000，肺 %d 体素）" % nl)
for k in ("airway", "artery", "vein"):
    r = b[k][0] / max(a[k][0], 1e-9)
    print("  %-7s %.4f   官方为 1 时，本病例是 %.1f 倍" % (k, b[k][0], r))
print("  肺叶占比", ["%.3f" % x for x in b["lobe"]])
