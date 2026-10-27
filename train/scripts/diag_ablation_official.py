"""对照组：官方缓存病例上做同样的「仅肺叶」消融，看跨叶比例是否也会升高。"""
import sys

import numpy as np

import torch  # noqa: F401

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

CACHE = r"E:\lung3D\07_肺段训练\缓存"
ALLOW = {1: {1}, 2: {1}, 3: {1}, 4: {2}, 5: {2}}
for c in range(6, 11):
    ALLOW[c] = {3}
for c in range(11, 15):
    ALLOW[c] = {4}
for c in range(15, 19):
    ALLOW[c] = {5}


def dice(pred, true):
    v = []
    for c in range(1, 19):
        p, t = (pred == c), (true == c)
        s = p.sum() + t.sum()
        if s:
            v.append(2.0 * (p & t).sum() / s)
    return float(np.mean(v))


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


for pid in ("lung3d_01928", "lung3d_00002"):
    z = np.load(f"{CACHE}\\{pid}.npz")
    lobe = z["lobe"].astype(np.uint8)
    gt = z["lungsegment"].astype(np.uint8)
    base = dict(lung=lobe > 0, lobe=lobe)
    for name, keys in (("全部输入", ("airway", "artery", "vein")), ("仅肺叶", ())):
        a = dict(base)
        for k in ("airway", "artery", "vein"):
            a[k] = z[k] > 0 if k in keys else np.zeros(lobe.shape, bool)
        pred, _ = lseg.predict(a, np.eye(4))
        print("%s %-8s Dice %.4f  跨叶 %5.1f%%" % (pid, name, dice(pred, gt), cross(pred, lobe)),
              flush=True)
