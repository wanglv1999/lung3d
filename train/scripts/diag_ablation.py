"""输入消融：逐个屏蔽 airway/artery/vein，看 18 段落在解剖允许肺叶外的比例变化。

用于判断「模型差」还是「某个输入掩膜把模型带偏」。
"""
import os
import sys

import numpy as np

import torch  # noqa: F401
import nibabel as nib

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


def main():
    shape = nib.load(os.path.join(CASE, "ct.nii.gz")).shape
    lobe = lseg.make_lobe_label(
        {k: os.path.join(CASE, "seg_lobes", k + ".nii.gz") for k in lseg.LOBE_TO_MODEL},
        shape)
    lung = lobe > 0
    raw = {}
    fn = {"airway": "lung_airways", "artery": "lung_arteries", "vein": "lung_veins"}
    for k, f in fn.items():
        raw[k] = np.asarray(nib.load(os.path.join(CASE, "seg_totalseg", f + ".nii.gz")).dataobj) > 0

    combos = [
        ("全部输入", ("airway", "artery", "vein")),
        ("仅肺叶", ()),
        ("肺叶+气管", ("airway",)),
        ("肺叶+动脉", ("artery",)),
        ("肺叶+静脉", ("vein",)),
        ("肺叶+动静", ("artery", "vein")),
    ]
    for name, keys in combos:
        arrays = dict(lung=lung, lobe=lobe)
        for k in ("airway", "artery", "vein"):
            arrays[k] = raw[k] if k in keys else np.zeros_like(raw["airway"])
        pred, _ = lseg.predict(arrays, np.eye(4))
        nz = sum(int((pred == c).sum()) for c in range(1, 19))
        print("%-12s 跨叶 %5.1f%%   前景 %.2f M 体素" % (name, cross(pred, lobe), nz / 1e6),
              flush=True)


if __name__ == "__main__":
    main()
