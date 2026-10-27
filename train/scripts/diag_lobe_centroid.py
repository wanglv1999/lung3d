import gc
import os

import numpy as np
import nibabel as nib

C = r"E:\lung3d_publish\out_20261025_175236\case_001_14090000\seg_lobes"
print("%-28s %10s %8s %8s %8s" % ("file", "vox", "x中心", "y中心", "z中心"))
for f in sorted(os.listdir(C)):
    a = np.asarray(nib.load(os.path.join(C, f)).dataobj) > 0
    n = int(a.sum())
    if n == 0:
        print("%-28s %10d  EMPTY" % (f, 0))
        continue
    cs = []
    for ax in range(3):
        others = tuple(i for i in range(3) if i != ax)
        w = a.sum(axis=others).astype(np.float64)
        idx = np.arange(a.shape[ax], dtype=np.float64)
        cs.append(round(float((w * idx).sum() / n), 0))
    print("%-28s %10d %8.0f %8.0f %8.0f" % (f, n, cs[0], cs[1], cs[2]))
    del a
    gc.collect()
