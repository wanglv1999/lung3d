"""用官方缓存里带真值的病例，检查部署推理路径（lung3d_segments.predict）
与训练评估的 Dice 是否一致。

若两者接近 -> 模型在官方数据上确实还行，问题在自家掩膜的域差；
若差很多   -> 部署推理路径与训练/评估不一致（坐标轴、通道顺序等）。
"""
import sys

import numpy as np

import torch  # noqa: F401

sys.path.insert(0, r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D")
import lung3d_segments as lseg  # noqa: E402

CACHE = r"E:\lung3D\07_肺段训练\缓存"


def dice(pred, true, c):
    p, t = (pred == c), (true == c)
    s = p.sum() + t.sum()
    return None if s == 0 else float(2.0 * (p & t).sum() / s)


def run(pid):
    z = np.load(f"{CACHE}\\{pid}.npz")
    lobe = z["lobe"].astype(np.uint8)
    gt = z["lungsegment"].astype(np.uint8)
    arrays = dict(
        lung=(lobe > 0),
        lobe=lobe,
        airway=z["airway"] > 0,
        artery=z["artery"] > 0,
        vein=z["vein"] > 0,
    )
    pred, meta = lseg.predict(arrays, np.eye(4), log=None)
    ds = {c: dice(pred, gt, c) for c in range(1, 19)}
    v = [x for x in ds.values() if x is not None]
    print(f"{pid}  mean_dice={np.mean(v):.4f}  missing={meta['missing']}")
    print("  " + "  ".join(f"{c}:{ds[c]:.2f}" if ds[c] else f"{c}:--" for c in range(1, 19)))
    # 同叶一致性：每段落在允许肺叶外的比例
    bad = 0
    tot = 0
    for c in range(1, 19):
        m = pred == c
        n = int(m.sum())
        if n == 0:
            continue
        allowed = {1: {1}, 2: {1}, 3: {1}, 4: {2}, 5: {2}}
        allow = allowed.get(c, {3} if c <= 10 else ({4} if c <= 14 else {5}))
        bad += int((~np.isin(lobe[m], list(allow))).sum())
        tot += n
    print(f"  跨叶体素 {100.0*bad/max(tot,1):.1f}%")
    return np.mean(v)


if __name__ == "__main__":
    ids = sys.argv[1:] or ["lung3d_01928", "lung3d_00002", "lung3d_00003"]
    ms = [run(p) for p in ids]
    print("\n平均 %.4f" % np.mean(ms))
