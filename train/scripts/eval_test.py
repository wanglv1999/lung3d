"""独立测试集评估：per-class Dice / 段缺失率 / 体积误差。

用法:
    python eval_test.py --pkg model/lungsegment_v1 --eval-res 128
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = "E:/lung3d_train"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
from importlib import import_module
from train_local import build_model, per_class_dice, SEG_NAMES


def load_pkg(pkg, cfg, dev):
    model = build_model(cfg).to(dev)
    w = torch.load(os.path.join(pkg, "weights.pth"), map_location=dev, weights_only=False)
    sd = w.get("model", w)
    model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
    model.eval()
    return model, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=os.path.join(ROOT, "model/lungsegment_v1"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--csv", default=os.path.join(ROOT, "lung3d.csv"))
    ap.add_argument("--subset", default="test")
    ap.add_argument("--eval-res", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "model/lungsegment_v1/test_eval.json"))
    args = ap.parse_args()

    cfg = import_module("configs.lbav_config")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    model, w = load_pkg(args.pkg, cfg, dev)
    print(f"载入 {args.pkg}  epoch={w.get('epoch')}")

    df = pd.read_csv(args.csv)
    df["subset"] = df["subset"].astype(str).str.strip()
    pids = sorted(df.loc[df.subset == args.subset, "pid"])
    pids = [p for p in pids if os.path.exists(os.path.join(args.cache, p + ".npz"))]
    if args.limit:
        pids = pids[:args.limit]
    print(f"测试集 {len(pids)} 例，评估分辨率 {args.eval_res}^3")

    n = args.eval_res
    axes = [torch.linspace(-1, 1, n)]
    grid = torch.stack(torch.meshgrid(axes[0], axes[0], axes[0], indexing="ij"), -1)[None].to(dev)
    eye = torch.eye(6)

    inter = np.zeros(19, dtype=np.float64)   # 每类交集体素
    psum = np.zeros(19, dtype=np.float64)    # 预测体素数
    tsum = np.zeros(19, dtype=np.float64)    # 真值体素数
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for i, pid in enumerate(pids):
            z = np.load(os.path.join(args.cache, pid + ".npz"))
            lobe = torch.from_numpy(z["lobe"]).long()
            onehot = eye[lobe].permute(3, 0, 1, 2).float()
            base = [torch.from_numpy(z[k]).float().unsqueeze(0) for k in ("airway", "artery", "vein")]
            inputs = torch.cat(base + [onehot], 0)[None].to(dev)

            try:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out, _ = model(inputs, grid)
                pred = out.float().argmax(1)[0].cpu().numpy().astype(np.uint8)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  {pid} OOM，跳过")
                continue

            true = z["lungsegment"].astype(np.uint8)
            for c in range(1, 19):
                p = (pred == c)
                t = (true == c)
                inter[c] += np.logical_and(p, t).sum()
                psum[c] += p.sum()
                tsum[c] += t.sum()
            # 该例预测到多少段
            pc = len(np.unique(pred)) - (1 if (pred == 0).any() else 0)
            tc = len(np.unique(true)) - (1 if (true == 0).any() else 0)
            rows.append({"pid": pid, "pred_seg": int(pc), "true_seg": int(tc)})
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(pids)}  {(time.time()-t0)/(i+1):.1f}s/例")

    per = {}
    for c in range(1, 19):
        if tsum[c] == 0:
            per[c] = None
            continue
        per[c] = float(2 * inter[c] / (psum[c] + tsum[c] + 1e-8))
    valid = [v for v in per.values() if v is not None]
    mean_dice = float(np.mean(valid)) if valid else 0.0

    # 体积偏差（全集累计，代表系统性偏差）
    vol_err = {}
    for c in range(1, 19):
        if tsum[c] == 0:
            vol_err[c] = None
        else:
            vol_err[c] = round(float(psum[c] / tsum[c] - 1) * 100, 2)

    missing = [r["pid"] for r in rows if r["pred_seg"] < r["true_seg"]]
    res = {
        "subset": args.subset, "n_cases": len(rows), "eval_res": n,
        "mean_dice": round(mean_dice, 4),
        "per_class_dice": {str(k): (round(v, 4) if v is not None else None) for k, v in per.items()},
        "volume_bias_pct": {str(k): v for k, v in vol_err.items()},
        "cases_with_missing_seg": len(missing),
        "missing_examples": missing[:10],
        "avg_pred_seg": round(float(np.mean([r["pred_seg"] for r in rows])), 2) if rows else None,
        "avg_true_seg": round(float(np.mean([r["true_seg"] for r in rows])), 2) if rows else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"\n=== {args.subset} 集结果（{len(rows)} 例）===")
    print(f"mean Dice {mean_dice:.4f}")
    for c in range(1, 19):
        d = per[c]
        vb = vol_err[c]
        print(f"  {c:2d} {SEG_NAMES[c]:20s} dice {d:.4f}  体积偏差 {vb:+6.2f}%")
    print(f"段数：预测均值 {res['avg_pred_seg']} / 真值均值 {res['avg_true_seg']}")
    print(f"段缺失病例 {len(missing)} / {len(rows)}")
    print(f"结果写入 {args.out}")


if __name__ == "__main__":
    main()
