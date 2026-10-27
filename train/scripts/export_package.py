"""把训练输出目录打包成可部署的模型包。

    python export_package.py --run E:/lung3d_train/model/lbav_2026xxxx --dest E:/lung3d_train/model/lungsegment_v1
"""
import argparse, json, os, shutil, sys

import torch

ROOT = "E:/lung3d_train"
sys.path.insert(0, ROOT)
from train_local import SEG_NAMES, SEG_KEYS, SEG_CN

PRESET = {
    "input_channels": ["airway", "artery", "vein", "lobe_onehot_0", "lobe_onehot_1",
                       "lobe_onehot_2", "lobe_onehot_3", "lobe_onehot_4", "lobe_onehot_5"],
    "in_res": [128, 128, 128],
    "lobe_classes": 6,
    "out_classes": 19,
    "bbox_source": "lung_mask",
    "resample_interp": "nearest",
    "window": [64, 64, 64],
    "stride": [32, 32, 32],
    "lobe_mapping": {"1-3": 1, "4-5": 2, "6-10": 3, "11-14": 4, "15-18": 5},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dest", default=os.path.join(ROOT, "model", "lungsegment_v1"))
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    src = os.path.join(args.run, "model_best.pth")
    if not os.path.exists(src):
        sys.exit(f"找不到 {src}")
    os.makedirs(args.dest, exist_ok=True)

    ck = torch.load(src, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in ck["model"].items()}
    torch.save(sd, os.path.join(args.dest, "weights.pth"))

    meta = {"version": args.version, "source_run": os.path.basename(args.run),
            "epoch": ck.get("epoch"), "best_mean_dice": ck.get("best_dice"),
            "params_m": round(sum(v.numel() for v in sd.values()) / 1e6, 2)}
    with open(os.path.join(args.dest, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**meta, **PRESET}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.dest, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): {"key": SEG_KEYS[k], "name": SEG_NAMES[k], "cn": SEG_CN[k]}
                   for k in SEG_KEYS}, f, ensure_ascii=False, indent=2)

    per = ck.get("per_class_dice") or {}
    if per:
        with open(os.path.join(args.dest, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"per_class_dice": {str(k): v for k, v in per.items()},
                       "mean_dice": ck.get("best_dice")}, f, ensure_ascii=False, indent=2)

    for f in ("train.jsonl", "run_meta.json"):
        p = os.path.join(args.run, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(args.dest, f))

    size = sum(os.path.getsize(os.path.join(args.dest, f)) for f in os.listdir(args.dest))
    print(f"模型包已生成: {args.dest}  ({size/1048576:.0f} MB)")
    for f in sorted(os.listdir(args.dest)):
        print(f"  {f:20s} {os.path.getsize(os.path.join(args.dest,f))/1024:.0f} KB")
    print(f"  epoch={meta['epoch']}  mean_dice={meta['best_mean_dice']}")


if __name__ == "__main__":
    main()
