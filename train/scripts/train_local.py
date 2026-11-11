"""Lung3D 本地训练：缓存数据集 + AMP + 每段 Dice + 模型包导出。

用法:
    python train_local.py --epochs 100 --batch 4
    python train_local.py --resume            # 续训：自动找 --out 下最近一次 run 的 model_last.pth
    python train_local.py --ckpt E:/lung3d_train/model/lbav_x/model_last.pth

检查点包含 model / opt / sched / scaler / epoch / RNG 状态；旧格式（只有 model/cfg/epoch）
不再被静默接受，缺字段直接 fail-fast，避免"看似续训、其实优化器从头开始"。
"""
import argparse, glob, json, os, random, sys, time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = "E:/lung3d_train"
sys.path.insert(0, os.path.join(ROOT, "code"))
from importlib import import_module
from models.tim import ImPulSe, ImPulSeDecoder, TIm, TemplateGenerator
from models.resnet18 import ResNet3d18Backbone
from models.losses import TemDefLoss

# 段编号规范（2026-10-26 起）：解剖学 S 号 + 侧别前缀 R/L。
# 左肺无 S7（左肺下叶内基底段缺如），左肺上叶 S1+S2 合并为 LS1+2。
SEG_KEYS = {
    1: "RS1", 2: "RS2", 3: "RS3", 4: "RS4", 5: "RS5",
    6: "RS6", 7: "RS7", 8: "RS8", 9: "RS9", 10: "RS10",
    11: "LS1+2", 12: "LS3", 13: "LS4", 14: "LS5",
    15: "LS6", 16: "LS8", 17: "LS9", 18: "LS10",
}
SEG_CN = {
    1: "右肺上叶尖段", 2: "右肺上叶后段", 3: "右肺上叶前段",
    4: "右肺中叶外侧段", 5: "右肺中叶内侧段",
    6: "右肺下叶背段", 7: "右肺下叶内基底段", 8: "右肺下叶前基底段",
    9: "右肺下叶外基底段", 10: "右肺下叶后基底段",
    11: "左肺上叶尖后段", 12: "左肺上叶前段", 13: "左肺上叶上舌段", 14: "左肺上叶下舌段",
    15: "左肺下叶背段", 16: "左肺下叶前基底段", 17: "左肺下叶外基底段", 18: "左肺下叶后基底段",
}
# 展示用全名，保持 "RS1 右肺上叶尖段" 的形态
SEG_NAMES = {k: f"{SEG_KEYS[k]} {SEG_CN[k]}" for k in SEG_KEYS}


class CachedDataset(Dataset):
    """全内存数据集：缓存已做 128^3 裁剪重采样，此处只做 onehot 与网格采样。"""

    def __init__(self, pids, cache_dir, out_res=(16, 16, 16), phase="train"):
        self.items = []
        miss = []
        for p in pids:
            f = os.path.join(cache_dir, p + ".npz")
            if not os.path.exists(f):
                miss.append(p)
                continue
            z = np.load(f)
            self.items.append({k: z[k] for k in z.files})
        if miss:
            print(f"[WARN] 缺缓存 {len(miss)} 例，已跳过（如 {miss[:3]}）")
        self.phase = phase
        self.out_res = out_res
        axes = [torch.linspace(-1, 1, out_res[i]) for i in range(3)]
        self.reg = torch.stack(torch.meshgrid(axes[2], axes[1], axes[0], indexing="ij"), -1)
        self.eye = torch.eye(6)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d = self.items[i]
        lobe = torch.from_numpy(d["lobe"]).long()
        onehot = self.eye[lobe].permute(3, 0, 1, 2).float()
        base = [torch.from_numpy(d[k]).float().unsqueeze(0) for k in ("airway", "artery", "vein")]
        inputs = torch.cat(base + [onehot], 0)
        grids = self.reg if self.phase != "train" else (torch.rand(self.reg.shape) * 2 - 1)
        seg = torch.from_numpy(d["lungsegment"]).float()
        tgt = F.grid_sample(seg[None, None], grids[None], "nearest", align_corners=True)
        tgt = tgt.permute(0, 1, 4, 3, 2)[0, 0].long()
        return inputs, tgt, grids


def per_class_dice(pred, true, n=19):
    out = {}
    for c in range(1, n):
        p = (pred == c)
        t = (true == c)
        s = p.sum() + t.sum()
        if s == 0:
            out[c] = None
        else:
            out[c] = float(2.0 * (p & t).sum() / s)
    return out


def build_model(cfg):
    enc = ResNet3d18Backbone(**cfg.enc_cfgs)
    dec = ImPulSeDecoder(**cfg.dec_cfgs)
    cor = ImPulSeDecoder(**cfg.cor_cfgs)
    tg = TemplateGenerator(**cfg.gen_cfgs)
    return TIm(ImPulSe(enc, dec, cor), tg)


def resolve_ckpt(args):
    """--ckpt 优先；--resume 自动在 --out 下找最近一次 run 的 model_last.pth。"""
    if args.ckpt:
        p = os.path.abspath(args.ckpt)
        if not os.path.isfile(p):
            raise FileNotFoundError("检查点不存在: " + p)
        return p
    if args.resume:
        pattern = os.path.join(args.out, "lbav_*", "model_last.pth")
        cands = [p for p in glob.glob(pattern) if os.path.isfile(p)]
        if not cands:
            raise FileNotFoundError(
                "--resume 未找到可续训的 model_last.pth（查找 %s）；"
                "可用 --ckpt 指定路径" % pattern)
        return max(cands, key=os.path.getmtime)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--csv", default=os.path.join(ROOT, "lung3d.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "model"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-freq", type=int, default=5)
    ap.add_argument("--eval-res", type=int, default=96)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--keep", type=int, default=2, help="除 best 外保留最近几个 checkpoint")
    ap.add_argument("--resume", action="store_true",
                    help="自动在 --out 下找最近一次 run 的 model_last.pth 续训")
    ap.add_argument("--ckpt", default=None,
                    help="显式指定检查点路径（优先于 --resume）；续训写回该文件所在目录")
    ap.add_argument("--limit", type=int, default=0, help="仅用前 N 例做小规模验证")
    ap.add_argument("--gpus", default="0", help="逗号分隔，如 0,1 启用双卡")
    args = ap.parse_args()

    cfg = import_module("configs.lbav_config")
    torch.manual_seed(42)
    np.random.seed(42)
    dev = "cuda"
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    df = pd.read_csv(args.csv)
    df["subset"] = df["subset"].astype(str).str.strip()
    tr = sorted(df.loc[df.subset == "train", "pid"])
    va = sorted(df.loc[df.subset == "val", "pid"])
    if args.limit:
        tr, va = tr[:args.limit], va[:max(1, args.limit // 4)]
    ds_tr = CachedDataset(tr, args.cache, cfg.out_res, "train")
    ds_va = CachedDataset(va, args.cache, (args.eval_res,) * 3, "val")
    print(f"训练 {len(ds_tr)} 例 / 验证 {len(ds_va)} 例")
    if len(ds_tr) == 0:
        sys.exit("没有可用缓存，请先运行 prepare_cache.py")

    dl_tr = DataLoader(ds_tr, args.batch, shuffle=True, num_workers=args.workers,
                       pin_memory=True, drop_last=len(ds_tr) > args.batch)
    dl_va = DataLoader(ds_va, 1, shuffle=False, num_workers=args.workers)

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    dev = f"cuda:{gpu_ids[0]}"
    torch.cuda.set_device(gpu_ids[0])
    model = build_model(cfg).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    if len(gpu_ids) > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)
        print(f"模型 {n_par/1e6:.1f}M 参数，DataParallel 使用 {len(gpu_ids)} 卡 "
              f"{[torch.cuda.get_device_name(i) for i in gpu_ids]}")
    else:
        print(f"模型 {n_par/1e6:.1f}M 参数，单卡 {torch.cuda.get_device_name(gpu_ids[0])}")

    def sd(m):
        return (m.module if isinstance(m, nn.DataParallel) else m).state_dict()

    crit = TemDefLoss(cfg.w_ce, cfg.w_dice, cfg.w_def, 19)
    opt = torch.optim.AdamW(model.parameters(), args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(dl_tr) * args.epochs, cfg.min_lr)
    scaler = torch.amp.GradScaler("cuda")

    # 续训必须复用检查点所在目录：旧实现每次新建时间戳目录后去找本目录的
    # model_last.pth，永远找不到，--resume 形同虚设（代码审查 F04）。
    ckpt_path = resolve_ckpt(args)
    tag = f"lbav_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = os.path.dirname(ckpt_path) if ckpt_path else os.path.join(args.out, tag)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train.jsonl")
    best_path = os.path.join(run_dir, "model_best.pth")
    last_path = os.path.join(run_dir, "model_last.pth")
    start_ep, best_dice = 0, -1.0

    if ckpt_path:
        # map_location=cpu：RNG 状态是 CPU ByteTensor，落到 cuda 会让 set_rng_state 失败
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        needed = ("model", "opt", "sched", "scaler", "epoch")
        missing = [k for k in needed if k not in ck]
        if missing:
            raise KeyError("检查点 %s 缺少 %s；旧格式不能直接续训" % (ckpt_path, missing))
        target = model.module if isinstance(model, nn.DataParallel) else model
        target.load_state_dict({k.replace("module.", ""): v for k, v in ck["model"].items()})
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"])
        if "numpy_rng" in ck:
            np.random.set_state(ck["numpy_rng"])
        if "python_rng" in ck:
            random.setstate(ck["python_rng"])
        if "cuda_rng" in ck and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(ck["cuda_rng"])
            except Exception as e:
                print("[WARN] CUDA RNG 状态恢复失败（不影响续训）:", e)
        start_ep, best_dice = int(ck["epoch"]) + 1, float(ck.get("best_dice", -1.0))
        print(f"从 {ckpt_path} 续训: epoch {start_ep}, best_dice={best_dice:.4f}")

    print(f"输出目录 {run_dir}")
    for ep in range(start_ep, args.epochs):
        model.train()
        t0, agg, nb = time.time(), 0.0, 0
        for inputs, targets, grids in dl_tr:
            inputs = inputs.to(dev, non_blocking=True)
            targets = targets.to(dev, non_blocking=True)
            grids = grids.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out, defo = model(inputs, grids)
                loss = crit(out.float(), targets, defo.float())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            agg += loss.item()
            nb += 1
        tr_loss = agg / max(nb, 1)
        dt = time.time() - t0
        mem = max(torch.cuda.max_memory_allocated(i) for i in gpu_ids) / 2**30
        print(f"Epoch {ep}  loss {tr_loss:.4f}  {dt:.1f}s ({nb} iter)  显存峰值 {mem:.1f}GB")

        rec = {"epoch": ep, "train_loss": tr_loss, "sec": round(dt, 1),
               "lr": sched.get_last_lr()[0], "peak_gb": round(mem, 2)}

        if (ep + 1) % args.eval_freq == 0 or ep == args.epochs - 1:
            model.eval()
            accs, dices, t1 = 0.0, [], time.time()
            with torch.no_grad():
                for inputs, targets, grids in dl_va:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out, _ = model(inputs.to(dev), grids.to(dev))
                    pred = out.float().argmax(1)[0].cpu().numpy()
                    true = targets[0].numpy()
                    accs += float((pred[true > 0] == true[true > 0]).mean())
                    dices.append(per_class_dice(pred, true))
            acc = accs / max(len(dl_va), 1)
            per = {}
            for c in range(1, 19):
                vs = [d[c] for d in dices if d[c] is not None]
                per[c] = round(float(np.mean(vs)), 4) if vs else None
            valid = [v for v in per.values() if v is not None]
            mean_dice = float(np.mean(valid)) if valid else 0.0
            rec.update({"val_fg_acc": round(acc, 4), "mean_dice": round(mean_dice, 4),
                        "per_class_dice": per, "eval_sec": round(time.time() - t1, 1)})
            print(f"  验证 fg_acc {acc:.4f}  mean_dice {mean_dice:.4f} "
                  f"({time.time()-t1:.0f}s)  最差段 {min(per.items(), key=lambda kv: kv[1] or 9)}")
            ck = {"model": sd(model), "cfg": "lbav", "epoch": ep,
                  "best_dice": max(best_dice, mean_dice), "per_class_dice": per,
                  # 恢复训练所需的完整状态，不再只存 model/cfg/epoch
                  "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "scaler": scaler.state_dict(),
                  "torch_rng": torch.get_rng_state(),
                  "numpy_rng": np.random.get_state(),
                  "python_rng": random.getstate()}
            if torch.cuda.is_available():
                try:
                    ck["cuda_rng"] = torch.cuda.get_rng_state_all()
                except Exception:
                    pass
            torch.save(ck, last_path)
            if mean_dice > best_dice:
                best_dice = mean_dice
                torch.save(ck, best_path)
                print(f"  * 新最佳 {best_dice:.4f} -> model_best.pth")
            olds = sorted([f for f in os.listdir(run_dir) if f.startswith("ckpt_e")])
            if len(olds) > args.keep:
                for f in olds[:-args.keep]:
                    os.remove(os.path.join(run_dir, f))

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                   "train_n": len(ds_tr), "val_n": len(ds_va), "best_dice": best_dice,
                   "params_m": round(n_par / 1e6, 1)}, f, ensure_ascii=False, indent=2)
    print(f"训练结束，最佳 mean_dice {best_dice:.4f}")
    print(f"权重: {best_path}")


if __name__ == "__main__":
    main()
