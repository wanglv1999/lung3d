import sys, torch, os
sys.path.insert(0, "E:/lung3d_train")
from importlib import import_module
import torch.nn.functional as F
from torch.utils.data import DataLoader
from train_local import CachedDataset, build_model
from models.losses import TemDefLoss
cfg = import_module("configs.lbav_config")
pids = ["lung3d_01295","lung3d_t1","lung3d_t2","lung3d_t3"]
ds = CachedDataset(pids, "E:/lung3d_train/cache", cfg.out_res, "train")
dl = DataLoader(ds, 4, shuffle=False)
inputs, targets, grids = next(iter(dl))
inputs, targets, grids = inputs.cuda(), targets.cuda(), grids.cuda()
model = build_model(cfg).cuda()
crit = TemDefLoss(cfg.w_ce, cfg.w_dice, cfg.w_def, 19)
opt = torch.optim.AdamW(model.parameters(), 1e-3)
scaler = torch.amp.GradScaler("cuda")
torch.cuda.reset_peak_memory_stats()
def rep(tag):
    torch.cuda.synchronize()
    print(f"  {tag:22s} 峰值 {torch.cuda.max_memory_allocated()/2**30:6.2f} GB  当前 {torch.cuda.memory_allocated()/2**30:6.2f} GB")
rep("初始")
with torch.amp.autocast("cuda", dtype=torch.float16):
    out, defo = model(inputs, grids)
rep("前向(AMP)")
loss = crit(out.float(), targets, defo.float())
rep("算loss")
scaler.scale(loss).backward()
rep("反向")
scaler.unscale_(opt)
torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
rep("梯度裁剪")
scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
rep("step+清零")
torch.cuda.reset_peak_memory_stats()
for it in range(3):
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out, defo = model(inputs, grids)
        loss = crit(out.float(), targets, defo.float())
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
rep("稳态循环")
