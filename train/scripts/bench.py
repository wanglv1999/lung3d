import sys, time, torch
sys.path.insert(0, "E:/lung3d_train")
from importlib import import_module
from torch.utils.data import DataLoader
from train_local import CachedDataset, build_model
from models.losses import TemDefLoss
cfg = import_module("configs.lbav_config")
pids = ["lung3d_01295","lung3d_a1","lung3d_a2","lung3d_a3"]
ds = CachedDataset(pids, "E:/lung3d_train/cache", cfg.out_res, "train")
dl = DataLoader(ds, 4, shuffle=False)
t0=time.time(); inputs, targets, grids = next(iter(dl)); print(f"数据加载 {time.time()-t0:.2f}s")
inputs, targets, grids = inputs.cuda(), targets.cuda(), grids.cuda()
model = build_model(cfg).cuda(); crit = TemDefLoss(cfg.w_ce,cfg.w_dice,cfg.w_def,19)
opt = torch.optim.AdamW(model.parameters(), 1e-3); scaler = torch.amp.GradScaler("cuda")
def step():
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out, defo = model(inputs, grids)
        loss = crit(out.float(), targets, defo.float())
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
for _ in range(2): step()
torch.cuda.synchronize(); t=time.time()
for _ in range(3): step()
torch.cuda.synchronize(); print(f"纯计算(batch4) {(time.time()-t)/3:.2f}s/iter")
# 分离前向/反向
torch.cuda.synchronize(); t=time.time()
with torch.amp.autocast("cuda", dtype=torch.float16):
    for _ in range(3):
        out, defo = model(inputs, grids)
torch.cuda.synchronize(); print(f"仅前向 {(time.time()-t)/3:.2f}s")
# 数据侧单独计时
import numpy as np, torch.nn.functional as F
t=time.time()
for i in range(20):
    ds[i % 4]
print(f"数据 __getitem__ {((time.time()-t)/20)*1000:.0f} ms/例")
