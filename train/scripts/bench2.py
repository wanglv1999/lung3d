import sys, time, torch
sys.path.insert(0, "E:/lung3d_train")
from importlib import import_module
from torch.utils.data import DataLoader
from train_local import CachedDataset, build_model
from models.losses import TemDefLoss
cfg = import_module("configs.lbav_config")
pids = ["lung3d_01295"] + [f"lung3d_a{i}" for i in range(1, 9)]
for ME, B in [(False, 4), (True, 8), (True, 12)]:
    ds = CachedDataset(pids, "E:/lung3d_train/cache", cfg.out_res, "train")
    dl = DataLoader(ds, B, shuffle=False, drop_last=True)
    inputs, targets, grids = next(iter(dl))
    inputs, targets, grids = inputs.cuda(), targets.cuda(), grids.cuda()
    model = build_model(cfg).cuda()
    model.impulse.encoder.memory_efficient = ME
    crit = TemDefLoss(cfg.w_ce, cfg.w_dice, cfg.w_def, 19)
    opt = torch.optim.AdamW(model.parameters(), 1e-3); scaler = torch.amp.GradScaler("cuda")
    def step():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out, defo = model(inputs, grids)
            loss = crit(out.float(), targets, defo.float())
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        for _ in range(2): step()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(3): step()
        torch.cuda.synchronize(); per = (time.time()-t)/3
        mem = torch.cuda.max_memory_allocated()/2**30
        print(f"ME={ME} batch={B}: {per:.2f}s/iter  显存 {mem:.1f}GB  吞吐 {B/per:.2f} 例/秒  -> 100轮约 {558/B*per*100/3600:.1f}h")
    except torch.OutOfMemoryError:
        print(f"ME={ME} batch={B}: OOM")
    del model, opt, scaler; torch.cuda.empty_cache()
