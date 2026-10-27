"""冒烟测试：单例数据走完整前向+反向，验证 torch 2.7 兼容性与显存占用。"""
import sys, time, torch
sys.path.insert(0, "E:/lung3d_train/code")
import pandas as pd
from importlib import import_module
from data.dataset import LungSegmentDataset
from data import transforms as aug
from models.tim import ImPulSe, ImPulSeDecoder, TIm, TemplateGenerator
from models.resnet18 import ResNet3d18Backbone
from models.losses import TemDefLoss

ROOT = "E:/lung3d_train"
CFG = "lbav"
cfg = import_module(f"configs.{CFG}_config")
torch.manual_seed(42)

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
df = pd.DataFrame({"pid": ["lung3d_01295"] * B, "subset": ["train"] * B})

tf = [
    aug.GetLungBbox(), aug.CropLung(), aug.GetLobe(),
    aug.Resample(cfg.resample_configs), aug.OnehotEncode("lobe", 6),
    aug.SampleGrid(cfg.out_res, "random"), aug.SampleTarget("lungsegment"),
    aug.ConcatInputs(cfg.input_keys), aug.ToTensor(),
]
ds = LungSegmentDataset(df, f"{ROOT}/cases", tf, "train")
dl = LungSegmentDataset.get_dataloader(ds, B, False, 0)

t0 = time.time()
inputs, targets, grids = next(iter(dl))
print(f"[数据] batch={B} 加载 {time.time()-t0:.1f}s")
print(f"  inputs {tuple(inputs.shape)}  targets {tuple(targets.shape)}  grids {tuple(grids.shape)}")
print(f"  inputs 值域 [{inputs.min():.2f}, {inputs.max():.2f}]  各类通道和 {inputs.sum(dim=(0,2,3,4)).tolist()}")
print(f"  targets 唯一值 {torch.unique(targets).tolist()}")

enc = ResNet3d18Backbone(**cfg.enc_cfgs)
dec = ImPulSeDecoder(**cfg.dec_cfgs)
cor = ImPulSeDecoder(**cfg.cor_cfgs)
model = TIm(ImPulSe(enc, dec, cor), TemplateGenerator(**cfg.gen_cfgs)).cuda()
n_par = sum(p.numel() for p in model.parameters())
print(f"[模型] 参数量 {n_par/1e6:.1f}M  fp32 约 {n_par*4/2**20:.0f} MB")

crit = TemDefLoss(cfg.w_ce, cfg.w_dice, cfg.w_def, 19)
inputs, targets, grids = inputs.cuda(), targets.cuda(), grids.cuda()

t0 = time.time()
out, defo = model(inputs, grids)
print(f"[前向] {time.time()-t0:.2f}s  out {tuple(out.shape)}  defo {tuple(defo.shape)}")
loss = crit(out, targets, defo)
print(f"[loss] {loss.item():.4f}")
t0 = time.time()
loss.backward()
print(f"[反向] {time.time()-t0:.2f}s")
for name in ["impulse.encoder", "template_generator", "impulse.corrector"]:
    m = dict(model.named_modules())[name]
    g = [p.grad for p in m.parameters() if p.grad is not None]
    tot = sum(x.abs().sum().item() for x in g) if g else 0.0
    print(f"  梯度 {name}: {'无' if not g else f'正常 (sum|g|={tot:.2f})'}")

print(f"[显存] 峰值 {torch.cuda.max_memory_allocated()/2**30:.2f} GB / 总量 {torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GB")
print("冒烟测试通过")
