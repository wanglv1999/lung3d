# Lung3D 本地训练工作区

E 盘根目录 `E:\lung3d_train`。用于在**本机双路 RTX 6000** 上训练 18 段肺段分割模型
（官方 ImPulse2 / template-guided neural implicit function）。

## 目录

| 路径 | 说明 |
|---|---|
| `data/` | 5 个官方分卷 zip（共 1.5GB）+ 分块临时目录 |
| `cases/` | 解压后的病例，每例 6 个 nii.gz + preprocessed.npz |
| `cache/` | 预处理缓存，128³ uint8 数组，约 0.14MB/例 |
| `code/` | 官方代码（HINTLab/ImPulse, impulse_V2 分支） |
| `model/` | 训练输出：每次运行一个带时间戳的子目录 |
| `logs/` | 下载与训练日志 |

## 一键跑完

```bash
cd /e/lung3d_train
bash run_all.sh quick    # 40 例 x 15 轮，约 30 分钟，先验证能收敛
bash run_all.sh full     # 全量 100 轮，约 12 小时
```

## 分步执行

```bash
PY=E:/Anaconda3/python.exe
$PY download_fast.py                    # 12 线程分块下载，实测 ~440KB/s
$PY extract.py                          # 解压，自动跳过 __MACOSX
$PY prepare_cache.py --workers 12       # nii -> 128³ npz，160 例约 50 秒
$PY train_local.py --epochs 100 --batch 4 --gpus 0 --eval-freq 5 --eval-res 96
```

`train_local.py` 支持 `--resume` 断点续训（读 `model_last.pth`），`--limit N` 小规模试跑。

## 本机实测结论

| 项 | 结果 |
|---|---|
| GPU | 2 × Quadro RTX 6000 24GB（Turing，**不支持 BF16**） |
| torch | 2.7.1+cu118，官方代码**无需修改即可运行**（原版锁 1.11） |
| 模型参数 | 80.8M，fp32 约 308MB |
| 单卡 batch4 | 3.05 s/iter，显存 19.8GB，100 轮约 **12 小时** |
| batch8 | 单卡 OOM（前向即 19GB，cuDNN 3D workspace 吃满） |
| 训练瓶颈 | 纯 GPU 计算，数据加载只占 0.18s（缓存后已不是瓶颈） |

### 双卡为什么用不上

`torch.distributed.is_nccl_available()` 在 Windows 官方 wheel 里是 **False**，
只有 gloo（GPU 张量会退化为走主机内存）。实测 `DataParallel` 更糟：
batch8 双卡 **36.7 s/iter**，比单卡 batch4 慢 12 倍——因为它每步都要在卡间
gather `[8,19,128³]` 的输出。

要真正用满两张卡，需要 Linux + NCCL 环境，或手工实现梯度 allreduce + 同步 BN。

## 训练产物

`model/<tag>/` 下：

- `model_best.pth` — 验证集 mean Dice 最好的权重（**无 `module.` 前缀**）
- `model_last.pth` — 最近一次，用于 `--resume`
- `train.jsonl` — 每轮 loss、耗时、显存、每段 Dice
- `run_meta.json` — 超参与最佳指标

注意：单个 checkpoint 约 320MB，脚本默认只保留 best 和 last，不会堆 20 个。

### 权重不能单独用

`.pth` 里只有张量，复现结果还依赖四件事，必须一起固化：

1. 输入通道顺序 `[airway, artery, vein, lobe×6]`（共 9 通道）
2. 各向同性重采样到 128³
3. lobe one-hot 6 类（含背景）
4. 段编号约定 1–3 右上叶 / 4–5 右中叶 / 6–10 右下叶 / 11–14 左上叶 / 15–18 左下叶

## 数据标签体系（已实测验证）

- `lungsegment.nii.gz`：1–18 段齐全，int16，与 `lobe.nii.gz` 的对应关系 100% 一致（0 个不一致体素）
- `lobe.nii.gz`：1–5
- `airway/artery/vein/interseg.nii.gz`：二值 0/1，其中 `interseg` 训练时不使用
- **没有 CT 图像**——模型输入是解剖掩膜，不是 CT

## 常见坑

- 每个 zip 带 `__MACOSX/` 垃圾条目，解压必须过滤（`extract.py` 已处理）
- 5 个分卷**不是**按 train/val/test 切分的（实测 124/12/24 混装），划分必须按 `lung3d.csv`
- 官方 `models/pretrained_template_weights.pth` 未随仓库发布；本脚本不加载它，
  靠 `TemplateGenerator.vec` 自身可学习来收敛
- 官方 `prediction_lbav.py` 读 `lungsegment.nii.gz` 算 bbox 并反推肺叶，**无法用于新病例**；
  新病例需改为「肺掩膜算 bbox + 真实肺叶分割」后复用 `transforms` 链
