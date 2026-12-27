<!-- weights-license-note -->
> **权重许可**：本目录下的模型权重（`weights.pth` 及 `weights.pth.part01~07`）与配套模型文件**不适用**根目录的 MulanPSL-2.0，仅免费授权学术研究、教学与个人学习使用；商业使用（含医疗器械、收费服务、闭源集成等）需另行取得授权，详见 [WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md)。

# lungsegment_v1 — 18 肺段分割模型（ImPulSe / LBAV）

本目录是 Lung3D 使用的 18 肺段分割模型权重与配置，**权重已分卷**（Gitee 社区版单文件
上限 50MB，原始 `weights.pth` 为 308MB，切成 7 卷）。

## 一、先合并权重

```bash
python merge_weights.py
# 或用 shell：
# cat weights.pth.part* > weights.pth
```

`merge_weights.py` 会按 `weights.parts.json` 顺序拼回并校验 MD5：

| 项 | 值 |
|---|---|
| 合并后大小 | 323,141,463 字节（308.2 MB） |
| MD5 | `1d20d70371b21bbb765b049eadbd69b9` |
| 分卷 | 7 个（part01~06 各 45MB，part07 38.2MB） |

校验不过说明下载时某卷损坏，重新拉一次即可。

## 二、模型概要

| 项 | 值 |
|---|---|
| 结构 | ImPulSe（3D 医学分割网络，LBAV 配置） |
| 参数量 | 80.77 M |
| 训练 run | `lbav_20261026_010814`，第 99 epoch（共 100） |
| 训练/验证 | 559 / 80 例 |
| 输入 | 9 通道：(airway, artery, vein) + 6 类肺叶 one-hot，重采样到 128³ |
| 输出 | 19 类：0 背景 + 1~18 肺段 |
| 滑窗 | 64³ / 步长 32³（显存不足时用） |
| 验证集平均 Dice | **0.8847** |
| 测试集平均 Dice | **0.8945**（160 例，128 分辨率） |

### 每段 Dice（测试集）

| 段 | Dice | 段 | Dice |
|---|---|---|---|
| RS1 | 0.8934 | LS1+2 | 0.9437 |
| RS2 | 0.9128 | LS3 | 0.9107 |
| RS3 | 0.9290 | LS4 | 0.8380 |
| RS4 | 0.9195 | LS5 | 0.8761 |
| RS5 | 0.9247 | LS6 | 0.9530 |
| RS6 | 0.9528 | LS8 | 0.9133 |
| RS7 | 0.8464 | LS9 | 0.8119 |
| RS8 | 0.9058 | LS10 | 0.8949 |
| RS9 | 0.8135 | — | — |
| RS10 | 0.8611 | — | — |

最弱的是 RS9 / LS9（外基底段）和 RS7（内基底段）——这几个段体基底部相互紧邻、
界面短，属于已知难点，不是训练不充分。

## 三、两个必须遵守的约定

### 1. 肺叶编号顺序不能改

模型输入的第 4~9 通道是 6 类肺叶 one-hot，编号必须在训练时一致：

| 肺叶 | 编号 |
|---|---|
| （背景） | 0 |
| 右肺上叶 | 1 |
| 右肺中叶 | 2 |
| 右肺下叶 | 3 |
| 左肺上叶 | 4 |
| 左肺下叶 | 5 |

顺序错会表现为"18 段整体错位"，看起来像左右反了。

### 2. 数组轴序必须是 (z, y, x)

训练缓存用 SimpleITK 读盘，数组是 `(z, y, x)`；而管线里掩膜常用 nibabel 读，是
`(x, y, z)`，两者互为转置。**直接把 nibabel 数组喂进模型，等于把整个体数据转置后推理。**

实测后果（这正是历史上"肺段区域全错、一个段跑到左右肺好几处"的根因）：

| 数据 | 轴序错误 | 轴序正确 |
|---|---|---|
| 官方原始分辨率病例 | 跨叶 19.8% | 1.9% |
| 自家病例 | 跨叶 19.3% | 2.3% |

坑在于：拿已经切好的 128³ 立方体验证是**验不出来**的，三个维度相等时转置近似幂等，
Dice 照样 0.97。必须用真实分辨率的病例验证。

判据：跨叶体素 ≤3%、对侧肺 0%、每段 1 个大连通块。

## 四、加载与自检

最省事的方式是直接跑本目录的 `load_model.py`，它会自己定位仓库里的 `train/code`，
不依赖训练机的任何绝对路径：

```bash
python load_model.py            # 加载并校验（CPU）
python load_model.py --cuda     # 放到 GPU
python load_model.py --check    # 只校验 weights.pth 的 MD5
python load_model.py --rebuild  # 先合并分卷再加载
```

实测输出（2026-11-02）：

```
权重来源：分卷内存拼接（7 卷），323141463 字节
MD5 校验通过：1d20d70371b21bbb765b049eadbd69b9
模型结构：TIm(ImPulSe + TemplateGenerator)，参数 80.76 M
加载成功：180 个张量全部对上，模型可直接推理。
```

`load_model.py` 没有拼出 `weights.pth` 也能跑：它把 7 个分卷在内存里接起来直接喂给
`torch.load`，省掉一次 308MB 的落盘。

### 在自己工程里加载

要点是把 `<repo>/train/code` 放进 `sys.path`，因为 `train_lbav.py` 用的是
`from models.tim import ...` 这种平铺导入：

```python
import sys, torch
sys.path.insert(0, r"<repo>/train/code")      # 里面是 configs/ models/ utils/

from configs import lbav_config as cfg
from models.tim import ImPulSe, ImPulSeDecoder, TIm, TemplateGenerator
from models.resnet18 import ResNet3d18Backbone

enc = ResNet3d18Backbone(**cfg.enc_cfgs)
net = TIm(ImPulSe(enc, ImPulSeDecoder(**cfg.dec_cfgs), ImPulSeDecoder(**cfg.cor_cfgs)),
          TemplateGenerator(**cfg.gen_cfgs))

w = torch.load("weights.pth", map_location="cpu", weights_only=False)
state = {k.replace("module.", ""): v for k, v in w.get("model", w).items()}
net.load_state_dict(state)
net.eval()

# 输入按 (z, y, x) 组织：3 个结构通道 + 6 个肺叶 one-hot
# 都先按肺部 bbox 裁剪，再最近邻重采样到 128^3
```

注意 `train/scripts/train_local.py` 里 `ROOT` 硬编码为 `E:/lung3d_train`（训练机路径），
换机器训练时改那一行或设环境变量后替换，不要直接 import 它当库用。

还有一个导入顺序的坑：**必须先 import torch，再 import nibabel / SimpleITK / VTK**，
否则 Windows 上会 `[WinError 1114] c10.dll 初始化失败`。

## 五、文件清单

| 文件 | 说明 |
|---|---|
| `weights.pth.part01~07` | 权重分卷，合并见第一节 |
| `weights.parts.json` | 分卷清单（每卷大小 + MD5） |
| `merge_weights.py` | 合并 + 校验脚本 |
| `config.json` | 模型/预处理配置（通道、分辨率、滑窗、肺叶映射） |
| `label_map.json` | 18 段编号与中文名（RS1~RS10、LS1+2、LS3~LS6、LS8~LS10） |
| `metrics.json` | 验证集每段 Dice |
| `test_eval.json` | 测试集（160 例）每段 Dice 与体积偏差 |
| `run_meta.json` | 训练超参（100 epoch、batch 4、lr 1e-3、559/80 例） |
| `train.jsonl` | 逐 epoch 训练日志 |

注意 **左肺没有 S7**（左下叶内基底段缺如），左上叶尖后段 S1+S2 合并为 `LS1+2`，
所以模型输出 16~18 对应的是 S8/S9/S10，不是 S7/S8/S9。

训练与预处理代码见仓库 `train/` 目录。
