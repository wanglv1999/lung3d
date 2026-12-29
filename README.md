# Lung3D 肺CT三维重建与查看软件

针对肺薄层 CT 的**三维重建**与**3D 查看**工具集，包含两套软件：

1. **分割重建软件**（`lung3d_reconstruct.py`）：TotalSegmentator(`lung_vessels`) 自动分割肺动脉/肺静脉/气管（气道壁不再输出），MONAI RetinaNet(LUNA16) 检测肺结节（含肺外误检过滤），合并为统一标签体数据 `combined.nii.gz` 并自描述结构标注；可选做肺叶五叶分割、血管细径化（骨架重建），导出每个结构的 STL/OBJ 与体积报告，可另出小程序上传包。
2. **3D 查看器**（`lung3d_local_view.py` + `web/`）：浏览器端 Three.js 查看器，支持缩放/旋转/平移、结构勾选显隐、透明度、CT 外壳、截图与自动旋转。

此外还附带：

- **Web 后端**（`lung3d_api.py`，FastAPI）：上传已分割的 nii.gz / 病例 zip，提取各结构 GLB 网格供网页/小程序展示，并支持微信小程序码与二维码。
- **网页版查看器**（`web/`）：Three.js 实现的浏览器端 3D 查看器。
- **微信小程序**（`miniprogram/`）：小程序端 3D 查看页面。
- **MONAI 结节模型**（`monai_nodule/`）：LUNA16 预训练 RetinaNet 模型 bundle（Apache-2.0，来自 MONAI）。

---

## 桌面端（2026-12 起推荐 Web 入口）

两个 Qt 程序保留可用，但日常建议走浏览器：

- 重建：双击 `run_console.bat`（`lung3d_console.py`，浏览器参数面板 + 实时日志 + 进度）
- 查看：把病例目录拖到 `run_viewer_web.bat` 上（`lung3d_local_view.py`，Three.js 渲染）

好处：分发不再依赖 PySide6（LGPL），断网可用，患者数据不出本机。
细节、缓存位置与回退方式见 `MIGRATION_TO_WEB.md`。
Ubuntu（双系统）从零重装整套环境见 `UBUNTU_REBUILD.md`。

---

> **关于本仓库**：这是一个**已脱敏的备份副本**。所有患者姓名、病案号、生产服务器
> IP 与域名、微信 AppID、本机用户目录路径均已替换为占位符（`XX` / `Patient A` /
> `YOUR_SERVER_IP` / `your-domain.example.com` / `wxYOUR_APPID_HERE` / `USERNAME`）。
> 仓库中**不包含**任何 DICOM 影像、重建产物与 `.env` 密钥文件。
> 18 肺段模型权重包含在内，但受 Gitee 单文件 50MB 限制做成了 **7 个分卷**，
> 位于 `models/lungsegment_v1/`，拼回方法见该目录的 `README.md`（附 MD5 校验）。
> 训练与推理代码在 `train/`。
> 直接克隆后需自行填写配置才能真正跑起来，见 `server/.env.example`。
> **新电脑部署请先读 [`INSTALL.md`](INSTALL.md)**——只 clone 代码缺 8.5 GB 依赖与权重，跑不起来。

## 目录结构

```
.
├── lung3d_reconstruct.py     # 软件一：分割重建批处理脚本（核心引擎）
├── lung3d_console.py         # 软件一：重建控制台（浏览器界面，推荐）
├── lung3d_console_worker.py  # 控制台的执行端（子进程）
├── lung3d_local_view.py      # 软件二：本地网页查看器
├── legacy/                   # 已退役的 Qt 程序（viewer3d.py / lung3d_gui.py）
├── lung3d_api.py             # Web 后端（FastAPI）
├── view_scene.py             # 3D Slicer 查看脚本（可选）
├── run_lung3d.bat            # 一键启动重建（命令行版）
├── run_console.bat           # 一键启动重建控制台
├── run_viewer_web.bat        # 一键启动网页查看器（可拖病例目录）
├── run_web.bat               # 一键启动 Web 后端
├── view_in_slicer.bat        # 一键在 3D Slicer 中查看
├── requirements.txt          # 完整依赖（含 torch / TotalSegmentator / MONAI）
├── requirements-web.txt      # Web 后端轻量依赖（无 GPU 推理）
├── Dockerfile                # 微信云托管镜像（仅 Web）
├── wx_config.example.json    # 微信小程序码配置模板（真实配置放 wx_config.json，勿提交）
├── monai_nodule/             # MONAI 肺结节检测模型 bundle
│   ├── models/               #   model.pt / model.ts 预训练权重
│   ├── configs/              #   训练/推理/评估配置
│   └── scripts/              #   MONAI bundle 脚本
├── web/                      # 网页版 3D 查看器（Three.js）
├── miniprogram/              # 微信小程序端
├── deploy/                   # 云托管/镜像部署脚本
├── deploy/                   # 云托管/镜像部署脚本
├── publish/                  # 一键发布工具（重建 → 改名 → 上传 → 出二维码）
└── server/                   # 服务器部署：docker-compose / .env 模板 / 病例备份脚本
```

## 环境要求

- Windows 10/11，Python 3.12
- 推荐 CUDA 12.x GPU（CPU 也可运行，速度较慢）
- 3D 查看器需要显卡支持 OpenGL

## 安装

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PyTorch CUDA 版请按注释单独安装（见 `requirements.txt` 顶部说明），例如：

```bat
.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

首次运行 TotalSegmentator 会自动下载模型权重；MONAI 结节权重已含于 `monai_nodule/models/`。

## 使用

### 1. 分割重建（软件一）

推荐使用浏览器控制台（不依赖 Qt）：

```bat
run_console.bat
```

在页面里选择输入路径（DICOM 目录 / NIfTI 文件 / 含多病例的父目录均可）、输出目录，
设置推理设备、快速模式、结节分数阈值等参数后点击「开始处理」，实时查看日志与进度。

命令行批处理方式同样支持：

```bat
run_lung3d.bat --input D:\病例\case01 --output .\output
run_lung3d.bat --input D:\全部病例 --output .\output --device cuda --nodule-score 0.3
```

常用选项：

| 参数 | 说明 |
|---|---|
| `--input` | DICOM 目录 / NIfTI 文件 / 父目录 |
| `--output` | 输出根目录（默认 `lung3d_output`） |
| `--device` | `cuda` 或 `cpu` |
| `--fast` | TotalSegmentator 快速模式（省显存） |
| `--no-nodules` | 跳过肺结节检测 |
| `--nodule-score` | 结节检测分数阈值（默认 0.3） |
| `--nodule-model` | MONAI 结节模型目录（默认 `monai_nodule`） |
| `--lobes` | 追加肺叶五叶分割（1.5mm 精细模型，标签 6~10） |
| `--lobes-fast` | 肺叶改用 3mm 模型（快，边界精度略低） |
| `--vessel-refine` | 血管细径化（骨架重建），输出 `refined/combined.nii.gz` |
| `--vessel-delta` | 细径化统一削薄量 mm（默认 0.30） |
| `--vessel-frac` | 肺门起内 1/frac 范围全保留（默认 0.33） |
| `--vessel-rmax` | 外周要求的最小半径 mm（默认 2.5） |
| `--vessel-rmin` | 分支平均半径低于此值整条省略 mm（默认 1.5，即直径 3.0mm） |
| `--upload-pack` | 生成小程序上传包 `upload/`（仅动脉/静脉/气管/结节） |

输出结构（每个病例一个 `case_XXX_名称/` 目录）：

```
case_001_case01/
├── ct.nii.gz                 # 转换后的 CT
├── combined.nii.gz           # 统一标签体数据：1肺动脉 2肺静脉 3气管 5结节
│                             #   （开 --lobes 时另有 6~10 肺叶）；4 号气道壁已不再输出
├── labels.json               # 结构标注：label/key/中文名/配色/role（查看端不再内置名称）
├── refined/combined.nii.gz   # 仅 --vessel-refine：血管细径化版（与原版并存）
├── report.json               # 各结构体积(cm³) + 结节列表 + 细径化/肺叶明细
├── seg_totalseg/             # TotalSegmentator 输出（*.nii.gz）
├── seg_lobes/                # 仅 --lobes：肺叶模型输出（*.nii.gz，含未用到的器官）
├── upload/                   # 仅 --upload-pack：小程序上传包
│   ├── original/combined.nii.gz     # 4 标签（1/2/3/5）
│   ├── refined/combined.nii.gz      # 4 标签，血管为细径化版
│   ├── lung3d_upload_original.zip   # 直接发到小程序/网页端
│   ├── lung3d_upload_refined.zip
│   └── labels.json
└── mesh/                     # 各结构 STL/OBJ 三维模型
```

### 2. 3D 查看器（软件二）

```bat
run_viewer_web.bat                            # 弹出文件对话框
run_viewer_web.bat D:\output\case_001_case01  # 直接打开病例目录
run_viewer_web.bat D:\xxx\combined.nii.gz     # 或单个分割文件
```

操作说明：

- 左键旋转 / 中键平移 / 右键或滚轮缩放
- 复选框切换显示：肺动脉 / 肺静脉 / 气管 / 肺结节 / 肺叶 / CT 体渲染（名称读自 labels.json）
- 点击 3D 对象 = 选中；快捷键 `H` 隐藏选中、`U` 全部显示
- `r` 复位视角 / `s` 截图 / `a` 自动旋转
- 右侧面板可调重建精度、透明度、CT 窗宽窗位预设

### 3. Web 后端 / 网页查看 / 微信小程序

```bat
run_web.bat
```

启动后：

- 网页版：打开 `http://localhost:8000`，上传 nii.gz 或病例 zip 即可在线查看 3D。
- 接口：`POST /api/process`、`GET /api/case/{id}`、`GET /api/mesh/{case_id}/{name}.glb`、`GET /api/cases`。
- 微信小程序码：将真实 `appid/secret` 写入 `wx_config.json`（模板见 `wx_config.example.json`），调用 `GET /api/wxacode?case=<id>`。**请勿把真实密钥提交到 git。**

## 3D Slicer 微调

自动分割结果可在 [3D Slicer](https://slicer.org) 中微调（需安装 TotalSegmentator 扩展）。`view_in_slicer.bat` 提供一键查看脚本（`view_scene.py`），加载 CT 与 STL 模型。

## 常见问题

- **显存不足**：重建时加 `--fast`，或将 `--device cpu`。
- **查看器白屏**：更新显卡驱动，确保 OpenGL 3.2+。
- **Web 上传超时**：大 nii.gz 请先压缩为病例 zip 再上传。

## 版权与许可

- 本工程代码与文档采用 [木兰宽松许可证，第 2 版（MulanPSL-2.0）](LICENSE) 许可：可自由使用、修改与分发（含商业用途），再分发时须保留许可证副本与版权声明。
- `models/lungsegment_v1/` 下的模型权重（`weights.pth` 及 `weights.pth.part01~07`）与配套模型文件**不适用** MulanPSL-2.0，单独适用 [WEIGHTS_LICENSE.md](models/lungsegment_v1/WEIGHTS_LICENSE.md)：仅免费授权学术研究、教学与个人学习使用，商业使用需另行取得作者授权。
- `monai_nodule/` 为 MONAI 官方 bundle，遵循 Apache-2.0 许可（见其 `LICENSE` 与 `docs/README.md`），模型训练基于 LUNA16/LIDC-IDRI 公开数据集。
- TotalSegmentator 有其自身许可要求（学术用途免费，商用需许可），请自行确认。

<!-- github-mirror-note -->
> **GitHub 镜像说明**：本仓库由作者私有源仓库每日自动同步，公开访问以本仓库为准。为控制体积，`models/lungsegment_v1/weights.pth.part01~07`（308 MB 肺段权重）不在代码历史中，改由 [Releases](https://github.com/wanglv1999/lung3d/releases/tag/models-lungsegment-v1) 托管：克隆后执行 `python models/lungsegment_v1/fetch_weights.py` 下载并校验（加 `--merge` 可直接合并出 `weights.pth`）。
