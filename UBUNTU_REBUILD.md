# Lung3D 肺 CT 三维重建软件 —— 整体说明与 Ubuntu 重建指南

> 写于 2026-12-15。读者：需要在 Ubuntu（双系统）里用 WorkBuddy 从零重装这套软件的后续会话。
> 对应代码：`https://gitee.com/wlv2026/lung3d`（branch `main`，以最新提交为准）。

---

## 0. 一页速览

**它是什么**：把肺薄层 CT（DICOM 序列）一键变成三维结构，并在浏览器里查看的一套本地软件。

**能出什么**：肺动脉、肺静脉、气管；可选五个肺叶、18 个肺段、血管细径化；肺结节（MONAI 检测）；
每个结构各自的 STL/OBJ 网格、体积报告、网页查看用的 GLB 网格。

**怎么用（Windows 现状，全部不依赖 Qt）**：

| 目的 | 入口（Windows） | 实际文件 |
|---|---|---|
| 重建（调参 + 实时日志） | `分割重建（Lung3D）.bat` / 安装目录 `run_console.bat` | `lung3d_console.py` |
| 浏览器 3D 查看 | `查看三维重建（Lung3D）.bat` / `run_viewer_web.bat` | `lung3d_local_view.py` |
| 重建 + 归档 + 上传 + 二维码 | `肺结节发布到手机（拖DICOM文件夹）.bat` | `publish/lung3d_publish.py` |
| 纯命令行重建 | `run_lung3d.bat` | `lung3d_reconstruct.py` |
| Web 后端（云/本地 HTTP 服务） | `run_web.bat` | `lung3d_api.py` |

**技术栈**：Python 3.12 + PyTorch（CUDA 12.8）+ TotalSegmentator + MONAI RetinaNet + VTK/trimesh/skimage 网格化
+ FastAPI + Three.js（浏览器渲染，前端资源全在仓库里，断网可用）。

**界面已从 Qt（PySide6）整体迁到浏览器**（2026-12-11 改，12-14 清完）。旧 Qt 程序在 `legacy/`，依赖已卸载，
按 `requirements.txt` 装出来的环境里没有 Qt。

**本机 Windows 现状（Ubuntu 侧要拷数据的来源）**：

| 位置 | 内容 | 大小 |
|---|---|---|
| `C:\Users\<Windows用户名>\AppData\Local\Programs\Lung3D\` | Windows 安装目录（源码 + `.venv` + 权重） | `.venv` 6.0 GB、其余约 2.6 GB |
| `…\Lung3D\totalseg_weights\` | TotalSegmentator 权重（7 个 Dataset） | 1.6 GB |
| `…\Lung3D\monai_nodule\models\model.pt` | 肺结节检测权重 | 160 MB |
| `E:\lung3D\03_模型\lungsegment_v1\` | 肺段模型（自训，weights.pth + config.json + label_map.json） | 323 MB |
| `E:\lung3d_publish\` | 发布工作区：`out_*` 重建产物、`archive\<姓名>\` 归档、`logs\` | — |
| `E:\lung3d_testdata\DICOM\` | 一个可用的测试 DICOM 病例 | 399 MB |
| `E:\lung3d_git\` | Gitee 仓库的本地镜像（604 MB，含仓库全部内容） | 604 MB |
| `%LOCALAPPDATA%\Lung3D\local_view\` | 网页查看器缓存（源病例重新网格化后的 GLB） | 每例约 50–100 MB |

**硬件**：本机 2 × NVIDIA Quadro RTX 6000（24 GB 显存）；Windows 驱动 582.08（CUDA 13.0），
torch 用 cu128 轮子。Ubuntu 需要等价或更新的 NVIDIA 驱动（能跑 CUDA 12.8 即可）。

---

## 1. 系统组成

| 模块 | 文件 | 说明 |
|---|---|---|
| 重建引擎（核心） | `lung3d_reconstruct.py` | DICOM→NIfTI；TotalSegmentator(`lung_vessels`)；MONAI 结节；可选肺叶/肺段/细径化；合并 `combined.nii.gz`；导出网格与报告；写 `labels.json` 自描述标注 |
| 血管细径化 | `lung3d_vessels.py` | 骨架重建、按肺门距离分级剪枝 |
| 肺叶 | `lung3d_lobes.py`（+ TotalSegmentator `total` 任务） | 五叶标签 6–10 |
| 肺段 | `lung3d_segments.py` | 18 肺段，自训模型（见 §4 权重） |
| 结节/GGO | `lung3d_ggo.py`、`lung3d_lesions.py`、`monai_nodule/` | MONAI bundle `lung_nodule_ct_detection` v0.6.10 |
| 网格导出 | `lung3d_mesh_export.py`、`lung3d_mesh_vtk.py`、`lung3d_export_implicit.py`、`lung3d_pack_data.py` | STL/OBJ/GLB、中心线包、隐式曲面包 |
| 桌面控制台 | `lung3d_console.py` + `lung3d_console_worker.py` + `localui/` | 浏览器表单；子进程跑重建；SSE 日志/进度；目录选择器；停止/强制停止 |
| 网页查看器 | `lung3d_local_view.py` + `web/` | 本地缓存病例 → 起 FastAPI → 浏览器 three.js 渲染 |
| Web 后端 | `lung3d_api.py`、`Dockerfile`、`requirements-web.txt`、`deploy/`、`server/` | 上传包→GLB、病例 API、二维码/小程序码；可独立部署到云端 |
| 小程序 | `miniprogram/` | 微信小程序端（已较少用；扫码走网页为主） |
| 发布 | `publish/lung3d_publish.py`（仓库版，已跨平台） | 重建 → 按患者姓名归档 → 打包上传 → 二维码；`--dry-run` 只到打包 |
| 胸廓重建（另一套） | `chest/` | 独立软件，与肺这套不共用代码，本说明不涉及 |
| 旧 Qt 程序（退役） | `legacy/viewer3d.py`、`legacy/lung3d_gui.py` 等 | 停用；回退时才装 PySide6 |
| 训练 | `train/`、`models/lungsegment_v1/`（配置在仓库、权重要拷） | 肺段模型训练代码 |

### 数据流

```
DICOM 目录 / .nii.gz
   ↓ lung3d_reconstruct.py（输入转换 ct.nii.gz）
   ↓ TotalSegmentator(lung_vessels)       → 肺动脉 / 肺静脉 / 气管（label 1/2/3）
   ↓ MONAI RetinaNet                       → 结节（label 5、40+）
   ↓ [可选] --lobes / --segments / --vessel-refine
   → 病例目录：combined.nii.gz、labels.json、lesions.json、report.json、mesh/*.stl|obj、seg_totalseg/
   ├─→ lung3d_local_view.py：把 combined.nii.gz 重新网格化成 GLB（缓存）→ 浏览器查看
   ├─→ publish/lung3d_publish.py：打包 upload/*.zip → 上传服务器 → 出二维码 → archive/<姓名>/
   └─→ lung3d_api.py（可选）：本地/云端 HTTP 服务
```

---

## 2. 版本与依赖（Windows 实测值，2026-12-15）

Python **3.12.10**（3.13 未验证）。`requirements.txt` 已不含 PySide6。实际安装的关键包：

| 包 | 版本 | 用途 |
|---|---|---|
| torch / torchvision | **2.11.0+cu128** / 0.26.0+cu128 | 推理（CUDA 12.8 轮子） |
| TotalSegmentator | **2.18.0** | 器官/血管分割（自带 nnUNet） |
| monai | **1.6.0** | 结节检测（RetinaNet） |
| MONAI bundle | `lung_nodule_ct_detection` **0.6.10**（Apache-2.0） | 随 `monai_nodule/` |
| nibabel / SimpleITK / pydicom / itk | 5.4.2 / 2.5.6 / 3.x / 5.4+ | DICOM/NIfTI |
| vtk | 9.3.1 | VTK 网格引擎（`lung3d_mesh_vtk.py`，无 VTK 时回退 skimage） |
| scikit-image / scipy / numpy | 0.26.0 / 1.x / 2.5.2 | 网格化与形态学 |
| trimesh | 5.0.0 | 网格处理与 GLB 导出 |
| fastapi / uvicorn / python-multipart | 0.141.1 / 0.52.4 / — | 控制台、查看器、后端 |
| segno / Pillow | 1.6.6 / 12.3.0 | 二维码绘制、二维码叠字（**2026-12-15 已补进 requirements.txt**） |

TotalSegmentator 的任务许可（v2.18.0 内置任务表 `totalseg_info --list-tasks` 可查）：
`lung_vessels`、`total`、`lung_nodules` 等均为 **无需许可号**（Apache-2.0 开源使用）；只有 `coronary_arteries`、
`brain_structures` 等 18 个任务需要商业许可——本软件**没有用到**它们。`brain_aneurysm` 为 CC BY-NC 4.0。

---

## 3. 仓库里有什么、缺什么（Ubuntu 必须知道的边界）

Gitee 仓库（`main`，604 MB）包含：全部 `.py`、`web/`、`localui/`、`miniprogram/`、`legacy/`、`deploy/`、
`server/`、`publish/`、`train/`、`chest/`、`models/lungsegment_v1/`（配置与说明）、
`monai_nodule/{configs,docs,scripts,LICENSE}`、`requirements*.txt`、`Dockerfile`、各说明文档。

**仓库里没有、必须从 Windows 拷贝的 3 样权重**（合计约 2.1 GB）：

| 拷贝到（Ubuntu 工程内） | 来源（Windows） | 大小 |
|---|---|---|
| `~/Lung3D/totalseg_weights/`（整目录） | `C:\Users\<Windows用户名>\AppData\Local\Programs\Lung3D\totalseg_weights` | 1.6 GB |
| `~/Lung3D/monai_nodule/models/model.pt`（`model.ts` 可选） | `…\Programs\Lung3D\monai_nodule\models\` | 160 MB |
| `~/Lung3D/lung3d_train/model/lungsegment_v1/`（`weights.pth` + `config.json` + `label_map.json`） | `E:\lung3D\03_模型\lungsegment_v1\` | 323 MB |

**千万不要拷**：Windows 的 `.venv/`（含平台二进制，Linux 必须重建）、`runtime/`（Windows 嵌入式 Python 发行版）、
`__pycache__/`、`*.bak*`/`rollback_*`（历史备份）、病例 `.nii.gz` / `E:\lung3d_publish\archive\`（患者数据）。
`.bat` 全部是 Windows 专用，Ubuntu 上不用（对应 `python xxx.py` 即可）。

`totalseg_weights/` 内 7 个 Dataset 目录，作用对应关系：
`Dataset117_…` = lung_vessels（动脉/静脉/气管）；`Dataset297_…_total_3mm_…` = 裁切/肺叶快模型；
`Dataset291`~`295` = total 任务 5 部分（肺叶 1.5mm 精细模型用）；另有 `__MACOSX` 垃圾目录可忽略。
**肺段模型默认路径**在 `lung3d_segments.py` 里写死了几个候选（其中有 `E:\…` 的 Windows 路径），
Ubuntu 上请放到上面表格的 `lung3d_train/model/lungsegment_v1/`（会自动命中），或 `export SEG_MODEL_DIR=/绝对路径`。

---

## 4. Ubuntu 24.04 重建步骤

> 以下命令在 Ubuntu 终端执行；若用 WorkBuddy，可直接把 §10 的提示词交给它照着做。

### 4.1 系统前置

```bash
sudo apt update
sudo apt install -y git python3.12-venv python3.12-dev python3-tk xdg-utils
# 驱动：nvidia-smi 应能列出两张 RTX 6000；驱动版本需支持 CUDA 12.8+
# python3 --version 应为 3.12.x（Ubuntu 24.04 自带）
```

### 4.2 取代码并建虚拟环境

```bash
git clone https://gitee.com/wlv2026/lung3d.git ~/Lung3D
cd ~/Lung3D
python3.12 -m venv .venv
.venv/bin/python -m pip install -U pip
```

### 4.3 装 PyTorch（CUDA 12.8）与其余依赖

```bash
# 先装 torch：Linux 上用 PyTorch 官方 cu128 索引（约 3 GB 下载）
.venv/bin/pip install torch==2.11.0 torchvision==0.26.0 \
    --index-url https://download.pytorch.org/whl/cu128

# 再装其余（requirements.txt 里的 torch==2.11.0+cu128 已满足，不会重装）
.venv/bin/pip install -r requirements.txt
```

验证：

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
# 期望：2.11.0+cu128 True 2
```

> 国内如果下载慢，可在命令里加 `--extra-index-url https://mirrors.aliyun.com/pytorch-wheels/cu128/`
> （注意阿里云该镜像是否提供 Linux 轮子，若无就用官方源）。

### 4.4 从 Windows 分区拷三份权重

Ubuntu 里 Windows 盘一般在 `/media/<用户名>/…` 或手动挂载（NTFS 建议只读挂载）：

```bash
# 示例挂载点，按 `lsblk -f` 与文件管理器实际显示修改
WIN_C=/media/$USER/Windows      # C:\ 所在分区
WIN_E=/media/$USER/Data        # E:\ 所在分区
WIN_USER=你的Windows用户名       # 即 C:\Users\ 下的那个目录名

mkdir -p ~/Lung3D/totalseg_weights ~/Lung3D/monai_nodule/models \
         ~/Lung3D/lung3d_train/model/lungsegment_v1

cp -a "$WIN_C/Users/$WIN_USER/AppData/Local/Programs/Lung3D/totalseg_weights/." ~/Lung3D/totalseg_weights/
cp -a "$WIN_C/Users/$WIN_USER/AppData/Local/Programs/Lung3D/monai_nodule/models/."       ~/Lung3D/monai_nodule/models/
cp -a "$WIN_E/lung3D/03_模型/lungsegment_v1/."                                        ~/Lung3D/lung3d_train/model/lungsegment_v1/
```

（备选：不拷 `totalseg_weights`，首次运行 TotalSegmentator 会自动下载；但境内 GitHub 常不通，**建议拷贝**。
MONAI bundle 若下载，地址见 `INSTALL.md`。）

### 4.5 验证环境与模型发现

```bash
cd ~/Lung3D
.venv/bin/python -c "import lung3d_reconstruct as lr, os; \
  print(os.environ.get('TOTALSEG_WEIGHTS_PATH')); print(os.environ.get('TOTALSEG_HOME_DIR'))"
# 期望指向 ~/Lung3D/totalseg_weights 与 ~/Lung3D/totalseg

.venv/bin/python -c "import torch; import lung3d_segments as s; print(s.resolve_paths())"
# 期望 model_dir 命中 ~/Lung3D/lung3d_train/model/lungsegment_v1；没命中就 export SEG_MODEL_DIR=…
```

### 4.6 跑通一个病例

```bash
# 测试数据：把 E:\lung3d_testdata\DICOM 拷到 ~/lung3d_testdata/DICOM（或直接指向挂载路径）
.venv/bin/python lung3d_reconstruct.py --input ~/lung3d_testdata/DICOM \
    --output ~/lung3d_publish/out_test --device cuda
# 约 3–5 分钟；产物：~/lung3d_publish/out_test/case_001_xxx/{combined.nii.gz,labels.json,report.json,mesh/…}
```

### 4.7 启动三个界面

```bash
# 仓库已带 Linux 启动脚本（对应 Windows 的 .bat），首次可 chmod +x run_*.sh
# ① 重建控制台（浏览器界面；首次自动选端口并开浏览器）
./run_console.sh
#   等价于 .venv/bin/python lung3d_console.py；无桌面环境：./run_console.sh --no-open
#   自动化（不开浏览器）：LUNG3D_NO_BROWSER=1 ./run_console.sh

# ② 网页三维查看器（传病例目录或 .nii.gz；不传则弹选择框）
./run_viewer_web.sh ~/lung3d_publish/out_test/case_001_xxx
#   首次为每个病例生成 GLB 缓存（约 1 分钟，存 ~/.cache/Lung3D/local_view，见 §6）
#   查看器只监听 127.0.0.1，浏览器会自动打开带 ?case= 的地址

# ③ 命令行重建（等价 run_lung3d.bat）
./run_lung3d.sh --input ~/lung3d_testdata/DICOM --output ~/lung3d_publish/out_test --device cuda

# ④ 发布链预演（不上传）：仓库版 publish 已在 Linux 下适配了路径与中文字体
.venv/bin/python publish/lung3d_publish.py --dicom ~/lung3d_testdata/DICOM \
    --work ~/lung3d_publish --lung3d ~/Lung3D --dry-run --qr none
```

> `.sh` 以 **LF** 结尾（仓库 `.gitattributes` 已固定 `*.sh eol=lf`），从 Windows 编辑后请勿改成 CRLF。
> 不想用脚本也行，三条命令本身就是 `run_*.sh` 里那一行 `exec .venv/bin/python …`。

### 4.8 可选：Web 后端（Docker）

`server/docker-compose.yml` 与根目录 `Dockerfile` 是给云端部署用的（只用 `requirements-web.txt`，不需要 GPU/权重）。
Ubuntu 上装了 Docker 后可按 `deploy/README.md` 构建；与本地重建链路无关。

---

## 5. Windows 与 Ubuntu 的差异清单（改成 Linux 时逐条对照）

| 项 | Windows 现状 | Ubuntu 处理 |
|---|---|---|
| 启动脚本 | `*.bat` | 用仓库自带 `run_console.sh` / `run_viewer_web.sh` / `run_lung3d.sh` / `run_web.sh`（首次 `chmod +x run_*.sh`）；或直接 `.venv/bin/python lung3d_console.py` |
| `.venv` | 在安装目录内，Windows 二进制 | **必须新建**，不能拷 |
| `runtime/` | Windows 嵌入式 Python（打包版用） | 不需要 |
| 浏览器打开 | `webbrowser` / `os.startfile` | `xdg-open`（代码已分支处理）；无桌面用 `--no-open` |
| 文件夹选择框 | tkinter（`python3-tk`） | `sudo apt install python3-tk`；无 GUI 时直接给命令行参数 |
| 目录选择器 | 列出盘符 `C:\`… | 代码返回 `/`，从根目录逐级进；也可直接手填路径 |
| 肺段模型候选路径 | 含 `E:\…` 硬编码候选 | 用 `lung3d_train/model/lungsegment_v1/` 或 `SEG_MODEL_DIR` |
| 发布脚本 | 桌面版是旧 Windows 副本；**仓库 `publish/` 才是跨平台版** | 用 `publish/lung3d_publish.py`；工作目录默认 `~/lung3d_publish`，可用 `LUNG3D_WORK` 改 |
| 二维码中文字体 | 微软雅黑等 | 仓库版已带 Noto Sans CJK / WQY / 文泉驿候选；如缺字体 `sudo apt install fonts-noto-cjk` |
| 路径分隔符/大小写 | 不敏感 | Linux 区分大小写；命令行里用 `/` |
| 权限 | 普通用户 | 不要 `sudo` 跑应用（缓存会落到 `/root`） |
| 双 GPU | 支持 `LUNG3D_GPU_SPLIT`、`LUNG3D_LOBE_GPU` 分卡 | 相同环境变量可用；单卡可设 `CUDA_VISIBLE_DEVICES=0` |
| PySide6 | 已卸载，`legacy/` 保留 | 不需要装；除非要跑 `legacy/`（`pip install PySide6`，bat 换成 `.venv/bin/python legacy/viewer3d.py`，需桌面环境） |

---

## 6. 目录布局与缓存位置

```
~/Lung3D/                        # 工程（= 仓库 clone + 权重）
├── .venv/                       # Linux 虚拟环境（约 7–9 GB）
├── totalseg_weights/            # [拷] 1.6 GB
├── monai_nodule/models/model.pt # [拷]
├── lung3d_train/model/lungsegment_v1/  # [拷] 肺段 323 MB
├── web/  localui/  miniprogram/  legacy/  publish/  deploy/  server/  train/  chest/
└── …

~/lung3d_publish/                # 工作区（默认；`LUNG3D_WORK` 可覆盖）
├── out_YYYYMMDD_HHMMSS/case_001_<名字>/    # 重建产物
├── archive/<患者姓名>/<姓名>.nii.gz、.report.json、发布记录.json、二维码图
└── logs/                        # 发布日志

Linux 下按 XDG 规范落盘（不写进工程目录；Windows 对应 %LOCALAPPDATA%\Lung3D\…）：
  ~/.cache/Lung3D/local_view/<case_id>/     # 网页查看器缓存（源病例的 GLB 重网格化，只读源目录）
  ~/.local/state/Lung3D/console/            # 控制台子进程日志与临时配置
  ~/.config/Lung3D/totalseg/                # TotalSegmentator 用户级配置（config.json，统计关闭）
  ~/Lung3D/web_output/cases/                # lung3d_api 默认病例目录（CASE_ROOT 可改）
```

> 说明：代码按平台推缓存根——Windows 用 `LOCALAPPDATA`；Linux 用 `XDG_CACHE_HOME` / `XDG_STATE_HOME` / `XDG_CONFIG_HOME`（未设时取 `~/.cache`、`~/.local/state`、`~/.config`）。
> 病例的 `combined.nii.gz` 是源，查看器**只读**它；如果直接对源目录跑 `build_case` 会覆盖 `report.json`，
> 所以查看器另建缓存目录，切勿手动把缓存文件写回病例目录。

### 环境变量速查

| 变量 | 作用 | 常用值 |
|---|---|---|
| `CASE_ROOT` | `lung3d_api` 病例根目录 | 默认 `<repo>/web_output/cases` |
| `CASE_EXPIRE_DAYS` | 后端自动清理天数（≤0 不清理） | 本地查看器用 `0` |
| `TOTALSEG_WEIGHTS_PATH` | TotalSegmentator 权重目录 | 引擎自动设为 `<repo>/totalseg_weights`（存在时） |
| `TOTALSEG_HOME_DIR` | TS 配置目录（统计关闭） | 自动：Windows `%LOCALAPPDATA%\Lung3D\totalseg`；Linux `~/.config/Lung3D/totalseg` |
| `SEG_MODEL_DIR` | 肺段模型目录（含 `weights.pth`） | `~/Lung3D/lung3d_train/model/lungsegment_v1` |
| `CUDA_VISIBLE_DEVICES` | 选卡 | `0` / `1` |
| `LUNG3D_GPU_SPLIT` / `LUNG3D_LOBE_GPU` | 双卡并行策略 | 见代码 |
| `MESH_DS_FACTOR` | 网格降采样系数（越大越省内存、越粗） | 后端默认 2 |
| `MESH_CENTERLINE=0` / `MESH_IMPLICIT=0` | 关闭中心线/隐式曲面渲染，回退三角网格 | 默认 1 |
| `LUNG3D_WORK` / `LUNG3D_HOME` | 发布脚本的工作目录 / Lung3D 目录 | 默认 `~/lung3d_publish`、仓库目录 |
| `LUNG3D_NO_BROWSER` | 控制台不自动开浏览器（自动化） | `1` |
| `LUNG3D_API` / `WX_APPID` / `WX_SECRET` | 发布目标服务地址 / 小程序配置（可选） | 见 `wx_config.example.json` |
| `LUNG3D_CORS_ORIGINS`、`LUNG3D_QR_HOST_ALLOW` | 后端安全相关白名单 | 详见 `lung3d_api.py` 注释 |

其余 `LUNG3D_*` / `NODULE_*` / `LESION_*` / `MESH_*` 调参开关见代码顶部注释，Ubuntu 默认继承即可。

---

## 7. 最近变更（2026-12-11 ~ 12-15，Ubuntu 要跟上的）

1. **桌面端去 Qt（方案 C）**：新增 `lung3d_console.py`、`lung3d_console_worker.py`、`localui/`、`lung3d_local_view.py` 与两个 `.bat`；
   两个 Qt 程序移入 `legacy/`；`requirements.txt` 删除 `PySide6>=6.5` 并卸载；仓库根目录已无 Qt 文件。
2. **权重引导下沉到引擎**：原先只有 `lung3d_gui.py` 设 `TOTALSEG_WEIGHTS_PATH` 和关闭使用统计，现移入 `lung3d_reconstruct.py`
   顶部（控制台/发布/CLI 统一生效，Ubuntu 上靠这段自动发现 `totalseg_weights/`）。
3. **Linux 缓存根改用 XDG 路径**（2026-12-15）：查看器缓存 `~/.cache/Lung3D/local_view`、控制台运行文件 `~/.local/state/Lung3D/console`、TS 配置 `~/.config/Lung3D/totalseg`；Windows 行为不变。
4. **控制台/查看器修了几处 Linux 也会遇到的问题**：
   - SSE 读子进程输出改为按块 + `\r` 分隔（TotalSegmentator 进度条不再塞满管道），字节解码 UTF-8；
   - `/api/view` 返回带 `?case=` 的完整地址；
   - 查看器支持拖父目录（自动下钻到最新 `case_*`）；
   - 本地查看缓存按「源大小 + mtime」判断新旧，`--rebuild` 强制重建。
5. **requirements.txt 补齐** `segno>=1.6`、`Pillow>=10`（发布脚本画二维码/叠字用，之前漏声明）。
6. **新增 Linux 启动脚本** `run_console.sh`、`run_viewer_web.sh`、`run_lung3d.sh`、`run_web.sh` 与 `.gitattributes`（`.sh` 强制 LF）。
7. 文档：`README.md`、`INSTALL.md`、`MIGRATION_TO_WEB.md`、`legacy/README.md`，以及本文件。
8. Gitee 已同步（最近一次 `sync:` 提交包含以上全部）。

---

## 8. 实测耗时与资源（Windows，供 Ubuntu 预估）

| 场景 | 数据 | 耗时 |
|---|---|---|
| 命令行重建（默认：无肺叶/细径化） | 373 层，S60 | 213 s |
| 控制台重建（同病例） | 373 层 | 259 s |
| 网页查看器首次缓存（重新网格化） | 6 个结构 | 47 s |
| 网页查看器首次缓存 | 11 个结构（含 5 肺叶） | 59 s |
| 发布链 dry-run（带肺叶+细径化+肺段） | 373 层 | 480 s（其中网格导出约 80 s） |
| 单病例磁盘占用 | 无肺叶 ~120 MB；含肺叶/肺段/细径化 1–2 GB | — |

显存：`lung_vessels` + 结节检测总计约 13 GB（24 GB 卡一张够用；`--fast` 或 `--device cpu` 可降但慢很多）。
内存：建议 32 GB 起。

---

## 9. 常见问题（Ubuntu）

- **导入报错 `c10.dll` / `WinError 1114`**：Windows 特有（ITK 与 torch 的 DLL 顺序）。Linux 一般不会遇到；
  引擎顶部已先 `import torch` 做了保护。
- **TotalSegmentator 报 `Download of … failed`**：没拷 `totalseg_weights/` 且 GitHub 不通。按 §4.4 拷过来。
- **肺段报「找不到模型」**：`weights.pth` 没在默认候选目录，或 `SEG_MODEL_DIR` 没设。按 §4.5 验证。
- **查看器打开是上传页面/空白**：要带 `?case=<case_id>`（直接运行 `lung3d_local_view.py` 会自动拼好；自己记 URL 时别丢）。
- **浏览器/无桌面环境**：`--no-open` / `LUNG3D_NO_BROWSER=1`；查看器仍需在本机 loopback 访问（只监听 127.0.0.1）。
- **`import PySide6` 报错**：这是预期的（已移除）；只有跑 `legacy/` 才需要装。
- **显存不足**：`--fast`、`--device cpu`、或只跑单卡 `CUDA_VISIBLE_DEVICES`；后端可用 `MESH_DS_FACTOR` 调低网格精度。
- **模块导入顺序**（如自己写脚本）：先 `import torch`，再 `import SimpleITK/vtk`。

---

## 10. 给 Ubuntu 里 WorkBuddy 的提示词（可直接粘贴）

```
我在 Ubuntu 上从零重装 Lung3D（肺 CT 三维重建 + 浏览器查看器）。
代码仓库：https://gitee.com/wlv2026/lung3d （main 分支）。仓库里有 README.md、INSTALL.md、
MIGRATION_TO_WEB.md、UBUNTU_REBUILD.md，请先读 UBUNTU_REBUILD.md 再动手。

目标目录 ~/Lung3D，Python 3.12 虚拟环境重建，绝对不要从 Windows 拷贝 .venv 或 runtime。
需要我从 Windows 分区拷贝的权重在这三处（挂载点请自己确认）：
  totalseg_weights/ (1.6G)、monai_nodule/models/model.pt、肺段 weights.pth (E:\lung3D\03_模型\lungsegment_v1)

按 UBUNTU_REBUILD.md §4 顺序执行：
1) 检查 nvidia-smi / python3.12 / git / tk；2) clone + venv；
3) 装 torch 2.11.0+cu128（官方 cu128 索引）与 requirements.txt；
4) 拷三份权重到文档指定位置；5) 运行文档 §4.5 的发现性验证；
6) 用 E:\lung3d_testdata\DICOM（拷贝或挂载路径）跑通一次重建；
7) 启动控制台和查看器各验证一次；8) 跑 publish --dry-run --qr none。
每步报告实际输出与错误；遇到路径/编码/驱动问题先按 UBUNTU_REBUILD.md §5、§9 处理再问我。
未经我确认不要上传任何患者数据到远程服务器。
```

---

## 11. 合规与数据安全提醒

- **患者数据**：`combined.nii.gz`、`ct.nii.gz`、`archive/`、测试 DICOM 都含患者姓名/影像，属敏感个人信息。
  拷贝到 Ubuntu 仅限本人工作机；上传到服务器 / 给第三方前必须脱敏并获得授权；`publish` 默认只出网页二维码，
  上传的是打包后的 `upload/*.zip`（含影像衍生数据），`--dry-run` 可只到打包。
- **开源许可**：TotalSegmentator（Apache-2.0，骨/全部等任务）与 `lung_vessels` 在本版本无需商业许可；
  MONAI bundle Apache-2.0；PySide6 已从依赖移除（仅在 `legacy/` 保留，闭源分发时不要携带 Qt 或需做 LGPL 合规）。
  肺段模型为自训权重（自研数据），商用前建议确认训练数据授权。
- **不要提交** `wx_config.json`（AppSecret）、`.venv`、权重目录（仓库已排除）。

---

## 12. 关键文件索引

| 文件 | 角色 |
|---|---|
| `README.md` | 功能与使用总览 |
| `INSTALL.md` | Windows 新机部署、权重下载地址、常见问题 |
| `MIGRATION_TO_WEB.md` | 去 Qt 改造说明、缓存机制、功能差异 |
| `UBUNTU_REBUILD.md` | 本文件（Ubuntu 重建指南） |
| `legacy/README.md` | 旧 Qt 程序如何回退 |
| `lung3d_reconstruct.py` | 重建引擎（顶部有环境变量引导） |
| `lung3d_console.py` / `lung3d_console_worker.py` / `localui/` | 浏览器控制台 |
| `lung3d_local_view.py` / `web/` | 浏览器 3D 查看器 |
| `lung3d_api.py` / `Dockerfile` / `server/` / `deploy/` | Web 后端与云部署 |
| `publish/lung3d_publish.py` | 发布（重建→归档→上传→二维码，仓库版已跨平台） |
| `lung3d_segments.py` | 肺段模型加载（`SEG_MODEL_DIR`） |
| `requirements.txt` / `requirements-web.txt` | 完整依赖 / 后端轻量依赖 |
