# 在新电脑上部署 Lung3D

**只 clone 代码是跑不起来的。** 仓库里只有源码（约 1 MB），刻意排除了依赖和模型权重，
因为它们合计约 **8.5 GB**。本文说明缺哪些、从哪来、怎么补。

---

## 一、先明确你要跑哪一部分

| 目标 | 需要的东西 | 大约体积 |
|---|---|---|
| 只想改代码 / 看逻辑 | 仓库代码 | 1 MB |
| 跑 Web 后端（看已有病例） | 代码 + Docker | 1 MB + 镜像 |
| 跑完整重建（DICOM → 三维） | 代码 + 依赖 + 权重 + GPU | 8.5 GB |
| 桌面 3D 查看器 | 代码 + 依赖（PySide6/VTK） | 6.7 GB |

---

## 二、缺什么（重要）

| 内容 | 路径 | 体积 | 来源 |
|---|---|---|---|
| Python 依赖 | `.venv/` | 6.7 GB | `pip install -r requirements.txt` 或从旧机器整目录拷 |
| TotalSegmentator 权重 | `totalseg_weights/` | 1.6 GB | 首次运行自动下载，或从旧机器拷 |
| 结节检测模型 | `monai_nodule/models/model.pt`、`model.ts` | 160 MB | MONAI bundle 下载，或从旧机器拷 |
| 微信配置（可选） | `wx_config.json` | 1 KB | 参考 `wx_config.example.json` 自己填 |
| 嵌入版 Python | `runtime/` | 125 MB | 安装包自带，仅打包版需要 |

> **网络提醒**：`torch` 走阿里云镜像可下；但 TotalSegmentator 权重和 MONAI 模型都在
> GitHub Releases 上，境内常无法直连。**如果新电脑也上不了 GitHub，这两项只能从旧机器拷。**

---

## 三、路线 A：整机迁移（推荐，最快）

适用于：新电脑也是 Windows，且原来那台机器还在。

1. **整个目录拷过去**，不要只拷代码：
   ```
   旧机  C:\Users\<用户>\AppData\Local\Programs\Lung3D\
   →    新机  同一路径（路径不同也可以，见第 2 步）
   ```
   用移动硬盘或局域网共享，直接复制文件夹，**不要用 git**（8.5 GB 会被 .gitignore 排除）。

2. **修虚拟环境路径**。`.venv/pyvenv.cfg` 里的 `home` 写的是旧机器的绝对路径，
   换了用户名或目录就必须重写，否则 Python 起不来：
   ```
   双击 fix_pyvenv.bat      # 把 home 改成 <当前目录>\runtime
   ```

3. **验证**：
   ```
   .venv\Scripts\python.exe -V          → 应输出 Python 3.12.10
   .venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
   ```
   第二行输出 `True` 说明 CUDA 正常；`False` 一般是显卡驱动版本低于 CUDA 12.x 要求。

4. 桌面快捷方式：把 `发布到手机（拖DICOM文件夹）.bat` 拷到新机桌面，
   它用 `%~dp0` 定位，指向的目录要与实际安装位置一致。

---

## 四、路线 B：全新安装（干净，但慢）

1. **装 Python 3.12**（3.12.10 验证过；3.13 未测，torch 可能没有 wheel）

2. **拿代码**：
   ```
   git clone https://gitee.com/wlv2026/lung3d.git Lung3D
   cd Lung3D
   ```

3. **建虚拟环境并装依赖**（约 3 GB 下载）：
   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --upgrade pip
   .venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 ^
       --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128/
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   没有 NVIDIA 显卡就装 CPU 版：`pip install torch torchvision`（重建会慢 10 倍以上，不推荐）。

4. **补两个权重**（GitHub 通就用下面的地址，不通就从旧机器拷）：

   - 结节模型：MONAI Model Zoo 的 `lung_nodule_ct_detection` v0.6.10
     ```
     https://github.com/Project-MONAI/model-zoo/releases/download/hosting_storage_v1/lung_nodule_ct_detection_v0.6.10.zip
     ```
     解压后把 `models/model.pt` 和 `models/model.ts` 放到 `monai_nodule/models/`。
     只做推理用 `model.pt` 即可，`model.ts` 是 TorchScript 版（可省，省 84 MB）。

   - TotalSegmentator 权重：
     ```
     .venv\Scripts\python.exe -m totalsegmentator -h
     ```
     首次运行会自动下载到 `~/.totalsegmentator`。想用安装目录里的内置权重，就把下载结果
     放到 `totalseg_weights/`——程序检测到该目录存在就会自动改用
     （见 `lung3d_reconstruct.py` 顶部的 `TOTALSEG_WEIGHTS_PATH` 引导，2026-12 起由引擎层统一设置）。

5. **微信配置（可选）**：复制 `wx_config.example.json` 为 `wx_config.json`，
   填入 AppID / AppSecret。只出网页二维码的话不需要。

---

## 五、路线 C：只部署服务器后端

后端在 Docker 里跑，不依赖本机 Python：

```
cd server
cp .env.example .env        # 填 WX_APPID / WX_SECRET（可选）
docker compose up -d
```

镜像需要自己构建（仓库根目录的 `Dockerfile`），或用 `deploy/` 下的推送脚本传到镜像仓。
病例数据落在宿主机 `/data/lung3d/cases`，由 `server/backup_cases.sh` 每日备份。

---

## 六、常见问题

**Q: 启动报 `Fatal error in launcher` 或找不到 python312.dll**
`.venv/pyvenv.cfg` 的 `home` 还指向旧路径。跑 `fix_pyvenv.bat`。

**Q: TotalSegmentator 报 `Download of ... failed`**
境内访问不了 GitHub。把旧机器的 `totalseg_weights/` 整个拷过来，或设环境变量
`TOTALSEG_WEIGHTS_PATH` 指向已有权重目录。

**Q: 重建跑到一半内存不足**
2G 内存的机器跑不动全精度网格。参考 `server/docker-compose.yml` 里的
`MESH_DS_FACTOR`（降采样倍数）和 `MAX_CONCURRENT_PROCESSING`（并发数）调低。

**Q: 网页端能看到结构条，但三维是黑的**
大概率是无头/虚拟机环境缺 OpenGL。用真实显卡的机器，或在 Chrome 里开硬件加速。

**Q: 换了机器，二维码还能用吗**
能。二维码指向服务器上的 case_id，与出码机器无关；只要服务器该病例没过期
（`CASE_EXPIRE_DAYS`，默认 30 天）就照常打开。
