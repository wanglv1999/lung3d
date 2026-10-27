# train/ — 18 肺段模型（ImPulSe）的训练与推理代码

模型权重与配置在仓库 `models/lungsegment_v1/`，这里放复现所需的代码。

```
train/
  code/      官方 ImPulSe 代码（configs / data / models / utils）
  scripts/   本项目的预处理、训练、推理、评测、诊断脚本
```

## 一、关键脚本

### 训练链路

| 脚本 | 作用 |
|---|---|
| `download_fast.py` / `extract.py` | 拉取公开肺段数据集并解压 |
| `prepare_cache.py` | **生成训练缓存**：读 DICOM/nii → 按肺 bbox 裁剪 → 最近邻重采样 128³ → 存 npz（含 9 通道输入 + 金标准） |
| `train_local.py` | 训练主脚本，内含 `build_model()` 与 `SEG_KEYS`；本模型用 `lbav` 配置 |
| `eval_test.py` | 测试集评测（Dice、体积偏差、缺失段统计） |
| `predict_case.py` | 单例推理（含 `bbox_of`、`resize`，管线里也复用这两个函数） |

### 生产管线里引用的部分

| 脚本 | 作用 |
|---|---|
| `mesh_segments.py` | 18 段标签 → GLB（早期 skimage 版，现管线已改用 `lung3d_mesh_vtk`） |
| `regen_segments.py` | **只重做网格 + 重打上传包**，不重跑分割（调网格参数时省 20 分钟） |
| `stats_seg.py` | 段指标统计：体积 / 每叶分布 / 跨叶率 / 连通域（用 seg*8+lobe 联合直方图，很快） |
| `measure_interface.py` | 量化相邻段界面的"平面拟合残差"，判断嵌套严重程度 |
| `render_pair.py` | 渲染任意两段的整体 + 剖切图（VTK 离屏） |
| `render_smooth_compare.py` | flat/phong 着色 × 多组平滑参数的对比图 |
| `render_glb_pair.py` | 新旧 GLB 渲染对比 |

### 诊断脚本（排查问题用，都不是训练必需）

| 脚本 | 解决什么问题 |
|---|---|
| `diag_region.py` | 每段有多少体素落在解剖不允许的肺叶 / 对侧肺、碎块数 |
| `diag_consistency.py` | 用官方缓存 npz（带金标准）验证推理路径本身对不对 |
| `diag_axisorder.py` | **验证轴序假设**（转置前后跨叶率）——就是靠它找到"区域全错"的根因 |
| `diag_official_fullres.py` | 官方原始分辨率病例走完整路径的跨叶率 |
| `diag_ablation.py` / `diag_ablation_official.py` | 输入通道消融（屏蔽血管、仅肺叶等） |
| `diag_exclude.py` | 排除性试验（动静脉互换、血管细径化、肺叶补洞） |
| `diag_inputs.py` | 对比官方与自家病例的输入通道密度 |
| `diag_conify.py` | 段界规整前后的体积 / 跨叶 / 连通域对比 |
| `diag_smooth.py` | 网格平滑参数扫描（面数 / 二面角 / 体积 / 文件大小） |
| `diag_mem.py` / `bench.py` / `bench2.py` | 显存与速度基准 |

## 二、复现训练

```bash
# 1) 准备数据与缓存（缓存目录约几十 GB，不进仓库）
python prepare_cache.py --src <数据集目录> --dst <缓存目录>

# 2) 训练（本模型配置：100 epoch、batch 4、lr 1e-3、559/80 例）
python train_local.py --config lbav --cache <缓存目录> --epochs 100 --batch 4

# 3) 评测
python eval_test.py --weights <weights.pth> --cache <缓存目录> --subset test
```

**缓存数据、训练集、权重都不在仓库里**（体积原因）。仓库只放代码 + 最终权重（分卷）。

## 三、三个必须知道的坑

1. **轴序**：缓存的数组是 SimpleITK 的 `(z, y, x)`；管线里掩膜多是 nibabel 的 `(x, y, z)`。
   喂错等于整例转置后推理。详见 `models/lungsegment_v1/README.md`。
   验证必须用**真实分辨率**病例，128³ 立方体上验不出来（转置近似幂等）。

2. **导入顺序**：必须先 `import torch`，再 `import nibabel / SimpleITK / VTK`，
   否则 Windows 上 `c10.dll` 初始化失败（`[WinError 1114]`）。

3. **肺叶 one-hot 编号**：右肺上叶=1、右中叶=2、右下叶=3、左上叶=4、左下叶=5。
   顺序错 → 18 段整体错位，看着像左右反了。

## 四、模型输出之后的处理

推理出来的逐体素标签**不能直接上网页**，还要两步（都在 `lung3d_segments.py` 里，
不在本目录）：

1. **段界规整**（`_conify`）：模型逐体素分类会在段界附近出现指状嵌套
   （实测 RS1-RS3 界面残差 10.7mm，正常只有 1~3mm）。做法是每段按 14mm 腐蚀出核心，
   再按"到最近核心距离"重划，边界就是垂直平分面——平面、无嵌套、无碎块。
   每叶独立做，叶间裂当硬边界。
2. **网格化**：1.4mm 等值面 + 1400 面/段 + 减面后再平滑 28 次 + 沿法线外移 0.8mm
   （填段间缝），导出 GLB 时必须写顶点法线，否则浏览器按三角形算法线，曲面全是三角面。
