# 胸廓三维重建（独立软件）

胸部薄层 CT 的三维重建与手机端查看，与肺结节流程（`lung3d_reconstruct.py`）
**完全独立**：不做肺结节检测，不引用它的任何模块，两者可以各自升级互不影响。

面向用途：胸廓畸形（漏斗胸/鸡胸）、肋骨骨折、胸壁肿瘤切除等需要看骨性胸廓
与纵隔解剖关系的场景。用量少，所以单独一个入口，不给每例肺结节患者都加这一套。

---

## 一、输出结构

所有骨性结构**合并成一个**「胸廓」，其余按解剖单位各一个：

| 标签 | 结构 | 合并来源 | 处理角色 |
|---|---|---|---|
| 1 | 胸廓 | 24 根肋骨 + 胸骨 + 肋软骨 + 锁骨 + 肩胛骨 + 胸椎(T1–T12) | bone |
| 2 | 肺 | 左肺上/下叶 + 右肺上/中/下叶 | lobe |
| 3 | 肺动脉 | `lung_vessels` 任务 | vessel |
| 4 | 肺静脉 | `lung_vessels` 任务 | vessel |
| 5 | 主动脉 | `total` 任务 | vessel |
| 6 | 上下腔静脉 | 上腔静脉 + 下腔静脉 | vessel |
| 7 | 食管 | `total` 任务 | — |

`vessel` 角色由后端做中心线渲染（体积小、任意放大都是圆柱），
`lobe` 角色在前端默认半透明，避免一上来就把血管遮住。

## 二、为什么要跑两个分割任务

TotalSegmentator 的 `total` 任务（117 类）里有 `pulmonary_vein`（仅近心端），
但**没有** `lung_arteries` / `lung_veins` 这两个精细类。肺动静脉必须用
`lung_vessels` 任务单独跑一次。两个任务输出到同一个目录，类名天然不冲突。

实测单例耗时（512×512×299，0.94×0.94×1.0mm，单卡 RTX 6000）：

| 阶段 | 用时 |
|---|---|
| `total` | 287 s |
| `lung_vessels` | 91 s |
| 掩膜合并 + 打包 | ~130 s |
| **合计** | **约 8.5 分钟** |

## 三、用法

### 桌面入口（推荐）

把 DICOM 病例文件夹拖到桌面「胸廓重建发布到手机（拖DICOM文件夹）.bat」上，
松手即可。流程：重建 → 按患者姓名归档 → 上传 → 出网页二维码。

### 命令行

```bat
rem 重建 + 生成上传包
chest_reconstruct.py --input "F:\CT数据\某病例" --output E:\lung3d_chest\output --upload-pack

rem 重建完再发布（上传 + 二维码）
chest_publish.py --dicom "F:\CT数据\某病例"
chest_publish.py --case  "E:\lung3d_chest\out_20261103_101500\case_001_某病例"
chest_publish.py --case  "..." --dry-run     rem 只打包不上传
```

显示名可用 `--name real|folder|mask|<自定义>`：`real` 取 DICOM 里的 PatientName，
`folder` 取目录名，`mask` 脱敏成「姓**+检查号后4位」。

## 四、产物

```
E:\lung3d_chest\
├── chest_reconstruct.py      重建引擎
├── chest_publish.py          上传 + 轮询 + 二维码
├── chest_publish.bat         本地启动脚本
├── output\                   每次重建一个 out_<时间戳>\case_XXX_<病例名>\
│   ├── ct.nii.gz
│   ├── seg_totalseg\         两个任务的原始掩膜（121 个）
│   ├── combined.nii.gz       合并后的标签体（1~7）
│   ├── labels.json           结构名/配色/角色
│   └── upload\lung3d_upload.zip
└── archive\<患者姓名>\       归档副本 + 二维码 PNG
```

## 五、与后端的关系

上传包只有两个文件：`combined.nii.gz`（标签体）+ `labels.json`（结构标注）。
后端 `lung3d_api.py` 本来就是数据驱动的——按 `labels.json` 里的
`key/name/color/role` 拆标签、出网格、配颜色，**不需要为胸廓改后端一行代码**。

两条约束（改错了会静默出错）：

1. 包里的文件名必须还是 `combined.nii.gz`，后端只对这个名字走「按标签拆分」分支；
2. `labels.json` 的 `schema` 保持 `lung3d.labels/1`，`label` 与 `combined` 里的
   标签值一一对应。

## 六、已知坑

- Windows 下 TotalSegmentator 用 multiprocessing spawn，脚本必须有
  `if __name__ == "__main__"` 保护，否则子进程会把脚本重跑一遍，进程指数膨胀。
- 必须先 `import torch` 再 import SimpleITK / nibabel，否则 `c10.dll` 报
  WinError 1114。
- TS 调用必须带 `nr_thr_resamp=1` / `nr_thr_saving=1`，并把
  `nnUNet_def_n_proc` 限到 2，否则大体积 CT 会卡死或 MemoryError。
- `lung_vessels` 跑裁剪时会打印若干「系统找不到指定的路径」，是 nnU-Net
  内部的无害噪声，不影响结果。
