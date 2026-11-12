# 分叉平滑 + 骨架连通性：改动说明与上线步骤（2026-11-12）

## 一、改了什么

### 1. 分叉平滑（`lung3d_vessels.py`）

原实现把每段胶囊顺序地做 smooth-min，误差会沿分支累积：分叉节点处多段球心重合，
外壁被连带撑粗（实测分叉附近实际半径 / 标称半径 = **1.000**，即比骨架标称粗 0~8%）。

新实现（`BIFURC_PARAMS`）：

| 项 | 做法 |
|---|---|
| `sdf_mode='branch'`（默认） | 分支内部用**严格 min**（零累积膨胀），整条分支只与已有全局场做**一次**受控 smooth-min |
| `crotch_weight` | 节点球面以内压低平滑系数，抑制共球心处的外壁鼓包；离开节点球面才释放满额圆角 |
| `pre_smooth=6` | marching cubes 之后、减面之前跑 WindowedSinc，抹掉体素台阶（原方案取 15，实测会削末梢，见下） |
| `post_smooth=0` | 减面后不再平滑（对细支只增损伤） |

回退：把 `BIFURC_PARAMS['sdf_mode']` 设为 `'legacy'` 即恢复旧算法（旧实现保留为
`_payload_sdf_legacy` / `_decimate_legacy`），不需要改别的代码。

**参数为什么不是原方案的 15/8**（双病例实测，`bifurcation/out/measure`）：

| 变体 | 动脉体积 | 分叉附近半径比 | 最细 5% 分位 | 边界边（越多越有台阶/破面） |
|---|---:|---:|---:|---:|
| 现行（legacy） | 132.35 cm³ | 1.000 | 0.350 | 276 |
| 只改 SDF | 127.16（−3.9%） | 0.976 | 0.349 | 268 |
| **SDF + 6 次平滑（采用）** | 128.06（−3.2%） | 0.976 | 0.340 | 262 |
| SDF + 15/8（原方案） | 125.14（−5.5%） | 0.975 | **0.273（−22%）** | 223 |

即：圆角的收益来自 SDF 改造，**平滑只贡献台阶消除**；15 次平滑会把 0.35mm 级的
末梢再削掉两成，得不偿失。6 次兼顾台阶与末梢（100555 例：边界边 137 → 95）。

### 2. 骨架连通性检测（新增 `centerline_connectivity()`）

血管/气管在人体内是**连续的树**，骨架被切成互不相接的分量一定是上游出了问题
（剪枝切断、掩膜断裂、骨架丢点），网页端表现为「碎块」。

判定相连的三条依据：同分支相邻点、不同分支端点同坐标、两点中心距 ≤ (r₁+r₂)×0.85
（球体重叠＝管腔相接）。其余视为真断开，并量出断口两侧的**表面间隙**。

- 接入 `implicit_mesh_payload()`：生成网格时自动体检，日志打 `[WARN]`，结果随
  payload 返回（不写进 `implicit.bin`，文件格式不变，前端零改动）；
- 接入 `lung3d_reconstruct.py` 写上传包时：每根结构打一行连通性结论；
- 新增命令行工具 `lung3d_check_centerlines.py`，可对存量病例目录批量体检：

```bash
python lung3d_check_centerlines.py /data/lung3d/cases --all --quiet --json /tmp/conn.json
```

只检测、不改数据。**不做桥接**：实测把 4~20mm 的断口补上一段，等于凭空造血管，
读片时会被当成真实分支（详见 `review/分叉平滑与碎块评估.md`）。

### 3. 逐节点剪枝的连通约束（`refine_vessel_mask`，`cut='node'`）

旧实现逐节点比较半径，中段读数偶尔掉到门槛以下就在那里切一刀，下游整棵子树变孤岛
（存量病例实测：动脉最大断块 132 点、断口 12.0mm，两侧半径都 ≥1.0mm——明显是被剪断）。

新实现加 `_keep_alive_runs()`：一条分支**两端都存活**时，中间的死亡节点一律复活。
单端存活仍按原逻辑剪（那是正常的末梢剪枝）。剪枝后另把体素连通块统计写入
`info['connectivity']` 并打 `[WARN]`。

### 4. 掩膜修补（新增 `lung3d_mask_repair.py`）

只治「细管真漏标」：`refine_vessel_mask` 开头按需 `import`，模块缺失/异常自动跳过，
不影响主流程。默认全保守：

| 项 | 默认 | 说明 |
|---|---|---|
| `close_mm` | `0.5 × 最大体素` | **亚体素**闭运算，只抹表面凹坑。1.38mm 的闭运会把握距 1.2mm 的平行分支粘成一根（合成用例 5 已复现） |
| `bridge_gap_mm` | 1.8 | 断口表面间隙上限 |
| `bridge_min_r_mm` | 0.55 | 两端半径下限（更细的断口多半是末梢，补了也是造假） |
| `bridge_align` | 0.30 | 断口方向与两端血管轴向的余弦下限，平行分支的横缝会被拒 |
| 单连通快速返回 | 开 | 先在 1/8 体素上数连通域，单连通直接跳过（0.8s vs 全量 6.5s） |

### 5. 存量病例怎么吃到新几何

`implicit.bin` 完全由 `centerlines.bin` 决定，不需要重跑分割：

```bash
# 先演练，看体积/面数/连通性变化
python lung3d_rebuild_implicit.py /data/lung3d/cases --all --dry-run
# 确认后执行（自动备份 implicit.bin.bak_<时间戳>，临时文件 + 原子替换）
python lung3d_rebuild_implicit.py /data/lung3d/cases --all
```

注意：重出**不会**重新生成气管中心线，所以气管毛刺只有重跑分割（`mask_centerlines`
的闭运算 + 主连通域）才会消失；这一步只对血管有效。

## 二、验证

| 项目 | 结果 |
|---|---|
| 连通性/剪枝单元自检 `bifurcation/test_connect.py` | 13/13 通过（解析值对得上：间隙 8.30mm） |
| 合成体模 `bifurcation/phantom_prune.py` | 旧实现输出 2 个连通块（下游子树孤岛）→ 新实现 1 个，复活 17 点 |
| 真实掩膜回归 `bifurcation/mask_checks.py`（c01295 动/静/气管） | 体素量、分支数、连通分量与改前完全一致；本病例不含被剪断的场景，故复活点数 0（无回归） |
| 存量 20 例骨架体检 | 见 `review/connectivity_20cases.json`（动脉中位 19 分量 / 显著碎块中位 5 段） |
| 后端回归 `review/fix_verify/test_backend.py` | 22/22 PASS（文件格式、只读接口、鉴权均未受影响） |
| 20 例新旧几何对比 | 见 `bifurcation/out/measure20`（体积/面积/连通分量逐例） |
| 线上单例重出（病例 `…093204_fe791a`，同一份 centerlines） | 网格分量 动脉 7→**1**、静脉 13→**3**、气管 9→**1**；文件 1635KB→904KB；体积 动脉 96.30→89.29、静脉 106.47→94.61、气管 26.54→24.70 cm³ |
| 存量 23 例碎块基线（只读） | 显著碎块（≥40 顶点）动脉 23/23 例存在、中位 6、最大 49；静脉 23/23、中位 8、最大 69；气管 17/23、中位 2、最大 20 |

## 三、上线步骤（2026-11-12 23:36 已执行）

1. 备份：`cp -a` 三个 py + `docker-compose.yml` → `/opt/lung3d/backup/build_<时间戳>/`，
   同目录留 `MD5SUMS.txt`；
2. 覆盖 `lung3d_vessels.py`、`lung3d_mesh_vtk.py`，新增 `lung3d_mask_repair.py`、
   `lung3d_check_centerlines.py`、`lung3d_rebuild_implicit.py` 到 `/opt/lung3d/build/`；
3. **compose 加三个只读挂载**（容器里原本没有这三个文件）：
   `lung3d_mask_repair.py`（vessels 按需 import）、`lung3d_check_centerlines.py`、
   `lung3d_rebuild_implicit.py`；然后 `docker compose up -d` 重建容器
   （挂载清单变了不能用 restart）；
4. 验证：`/api/health` 200；`/api/centerlines|implicit/<case>` 200；
   无 token `POST /api/process` 401；`/api/case/..%2f..%2fetc/meshes` 404；
   容器内 `import lung3d_vessels/lung3d_mask_repair` 正常、`BIFURC_PARAMS['sdf_mode']='branch'`；
5. 可选（需业务确认）：对存量病例跑 `lung3d_rebuild_implicit.py --all`。

**回滚**：把备份目录里的两个 py 拷回 `/opt/lung3d/build/`，`docker compose up -d`；
存量病例的 `implicit.bin` 各自有 `implicit.bin.bak_<时间戳>`，改回即恢复旧几何。

**注意**：`lung3d_reconstruct.py`、`lung3d_gui.py` 只服务离线重建/桌面端，线上容器内没有
这两个文件，本次未上传，随 Gitee 同步给重建机拉取。

## 四、本次没做

- **骨架桥接**：技术上可行，但会伪造解剖结构，默认不启用；
- **掩膜链路（`lung3d_mesh_vtk.py`）的血管平滑**：线上血管/气管都走
  centerlines/implicit，`mask_to_trimesh` 只在缺 `centerlines.bin` 时兜底，改动收益与风险不匹配；
- **气管掩膜闭运算**：需要原始 NIfTI，属于重建端改造（气管 31 个断口几乎都是 2 点末端毛刺，
  间隙 0.12~1mm，是 0.82mm 体素的分辨率极限），建议与下一轮重建流程改造一起做；
- **显示侧按连通块过滤碎块**：会丢掉远端小分支，需要先和医生确认口径。
