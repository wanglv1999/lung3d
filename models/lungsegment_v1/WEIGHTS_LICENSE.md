# lungsegment_v1 模型权重许可协议

**Model Weights License for lungsegment_v1**

版权所有 (c) 2026 wlv_2026（Lung3D 项目作者）。保留所有权利。

## 1. 适用范围

本协议适用于 `models/lungsegment_v1/` 目录下的模型权重及配套模型文件：

- `weights.pth`（由 `weights.pth.part01` ~ `weights.pth.part07` 合并而成）及这 7 个分卷；
- `weights.parts.json`、`config.json`、`label_map.json`、`metrics.json`、`test_eval.json`、`run_meta.json`、`train.jsonl`。

本协议**不适用**于仓库中的源代码与文档（`*.py`、`*.md` 等），它们遵循仓库根目录 `LICENSE` 中的**木兰宽松许可证，第 2 版（MulanPSL-2.0）**。
就上述权重及配套模型文件而言，若本协议与根目录 `LICENSE` 存在不一致，以本协议为准。

## 2. 免费授予的许可（非商业用途）

在遵守本协议的前提下，任何人可免费、非独占地：

- 复制、下载、合并、运行、修改上述权重，用于**学术研究、教学、个人学习**；
- 在**非商业性**科研项目、论文、竞赛中发布基于该权重的推理结果或微调产物；
- 非商业性地再分发上述权重或其修改版本，但必须：(a) 附上本协议完整副本；(b) 保留本版权声明与免责声明；(c) 在显著位置注明来源与本协议。

## 3. 需要另行授权的商业用途

未经版权人事先书面授权，**不得**将上述权重（包括全部或部分、原始或修改后的版本、微调或蒸馏产物）用于任何商业目的，包括但不限于：

1. 向第三方提供收费的产品或服务，或作为收费产品/服务的一部分（含 SaaS、云服务、API、远程/在线阅片与诊断服务）；
2. 医疗器械（含软件类医疗器械）的注册、备案、生产、销售、租赁或临床收费使用；
3. 集成进商业软件、商业模型或付费数据集进行分发、许可或销售；
4. 企业内部以营利为目的的生产性使用（科研与教学除外）。

> 说明：医疗影像软件用于临床诊断须取得 NMPA 等监管机构要求的相应资质；本协议的任何授权均不免除使用方取得该类资质的义务。

**商业授权请联系项目作者**：在 [GitHub Issues](https://github.com/wanglv1999/lung3d/issues) 或 [Gitee Issues](https://gitee.com/wlv2026/lung3d/issues) 留言。

## 4. 商标

本协议不授予使用「Lung3D」「lungsegment_v1」等名称、标识或商标的许可（为满足第 2 条注明来源的除外）。

## 5. 免责声明

权重按「现状」提供，不附带任何明示或默示的担保，包括但不限于适销性、特定用途适用性及不侵权的担保。在任何情况下，作者均不对因使用本权重而产生的任何直接、间接、附带、特殊或后果性损害承担责任。本权重**不是**医疗器械，不得直接用于临床诊断或治疗决策。

## 6. 第三方说明

权重由作者基于 LUNA16 / LIDC-IDRI 等公开数据集训练得到；仓库 `monai_nodule/` 为 MONAI 官方 bundle（Apache-2.0），不受本协议约束；模型推理若涉及第三方开源组件（如 TotalSegmentator、MONAI 等），其许可由各自权利人规定，使用方应自行遵守。

## 7. 终止

违反本协议任一条款，本协议授予的许可自动终止；已另行取得商业授权的，按其单独授权协议执行。

---

## English Summary (for reference; the Chinese text prevails)

The model weights in `models/lungsegment_v1/` (`weights.pth` and its 7 parts, plus the accompanying JSON files) are **not** covered by the MulanPSL-2.0 license in the repository root. They are licensed free of charge for academic research, teaching and personal study only. Any commercial use — including paid products or services, SaaS/cloud/remote diagnostic services, medical device registration, manufacturing or sale, integration into commercial software, or for-profit internal production use — requires a separate written commercial license from the copyright holder. Contact the author via GitHub/Gitee Issues. The weights are provided "AS IS", without warranty of any kind, and are not a medical device.
