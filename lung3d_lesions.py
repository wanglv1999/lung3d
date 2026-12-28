"""逐病灶结节：合并两个通道，每个病灶出独立标签 + 一条结构。

把实性检测器与磨玻璃通道的输出合并成「逐病灶」结果，再给每个病灶一个
独立的 combined 标签。因为后端对 combined 的每个标签都单独建网格、单独
出一行结构，所以每个结节在网页侧栏里就是一条可独立开关、独立调透明度的
条目，名字形如「结节1 20.0mm」，与肺段、气管并列。

为什么不再共用一个标签
----------------------
2026-11-16 之前所有结节（实性 + 磨玻璃球）共写标签 5，网页上只有合并后的
一条「肺结节 4.346 cm³」：既看不出有几个，也只能整体开关。更糟的是
`GGO_MESH_MIN_MM`(6 mm) 把小于 6 mm 的磨玻璃挡在三维之外，页面上没有任何
地方能让人知道它存在——用户因此反馈「190 层面磨玻璃没检测出来」。
逐病灶标签把「有没有病灶、在哪、多大」变成可以直接看到的几何。

同时仍另存 lesions.json：里面带肺段/肺叶、DICOM 层面号和命中通道，
用于复核与追溯；网页不读它，只读结构列表。

合并规则
--------
实性检测器与 GGO 通道经常命中同一个病灶（同病灶两次报告会让医生误以为
有两个）。两条记录中心距 <= 1.6 × 较大者半径时合并为一条，保留更大的
直径、并记录命中的通道（detectors）。

数据来源与可信度
----------------
- `solid`      : monai_nodule RetinaNet，给检测框，直径取框的最大边
- `pure_ggo`   : lung3d_ggo 尺度空间检测，直径取 50% 对比等值面重测值
- `part_solid` : 同上，核心 p85 >= -200 HU

纯磨玻璃没有明确边界，直径是等效值；体积一律按等效球折算，只用于排序与
粗略比较，不能当作病理体积。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

SCHEMA = "lung3d.lesions/1"

TYPE_CN = {
    "pure_ggo": "纯磨玻璃",
    "part_solid": "部分实性",
    "solid": "实性",
    "unknown": "未分类",
}

# 边界清晰度判定的性质归类（2026-12-28）：磨玻璃边界清晰 → 病灶，模糊 → 考虑炎症
NATURE_CN = {
    "lesion": "病灶",
    "inflammation": "考虑炎症",
}

# 合并阈值：中心距 <= 该系数 × 较大者半径 视为同一病灶。
# 取 1.6 的依据：同一病灶被两通道命中时中心通常相差 1~4 mm（示例病例
# 4.7 mm GGO 与 4.2 mm 实性结节相距 3.3 mm）；而两个独立病灶至少相隔
# 一个直径，20 mm 与 6 mm 相距 10 mm 时不会被误合。
MERGE_FACTOR = 1.6


def _world_to_voxel(affine, world_mm):
    """世界坐标(mm, RAS) -> 体素坐标（浮点）。"""
    if affine is None:
        return None
    m = np.asarray(affine, dtype=float)
    try:
        inv = np.linalg.inv(m)
    except np.linalg.LinAlgError:
        return None
    v = inv @ np.asarray([float(world_mm[0]), float(world_mm[1]),
                          float(world_mm[2]), 1.0], dtype=float)
    return [float(x) for x in v[:3]]


def _solid_diameter(size_mm):
    """检测框 -> 直径。取最大边：小结节的框各边接近，最大边最接近真实直径。"""
    try:
        vals = [float(v) for v in size_mm if float(v) > 0]
    except (TypeError, ValueError):
        return 0.0
    return max(vals) if vals else 0.0


def _collect_entries(ggo_candidates, solid_nodules, log=None):
    """把两个通道的输出统一成同一种结构。

    标了 vessel_suspect 的磨玻璃候选（血密度细线，见 lung3d_ggo._vessel_crossing）
    不进来：它们是血管断面，建了结构就是误判。候选本身仍留在 report.json 里
    供复核，所以这里只是不参与出结构。
    """
    entries = []
    n_ves = 0
    for c in (ggo_candidates or []):
        if c.get("vessel_suspect"):
            n_ves += 1
            continue
        try:
            center = [float(v) for v in c["center_mm_ras"]]
            diam = float(c.get("diameter_mm") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if diam <= 0:
            continue
        entries.append({
            "type": str(c.get("type") or "pure_ggo"),
            "diameter_mm": diam,
            "center_mm_ras": center,
            "center_voxel": c.get("center_voxel"),
            "mean_hu": c.get("mean_hu"),
            "contrast_hu": c.get("contrast_hu"),
            "sphericity": c.get("sphericity"),
            # 球内高密度成分的形状（圆团/条索），临床据此分高危与纤维条索
            "core": c.get("core"),
            # 磨玻璃成分的 CT 值分位数（>-600 才算有肉样密度）
            "density": c.get("density"),
            # 补充通道（环形 / 大而淡）收下的候选：下游按更高直径下限处理
            "faint_only": bool(c.get("faint_only")),
            # 边界清晰度判定（lung3d_ggo._margin_clarity）：清晰→病灶，模糊→考虑炎症
            "margin": c.get("margin"),
            # 连续磨玻璃影融合（lung3d_ggo._merge_contiguous_ggo）：同一片磨玻璃
            # 上的多个峰值合成 1 个病灶，members 供 3D 合成形状与复核
            "merged": c.get("merged"),
            "detectors": ["ggo"],
        })
        if c.get("merged"):
            mds = [float(m.get("diameter_mm") or 0.0)
                   for m in (c["merged"].get("members") or [])]
            if mds:
                entries[-1]["merge_diameter_mm"] = max(mds)

    if n_ves and log is not None:
        log("  病灶清单: 跳过 %d 个血管断面候选（血密度细线，非结节）" % n_ves)

    for n in (solid_nodules or []):
        try:
            center = [float(v) for v in n["center_mm_ras"]]
        except (KeyError, TypeError, ValueError):
            continue
        diam = _solid_diameter(n.get("size_mm"))
        if diam <= 0:
            continue
        entries.append({
            "type": "solid",
            "diameter_mm": diam,
            "center_mm_ras": center,
            "center_voxel": None,
            "mean_hu": None,
            "contrast_hu": None,
            "sphericity": None,
            "detectors": ["solid"],
            "score": n.get("score"),
        })

    if log is not None:
        log("  病灶清单: 原始记录 %d 条（磨玻璃 %d + 实性 %d）"
            % (len(entries),
               sum(1 for e in entries if "ggo" in e["detectors"]),
               sum(1 for e in entries if "solid" in e["detectors"])))
    return entries


def _merge_entries(entries, log=None):
    """同一病灶被两个通道命中时合并；大直径优先占位。"""
    ordered = sorted(entries, key=lambda e: -e["diameter_mm"])
    out = []
    n_merged = 0
    for e in ordered:
        c = np.asarray(e["center_mm_ras"], dtype=float)
        hit = None
        for o in out:
            oc = np.asarray(o["center_mm_ras"], dtype=float)
            dist = float(np.linalg.norm(c - oc))
            # 连续磨玻璃融合后的 diameter 是整片范围（跨度），不能当球半径用于去重，
            # 否则 40mm 级片影的去重半径会把旁边独立小结节吞掉；用成员最大直径。
            de = float(e.get("merge_diameter_mm") or e["diameter_mm"])
            do = float(o.get("merge_diameter_mm") or o["diameter_mm"])
            limit = MERGE_FACTOR * max(de, do) / 2.0
            if dist <= limit:
                hit = o
                break
        if hit is None:
            out.append(dict(e))
            continue

        n_merged += 1
        hit["detectors"] = sorted(set(hit["detectors"]) | set(e["detectors"]))
        # 任一方为大者，取较大直径与对应中心（不取平均，避免中心漂到肺段交界）
        if e["diameter_mm"] > hit["diameter_mm"]:
            for k in ("diameter_mm", "center_mm_ras", "center_voxel"):
                hit[k] = e[k]
        # 类型优先保留磨玻璃细分（solid 只是检测器类别，不含密度分型）
        if hit.get("type") == "solid" and e.get("type") != "solid":
            hit["type"] = e["type"]
            for k in ("mean_hu", "contrast_hu", "sphericity"):
                if hit.get(k) is None and e.get(k) is not None:
                    hit[k] = e[k]
        for k in ("mean_hu", "contrast_hu", "sphericity", "score", "core", "density"):
            if hit.get(k) is None and e.get(k) is not None:
                hit[k] = e[k]
        # 边界判定：任一方「界限清晰」就按病灶（宁可放过，不把真病灶标成炎症）；
        # 两边都模糊才保留炎症
        hm, em = hit.get("margin"), e.get("margin")
        if hm is None and em is not None:
            hit["margin"] = em
        elif (em is not None and (em or {}).get("nature") == "lesion"
              and (hm or {}).get("nature") != "lesion"):
            hit["margin"] = em
        # 任一方是常规通道（球形度达标）就算常规病灶，不再受软通道的高下限约束
        if not e.get("faint_only"):
            hit["faint_only"] = False
        # 融合信息：两边只要有一边带成员明细就合并保留，避免去重时丢掉融合证据
        hm, em = hit.get("merged"), e.get("merged")
        if hm or em:
            mem = []
            for src, mm in ((hit, hm), (e, em)):
                if mm and mm.get("members"):
                    mem.extend(mm["members"])
                else:
                    mem.append({
                        "diameter_mm": round(float(src["diameter_mm"]), 1),
                        "center_mm_ras": src["center_mm_ras"],
                        "center_voxel": src.get("center_voxel"),
                        "faint_only": bool(src.get("faint_only")),
                        "nature": (src.get("margin") or {}).get("nature"),
                        "type": src.get("type"),
                    })
            if len(mem) > 1:
                hit["merged"] = {"count": len(mem),
                                 "span_mm": round(float(hit["diameter_mm"]), 1),
                                 "members": mem}
                hit["merge_diameter_mm"] = max(
                    float(m.get("diameter_mm") or 0.0) for m in mem)

    if log is not None and n_merged:
        log("  病灶清单: 合并同病灶重复命中 %d 处" % n_merged)
    return out


def _slice_lookup(dicom_dir, series_uid=""):
    """扫 DICOM 目录，返回 [(z_world, instance_number)]，按 z 升序。

    阅片软件显示的是 InstanceNumber，而 NIfTI 的 k 轴是「按物理层位置排序」
    后的序号；两者在有的一般相同、有的整卷反向（实测一例
    InstanceNumber = 总层数 - k），必须按物理 z 查表，不能拿 k 直接当层号。
    """
    if not dicom_dir:
        return None
    try:
        import pydicom
        from pathlib import Path as _P

        d = _P(dicom_dir)
        if d.is_file():
            d = d.parent
        if not d.is_dir():
            return None
        # 只排除明显不是影像的文件；DICOM 常见无扩展名，所以不能按白名单过滤
        skip = {".zip", ".nii", ".gz", ".json", ".glb", ".stl", ".ply", ".png",
                ".jpg", ".jpeg", ".txt", ".log", ".bin", ".py", ".dll", ".exe"}
        raw = []
        for p in sorted(d.rglob("*")):
            try:
                if not p.is_file() or p.suffix.lower() in skip:
                    continue
            except OSError:
                continue
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True)
            except Exception:
                continue
            ipp = getattr(ds, "ImagePositionPatient", None)
            inst = getattr(ds, "InstanceNumber", None)
            if ipp is None or inst is None:
                continue
            try:
                raw.append((str(getattr(ds, "SeriesInstanceUID", "")),
                            float(ipp[2]), int(inst)))
            except (TypeError, ValueError):
                continue

        if not raw:
            return None
        # 目录里可能混有定位像/多期序列：只保留层数最多的那一组，否则查表会错位
        if not series_uid:
            by_uid = {}
            for uid, z, inst in raw:
                by_uid.setdefault(uid, []).append((z, inst))
            series_uid = max(by_uid, key=lambda u: len(by_uid[u]))
        rows = [(z, inst) for uid, z, inst in raw if uid == series_uid]
        if len(rows) < 8:
            return None
        rows = sorted(set(rows), key=lambda r: r[0])
        return rows
    except Exception:
        return None


def _instance_of_z(table, z_world, tol_mm=2.0):
    """按世界 z 找最近的 DICOM 层号；超出容差返回 None。"""
    if not table:
        return None
    best = None
    best_d = 1e18
    for z, inst in table:
        d = abs(z - float(z_world))
        if d < best_d:
            best_d = d
            best = inst
    if best_d > max(tol_mm, 1.5 * abs(table[1][0] - table[0][0]) if len(table) > 1 else tol_mm):
        return None
    return int(best)


def _segment_of(seg_vol, voxel, seg_keys=None, seg_cn=None):
    """体素所属肺段；seg_vol 为 1..18 标签体 (x, y, z)。

    段界锥形化后病灶偶尔落在段 0（未分段区），此时在邻域里找最近的非零段，
    否则清单上会留下空白——而临床上「在哪一段」恰恰是最需要的信息。
    """
    if seg_vol is None or voxel is None:
        return None, None
    shape = seg_vol.shape
    i, j, k = [int(round(v)) for v in voxel]
    if not (0 <= i < shape[0] and 0 <= j < shape[1] and 0 <= k < shape[2]):
        return None, None
    code = int(seg_vol[i, j, k])
    if code <= 0:
        code = _nearest_label(seg_vol, (i, j, k), max_code=18)
    if code <= 0:
        return None, None
    return (seg_keys or {}).get(code), (seg_cn or {}).get(code)


def _nearest_label(vol, idx, max_code=255, reach=4):
    """在 idx 周围 reach 体素的立方邻域里，找出现次数最多的有效标签。"""
    shape = vol.shape
    i, j, k = idx
    i0, i1 = max(0, i - reach), min(shape[0], i + reach + 1)
    j0, j1 = max(0, j - reach), min(shape[1], j + reach + 1)
    k0, k1 = max(0, k - reach), min(shape[2], k + reach + 1)
    patch = np.asarray(vol[i0:i1, j0:j1, k0:k1])
    vals = patch[(patch > 0) & (patch <= max_code)]
    if vals.size == 0:
        return 0
    uniq, counts = np.unique(vals, return_counts=True)
    return int(uniq[int(np.argmax(counts))])


def _lobe_of(label_vol, voxel, lobe_names=None, reach=4):
    """体素所属肺叶（combined 的肺叶标签 6~10）。

    注意 combined 里结节标签(5)写在肺叶之上，病灶中心常常正好被 5 覆盖，
    所以取不到肺叶时要在邻域回退；大病灶（20 mm 球的半径就有 14 体素）
    必须把 reach 放大到球半径之外，否则整块邻域都是 5。
    """
    if label_vol is None or voxel is None:
        return None
    shape = label_vol.shape
    i, j, k = [int(round(v)) for v in voxel]
    if not (0 <= i < shape[0] and 0 <= j < shape[1] and 0 <= k < shape[2]):
        return None
    code = int(label_vol[i, j, k])
    if code not in (lobe_names or {}):
        code = _nearest_label(label_vol, (i, j, k), max_code=10, reach=reach)
    return (lobe_names or {}).get(code)


def _in_3d(label_vol, voxel, lesion_label=5, half=3):
    """病灶位置上三维标签里是否有对应体素（判断是否已画进三维）。"""
    if label_vol is None or voxel is None:
        return False
    shape = label_vol.shape
    i, j, k = [int(round(v)) for v in voxel]
    i0, i1 = max(0, i - half), min(shape[0], i + half + 1)
    j0, j1 = max(0, j - half), min(shape[1], j + half + 1)
    k0, k1 = max(0, k - half), min(shape[2], k + half + 1)
    patch = label_vol[i0:i1, j0:j1, k0:k1]
    return bool(np.any(patch == lesion_label))


def build_lesion_report(ggo_candidates, solid_nodules,
                        affine=None, spacing_mm=None, shape=None,
                        seg_vol=None, seg_keys=None, seg_cn=None,
                        lobe_label=None, lobe_names=None,
                        combined=None, dicom_dir=None, series_uid="",
                        lesion_label=5, log=None):
    """生成 lesions.json 的内容（dict）。

    参数都是只读的，不会修改任何传入的数组；combined 与 label_vol 可以是
    同一个数组（combined 的标签 5 是结节、6~10 是肺叶）。
    """
    entries = _collect_entries(ggo_candidates, solid_nodules, log=log)
    entries = _merge_entries(entries, log=log)

    table = _slice_lookup(dicom_dir, series_uid)
    if log is not None:
        log("  病灶清单: 层面号来源 %s" % (
            "DICOM InstanceNumber（%d 层）" % len(table) if table
            else "无 DICOM 头，退回数组索引"))

    items = []
    for idx, e in enumerate(entries, start=1):
        voxel = e.get("center_voxel")
        if not voxel:
            voxel = _world_to_voxel(affine, e["center_mm_ras"])
        voxel_r = [int(round(v)) for v in voxel] if voxel else None
        slice_index = voxel_r[2] if voxel_r else None

        slice_number = None
        if table and e.get("center_mm_ras"):
            slice_number = _instance_of_z(table, e["center_mm_ras"][2])

        seg_key, seg_name = _segment_of(seg_vol, voxel, seg_keys, seg_cn)
        # 回退搜索半径随病灶大小走：大病灶的球体会盖住整个邻域
        try:
            _sp_min = float(np.min(spacing_mm)) if spacing_mm is not None else 1.0
        except (TypeError, ValueError):
            _sp_min = 1.0
        reach = max(4, int(np.ceil(float(e["diameter_mm"]) / 2.0 / max(_sp_min, 1e-6))) + 2)
        lobe = _lobe_of(combined if lobe_label is None else lobe_label,
                        voxel, lobe_names, reach=reach)
        d = float(e["diameter_mm"])
        mg = e.get("merged")
        if mg and mg.get("members"):
            # 融合片影的直径是整片跨度（长径），体积仍按各成员等效球求和，
            # 不能用跨度当球径——48mm 球体积 58cm³，会把片状磨玻璃夸大 10 倍。
            vol_cm3 = sum(
                4.0 / 3.0 * np.pi * (float(m.get("diameter_mm") or 0.0) / 2.0) ** 3
                for m in mg["members"]) / 1000.0
        else:
            vol_cm3 = 4.0 / 3.0 * np.pi * (d / 2.0) ** 3 / 1000.0

        item = {
            "id": idx,
            "type": e.get("type") or "unknown",
            "type_cn": TYPE_CN.get(e.get("type"), TYPE_CN["unknown"]),
            "diameter_mm": round(d, 1),
            "volume_cm3": round(float(vol_cm3), 3),
            "slice_index": slice_index,
            "slice_number": slice_number,
            "segment_key": seg_key,
            "segment_name": seg_name,
            "lobe_name": lobe,
            "center_voxel": voxel_r,
            "center_mm_ras": [round(float(v), 2) for v in e["center_mm_ras"]],
            "detectors": e.get("detectors") or [],
            "in_3d": _in_3d(combined, voxel, lesion_label=lesion_label),
        }
        for k in ("mean_hu", "contrast_hu", "sphericity", "score", "core", "density"):
            if e.get(k) is not None:
                item[k] = e[k]
        # 敏感模式独有（软通道 / 组回退）标记：网页端据此做「显示淡磨玻璃」开关
        if e.get("faint_only"):
            item["faint_only"] = True
        if e.get("margin") is not None:
            item["margin"] = e["margin"]
            nat = (e.get("margin") or {}).get("nature")
            if nat in NATURE_CN:
                item["nature"] = nat
                item["nature_cn"] = NATURE_CN[nat]
        if mg:
            item["merged"] = mg
            item["merged_count"] = int(mg.get("count") or len(mg.get("members") or []))
            item["merged_note"] = ("同一片连续磨玻璃影上的 %d 处候选已融合，"
                                   "直径取整片最大跨度（长径），三维按实际磨玻璃形态分割"
                                   % item["merged_count"])
        items.append(item)

    # 排序：直径降序（临床先看大的），同直径按层面从上到下
    items.sort(key=lambda it: (-it["diameter_mm"], it["slice_index"] if it["slice_index"] is not None else 0))
    for i, it in enumerate(items, start=1):
        it["id"] = i

    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "位置与直径来自自动检测；磨玻璃三维按 CT 实际密度形态分割、体积为分割体积（纯磨玻璃边界仍受阈值影响）；实性结节仍按等效球，均需人工复核",
        "grid": {
            "shape": list(shape) if shape is not None else None,
            "spacing_mm": [round(float(v), 4) for v in spacing_mm] if spacing_mm is not None else None,
        },
        "slice_numbering": {
            "kind": "dicom_instance" if table else "array_index",
            "total": len(table) if table else (int(shape[2]) if shape is not None else None),
            "note": ("slice_number 为 DICOM InstanceNumber，可直接对照阅片软件"
                     if table else
                     "无 DICOM 头，slice_number 留空，slice_index 为 NIfTI 第 3 维索引"),
        },
        "count": len(items),
        "items": items,
    }


def write_lesion_report(report, path):
    """原子写出 lesions.json（UTF-8，带缩进便于人工核对）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


# ---------------------------------------------------------------------------
# 三维：每个病灶一个独立标签
# ---------------------------------------------------------------------------
# combined.nii.gz 的每个标签在后端就是一条独立结构（独立网格、独立显隐、
# 独立透明度胶囊）。标签 1~10 已被血管(1,2)/气管(3)/气道壁(4)/旧结节(5)/
# 肺叶(6~10) 占用，40 起是空的；标签互不重叠是 combined 的硬要求。
LESION_LABEL_BASE = 40
# 直径下限 4mm（2026-12-04 由 3.0 提到 4.0）：0.9mm 体素上 3mm 球只剩几颗
# 体素，marching cubes 会退化成碎片，且 2~4mm 的微小结节绝大多数没有临床
# 意义，全画出来只会把侧栏塞满。注意这里的"直径"是检测框边长（diameter_mm），
# 不是等效球直径；淡磨玻璃的框普遍比实体偏大，实际剔除的实体可到 ~2.5mm。
# 被剔除的条目仍留在 lesions.json（in_3d=False），只是不进三维、不上侧栏。
LESION_MIN_MM = 4.0
# 敏感模式「软通道」候选的下限 6mm（2026-12-04）：球形度不达标、靠实体圆度
# 放行的淡磨玻璃，检测框直径天生虚高（实测报告 15.4mm / 实体 10.1mm），
# 4~6mm 这一档的软通道候选基本是血管断面与胸膜旁伪影（20 个新增里 7 个
# 落在 4~6mm，复核图逐条看过全是伪影）。所以这类候选单独卡 6mm，
# 常规通道（球形度达标）仍按 LESION_MIN_MM 走。
LESION_MIN_MM_FAINT = 6.0
# 上限 24 个：再多的极小候选多为噪声，全画出来侧栏也会长到没法看。
LESION_MAX_ITEMS = 24
# 肺外假阳性判据（2026-11-19）：球体越出肺野的比例 + 球内平均 HU 同时命中才丢。
# 由来：三维里的结节是"以检测框中心为球心、框边长/2 为半径"的正球，从不裁剪，
# 于是 (a) 贴着胸膜的真结节会穿出胸膜，(b) 落在肋骨/胸壁/纵隔的假阳性整个球
# 吊在肺外。只靠几何分不开这两类，要叠加密度：真结节即使贴胸膜，球内主体仍是
# 含气肺实质（HU 远低于 -300）；假阳性球内是软组织/骨（HU 明显高于 -300）。
# 阈值实测（两例 45 个球，见 review/病灶越出肺叶_诊断_20261119.md）：
#   越出 >0 的 4 个：19.6%/-379、54.6%/-424、68.2%/-134、99.4%/+176
#   越出 =0 的 41 个：球内均 HU 最高 -267（最低 -880）
# 所以「越出>10% 且 球内均 HU>-300」正好把 -134/+176 两个肺外球拎出来，
# 与不越出群体的最高值 -267 还有 33HU 余量，零误杀。
# 注意：-379/-424 那两类（贴胸膜的真结节）**不会**被这条判据丢掉——它们球内
# 主体仍是肺气，要消除越界得靠裁剪（方案 A），这是判据的固有边界。
LESION_REJECT_OUT_FRAC = 0.10
LESION_REJECT_MIN_HU = -300.0
# 裁到肺野（方案 A，2026-11-19）：球体与肺野求交后，剩余体积不足原来的这个比例
# 就不画（等同于整球在肺外）。取 20% 的依据：XX 的两个贴胸膜真结节
# 裁完还剩 80.4% / 45.4%，都远在阈值之上；而球心落在肺外的假阳性裁完只剩几个
# 百分点，会被这里和上面的密度判据双重拦下。
LESION_CLIP_KEEP_MIN = 0.20

# 颜色按性质分，便于在三维里一眼区分「纯磨玻璃 / 部分实性 / 实性」
TYPE_COLOR = {
    "pure_ggo": [1.00, 0.82, 0.16],
    "part_solid": [1.00, 0.54, 0.24],
    "solid": [0.92, 0.93, 0.96],
    "unknown": [1.00, 0.82, 0.16],
    # 边界模糊、判为「考虑炎症」的磨玻璃：蓝色，与病灶的暖色区分
    "inflammation": [0.42, 0.66, 0.92],
}


def _sphere_local(shape, affine, spacing_mm, center_mm, diameter_mm):
    """世界坐标(mm) + 直径 -> 包围盒内的球体 (lo, hi, sub)。

    2026-11-19：这是 ``_sphere_from_world`` 的局部版。原实现每判一个灶都要
    分配并扫描全卷 1 亿体素的 bool 数组，逐病灶判定 24 个灶光分配就 2.4 GB、
    耗时 7.8 s/球。球的包围盒通常只有 20×20×20 体素，所有几何判定在块内做即可。

    用 affine 反解到体素索引，不直接拿 detector 的 center_voxel：后者是检测
    网络内部的坐标，轴序与 NIfTI 数组不一致的历史包袱（早期 build_ggo_mask
    就直接按 (z,y,x) 取过），换算一次比赌约定安全。
    """
    vox = _world_to_voxel(affine, center_mm)
    if vox is None:
        return None
    try:
        r = float(diameter_mm) / 2.0
    except (TypeError, ValueError):
        return None
    if not np.isfinite(r) or r <= 0:
        return None
    sp = np.asarray(spacing_mm, dtype=float).ravel()
    if sp.size != 3 or not np.all(sp > 0):
        sp = np.array([1.0, 1.0, 1.0])
    vox = np.asarray(vox, dtype=float)
    shape = np.asarray(shape, dtype=int)
    lo = np.maximum(0, np.floor(vox - r / sp).astype(int))
    hi = np.minimum(shape, np.ceil(vox + r / sp).astype(int) + 1)
    if np.any(hi <= lo):
        return None
    g = [(np.arange(lo[a], hi[a], dtype=np.float32) - vox[a]) * sp[a] for a in range(3)]
    d2 = (g[0][:, None, None] ** 2 + g[1][None, :, None] ** 2
          + g[2][None, None, :] ** 2)
    sub = (d2 <= r * r)
    return lo, hi, sub



def _parts_local(shape, affine, spacing_mm, parts, bridge_ratio=0.6):
    """多个成员球 + 连线胶囊的并集（融合磨玻璃影用），返回 (lo, hi, sub)。

    连续磨玻璃影的各个 DoG 峰值球往往互相不接触（中心距 30mm，半径只有
    7~9mm），直接并集会在三维里显示成 2~3 个分离球，看着还是"多个病灶"。
    这里按成员中心距的最小生成树，在相邻成员球之间补一段半径为
    ``bridge_ratio × 较小球半径`` 的胶囊，把同一片连续磨玻璃连成一个结构；
    胶囊只填成员之间的通道，不额外扩大外缘，形态仍由各成员球主导。
    """
    sp = np.asarray(spacing_mm, dtype=float).ravel()
    if sp.size != 3 or not np.all(sp > 0):
        sp = np.array([1.0, 1.0, 1.0])
    shape = np.asarray(shape, dtype=int)
    vs, rs = [], []
    for p in parts:
        try:
            vox = _world_to_voxel(affine, p["center_mm_ras"])
            r = float(p["diameter_mm"]) / 2.0
        except (KeyError, TypeError, ValueError):
            continue
        if vox is None or not np.isfinite(r) or r <= 0:
            continue
        vs.append(np.asarray(vox, dtype=float))
        rs.append(r)
    if not vs:
        return None
    vs = np.asarray(vs)
    rs = np.asarray(rs)
    lo = np.floor((vs - rs[:, None] / sp[None, :]).min(axis=0)).astype(int)
    hi = np.ceil((vs + rs[:, None] / sp[None, :]).max(axis=0)).astype(int) + 1
    lo = np.maximum(0, lo)
    hi = np.minimum(shape, hi)
    if np.any(hi <= lo):
        return None
    sub = np.zeros(tuple(int(v) for v in (hi - lo)), dtype=bool)
    g = [np.arange(lo[a], hi[a], dtype=np.float32) * sp[a] for a in range(3)]
    for v, r in zip(vs, rs):
        # 球：相对球心的物理 mm 坐标
        x = g[0] - v[0] * sp[0]
        y = g[1] - v[1] * sp[1]
        z = g[2] - v[2] * sp[2]
        sub |= (x[:, None, None] ** 2 + y[None, :, None] ** 2
                + z[None, None, :] ** 2) <= r * r
    if len(vs) >= 2:
        # 最小生成树（Prim），避免全连线造成多余的粗大胶囊
        n = len(vs)
        in_tree = [0]
        rest = list(range(1, n))
        edges = []
        while rest:
            best = None
            for a in in_tree:
                for b in rest:
                    d = float(np.linalg.norm((vs[a] - vs[b]) * sp))
                    if best is None or d < best[0]:
                        best = (d, a, b)
            _, a, b = best
            in_tree.append(b)
            rest.remove(b)
            edges.append((a, b))
        for a, b in edges:
            rb = float(bridge_ratio) * min(rs[a], rs[b])
            if rb <= 0.5:
                continue
            # 以 a 为原点，胶囊轴向 b-a
            P = np.stack(np.meshgrid(g[0] - vs[a][0] * sp[0],
                                     g[1] - vs[a][1] * sp[1],
                                     g[2] - vs[a][2] * sp[2],
                                     indexing="ij"), axis=-1)
            V = (vs[b] - vs[a]) * sp
            vv = float(np.dot(V, V))
            if vv <= 1e-6:
                continue
            t = np.clip((P[..., 0] * V[0] + P[..., 1] * V[1]
                         + P[..., 2] * V[2]) / vv, 0.0, 1.0)
            dist2 = ((P[..., 0] - t * V[0]) ** 2
                     + (P[..., 1] - t * V[1]) ** 2
                     + (P[..., 2] - t * V[2]) ** 2)
            sub |= dist2 <= rb * rb
    if not sub.any():
        return None
    return lo, hi, sub



def _actual_shape_local(shape, affine, spacing_mm, parts, hu, lung,
                        sigma_mm=None, pad_mm=None, fracs=None,
                        max_ratio=3.0, min_vox=20, close_it=None):
    """按 CT 上的实际密度形态分割磨玻璃病灶，返回局部掩膜 (lo, hi, sub, info)。

    球体 / 胶囊只能表达"多大、在哪"，表达不了片状、分叶、条片状的真实轮廓。
    这里以检测给出的候选位置与基线为引导，在原始 CT 网格上按实际密度把整片
    磨玻璃分割出来：
      1. 把肺野内的高密度（血管、胸壁、实性核心，>= -150 HU）先设为 -1000，
         再做高斯去噪（默认 sigma=2mm，薄层低剂量噪声大，不降噪会把正常肺
         噪点连成海绵状假边界）；
      2. 局部正常肺基线 base = 各候选周围 [R+3, R+6]mm 环带平滑密度的中位数，
         病灶核心密度 core = 种子区（各候选 3mm 球内）平滑密度的 p90；
      3. 阈值 thr = base + frac·(core-base)（frac 默认 0.45，与 50% 对比等值面口径接近），取阈值掩膜做
         小半径闭运算连接碎点、保留包含全部候选种子的那个连通域，并填内部孔洞
         （穿过病灶的血管）。
      4. 若体积相对成员球并集 > max_ratio（疑似阈值过低连到邻近片影），依次
         提高 frac 重试；若多个种子分属不同连通域，依次降低 frac 重试。
    分割失败（核心对比度不足、贴到 ROI 边缘、找不到单一连通域）返回 None，
    由调用方退回成员球 / 单球。

    info 含 frac、threshold_hu、baseline_hu、core_hu、volume_cm3、voxels 等，
    供报告记录实际形态参数。
    """
    from scipy import ndimage as ndi
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist

    sp = np.asarray(spacing_mm, dtype=float).ravel()
    if sp.size != 3 or not np.all(sp > 0):
        return None
    shape = np.asarray(shape, dtype=int)
    if hu is None or lung is None:
        return None
    if sigma_mm is None:
        sigma_mm = float(os.environ.get("LESION_GGO_SHAPE_SIGMA_MM", 2.0))
    if pad_mm is None:
        pad_mm = float(os.environ.get("LESION_GGO_SHAPE_PAD_MM", 8.0))
    if close_it is None:
        close_it = int(float(os.environ.get("LESION_GGO_SHAPE_CLOSE", 2)))
    if fracs is None:
        # 默认 0.45：与 _refine_diameter 的「50% 对比等值面」口径接近
        f0 = float(os.environ.get("LESION_GGO_SHAPE_FRAC", 0.45))
        fracs = (f0, f0 + 0.10, f0 + 0.20, f0 - 0.05, f0 - 0.10, f0 - 0.15)

    parsed = []
    for p in (parts or []):
        try:
            v = p.get("center_voxel")
            if v is None:
                v = _world_to_voxel(affine, p["center_mm_ras"])
            if v is None:
                continue
            v = [float(x) for x in v]
            if len(v) != 3:
                continue
            r = float(p.get("diameter_mm") or 0.0) / 2.0
        except (KeyError, TypeError, ValueError):
            continue
        if r <= 0:
            continue
        parsed.append((np.asarray(v, float), r))
    if not parsed:
        return None
    parsed.sort(key=lambda t: -t[1])
    ball_vol = sum(4.0 / 3.0 * np.pi * (r ** 3) for _v, r in parsed) / 1000.0

    lo_f = np.array([v - (r + pad_mm) / sp for v, r in parsed]).min(axis=0)
    hi_f = np.array([v + (r + pad_mm) / sp for v, r in parsed]).max(axis=0)
    lo = np.maximum(0, np.floor(lo_f).astype(int))
    hi = np.minimum(shape, np.ceil(hi_f).astype(int) + 1)
    if np.any(hi <= lo):
        return None
    sl = tuple(slice(int(lo[a]), int(hi[a])) for a in range(3))

    h = np.asarray(hu[sl], dtype=np.float32)
    lg = np.asarray(lung[sl], dtype=bool).copy()
    if not lg.any():
        return None
    # 胸膜面内缩 1 体素，去掉肺-胸壁界面的部分容积高密度
    lg = ndi.binary_erosion(lg, iterations=1)
    paren = lg & (h < -150.0)
    if not paren.any():
        return None
    hc = np.where(paren, h, -1000.0).astype(np.float32)
    sm = ndi.gaussian_filter(hc, np.asarray(sigma_mm, float) / sp)

    g = [np.arange(int(lo[a]), int(hi[a]), dtype=np.float32) for a in range(3)]

    def _dist(c):
        return np.sqrt(((g[0][:, None, None] - c[0]) * sp[0]) ** 2
                       + ((g[1][None, :, None] - c[1]) * sp[1]) ** 2
                       + ((g[2][None, None, :] - c[2]) * sp[2]) ** 2)

    v0, r0 = parsed[0]
    d0 = _dist(v0)
    ring = paren & (d0 >= r0 + 3.0) & (d0 <= r0 + 6.0)
    if int(ring.sum()) < 10:
        return None
    base = float(np.median(sm[ring]))
    seed_parts = []
    for v, _r in parsed:
        d = _dist(v)
        s = (d <= 9.0) & paren
        if not s.any():
            s = (d <= 25.0) & paren
        if not s.any():
            return None
        seed_parts.append(s)
    # 核心密度：各成员种子区 p90 的最大值（取最密的那处定对比度；
    # 融合片影里密度低的成员会拉低整体 p90，阈值偏低会把周围淡片影全吞进来）
    part_cores = [float(np.percentile(sm[s], 90)) for s in seed_parts if s.any()]
    if not part_cores:
        return None
    core = max(part_cores)
    con = core - base
    if con < 20.0:
        return None

    for fr in fracs:
        if fr <= 0.05 or fr >= 0.95:
            continue
        thr = base + float(fr) * con
        m = (sm > thr) & paren
        if not m.any():
            continue
        if int(close_it) > 0:
            m = ndi.binary_closing(m, structure=ndi.generate_binary_structure(3, 1),
                                   iterations=int(close_it))
        lab, n = ndi.label(m, structure=np.ones((3, 3, 3), dtype=int))
        if n == 0:
            continue
        if len(parsed) > 1:
            id_sets = []
            for s in seed_parts:
                ids = set(int(x) for x in np.unique(lab[s & m]) if x)
                if not ids:
                    break
                id_sets.append(ids)
            if len(id_sets) != len(parsed):
                continue
            common = set.intersection(*id_sets)
            if not common:
                continue
            main = max(common, key=lambda i: int((lab == i).sum()))
        else:
            ids = [int(x) for x in np.unique(lab[seed_parts[0] & m]) if x]
            if not ids:
                continue
            main = max(ids, key=lambda i: int(((lab == i) & seed_parts[0]).sum()))
        keep = ndi.binary_fill_holes(lab == main)
        nv = int(keep.sum())
        if nv < int(min_vox):
            continue
        vol = nv * float(np.prod(sp)) / 1000.0
        ratio = vol / max(ball_vol, 1e-6)
        touch = any(bool(keep.take([0, -1], axis=a).any()) for a in range(3))
        if touch or ratio > float(max_ratio) or ratio < 0.05:
            continue
        idx = np.where(keep)
        pts = np.stack([(idx[a] + lo[a]) * sp[a] for a in range(3)], axis=1)
        try:
            hp = pts[ConvexHull(pts).vertices]
            cal = float(pdist(hp).max()) if len(hp) > 1 else 0.0
        except Exception:
            cal = 0.0
        ext = [round(float((idx[a].max() - idx[a].min() + 1) * sp[a]), 1)
               for a in range(3)]
        info = {
            "model": "actual",
            "method": "density_isosurface",
            "frac": round(float(fr), 2),
            "threshold_hu": round(float(thr), 1),
            "baseline_hu": round(base, 1),
            "core_hu": round(core, 1),
            "sigma_mm": round(float(sigma_mm), 2),
            "pad_mm": round(float(pad_mm), 1),
            "voxels": nv,
            "volume_cm3": round(vol, 3),
            "ball_volume_cm3": round(ball_vol, 3),
            "caliper_mm": round(cal, 1),
            "extent_mm": ext,
            "parts": len(parsed),
        }
        return (np.asarray(lo, dtype=int), np.asarray(hi, dtype=int), keep, info)
    return None


def _sphere_from_world(shape, affine, spacing_mm, center_mm, diameter_mm):
    """世界坐标(mm) + 直径 -> 全卷 bool 球体掩膜（保留给外部调用）。

    内部走 ``_sphere_local``，几何逐体素一致：全卷掩膜只是在包围盒外补 False。
    """
    got = _sphere_local(shape, affine, spacing_mm, center_mm, diameter_mm)
    if got is None:
        return None
    lo, hi, sub = got
    mask = np.zeros(tuple(int(v) for v in shape), dtype=bool)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub
    return mask


def _clip_sphere_to_lung(sub, lung_sub, keep_min=0.20):
    """把包围盒内的球体裁到肺野内（方案 A，2026-11-19 的局部版）。

    球体的越出部分落在胸膜外，本来就不属于肺结构；切掉后球贴着胸膜，
    三维里不再穿出肺表面。裁剪后可能有多个碎块（球跨叶间裂/被血管分隔），
    只保留最大的一块，避免一个结节出多块网格。

    只操作 ``sub`` / ``lung_sub`` 这两个同尺寸的块，不回全卷。
    返回 (new_sub, kept_ratio)；keep_min 以下视为"整个球在肺外"，返回 None。
    """
    n_all = int(sub.sum())
    if not n_all:
        return None, 0.0
    inter = sub & lung_sub
    n_keep = int(inter.sum())
    if n_keep == 0:
        return None, 0.0
    ratio = n_keep / float(n_all)
    if ratio < float(keep_min):
        return None, ratio

    if n_keep == n_all:
        return sub, ratio          # 完全在肺内，省掉一次拷贝

    from scipy import ndimage as ndi

    idx = np.where(inter)          # 局部块里的索引，最多几万点
    lo = [max(0, int(a.min()) - 1) for a in idx]
    hi = [int(a.max()) + 2 for a in idx]
    csub = inter[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    cc, ncc = ndi.label(csub)
    if ncc > 1:
        sizes = np.bincount(cc.ravel())
        sizes[0] = 0
        csub = (cc == int(sizes.argmax()))
    out = np.zeros(sub.shape, dtype=bool)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = csub
    return out, ratio


def _clip_to_lung(mask, lung, keep_min=0.20):
    """全卷版裁剪（兼容外部调用），逻辑与 ``_clip_sphere_to_lung`` 相同。"""
    n_all = int(mask.sum())
    if not n_all:
        return None, 0.0
    inter = mask & lung
    idx = np.where(inter)
    n_keep = int(idx[0].size)
    if n_keep == 0:
        return None, 0.0
    ratio = n_keep / float(n_all)
    if ratio < float(keep_min):
        return None, ratio

    if n_keep == n_all:
        return mask, ratio          # 完全在肺内，省掉一次拷贝

    from scipy import ndimage as ndi

    lo = [max(0, int(a.min()) - 1) for a in idx]
    hi = [int(a.max()) + 2 for a in idx]
    sub = inter[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    cc, ncc = ndi.label(sub)
    if ncc > 1:
        sizes = np.bincount(cc.ravel())
        sizes[0] = 0
        sub = (cc == int(sizes.argmax()))
    out = np.zeros(mask.shape, dtype=bool)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub
    return out, ratio


def paint_lesion(arr, entry):
    """把一个病灶的标签写进标签体。

    entry 带 bbox + sub 时只写包围盒那块 —— ``arr[sl]`` 是基本切片视图，
    对视图做布尔赋值直接落回原数组。没有 bbox 的旧条目回退到全卷掩膜。
    """
    lab = int(entry["label"])
    bb = entry.get("bbox")
    sub = entry.get("sub")
    if bb is not None and sub is not None:
        view = arr[bb[0]:bb[3], bb[1]:bb[4], bb[2]:bb[5]]
        view[sub] = lab
        return
    arr[entry["mask"]] = lab



def _split_entry_overlaps(entries, items_by_id, spacing_mm, log=None, affine=None):
    """相邻磨玻璃按实际形态分割后可能重叠，按「离哪个病灶中心更近」划界。

    12.5mm 与 10.1mm 两处相邻磨玻璃扩张后的实际密度掩膜会盖到同一片区域；
    绘制时后来的标签会把先画的挖掉一块，导致体积与报告不一致、形态缺角。
    这里在病灶之间按各自候选中心（融合病灶取最近成员中心）的物理距离做
    Voronoi 划分：重叠体素归中心更近的一方，并同步更新条目 sub/mask、
    lesions.json 的 volume_cm3 与 shape 里的体积/跨度。
    """
    if len(entries) < 2:
        return
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist

    sp = np.asarray(spacing_mm, dtype=float).ravel()

    def _centers(e):
        it = items_by_id.get(e.get("id")) or {}
        mg = (it.get("merged") or {}).get("members") or []
        pts = []
        for p in mg:
            v = p.get("center_voxel")
            if v is None and p.get("center_mm_ras") is not None and affine is not None:
                v = _world_to_voxel(affine, p["center_mm_ras"])
            if v is not None:
                pts.append(np.asarray(v, float))
        if not pts:
            v = it.get("center_voxel")
            if v is not None:
                pts.append(np.asarray(v, float))
        return pts

    centers = {id(e): _centers(e) for e in entries}
    touched = set()
    for a in range(len(entries)):
        ea = entries[a]
        ba = ea["bbox"]
        for b in range(a + 1, len(entries)):
            eb = entries[b]
            bb = eb["bbox"]
            lo = [max(ba[0], bb[0]), max(ba[1], bb[1]), max(ba[2], bb[2])]
            hi = [min(ba[3], bb[3]), min(ba[4], bb[4]), min(ba[5], bb[5])]
            if any(hi[k] <= lo[k] for k in range(3)):
                continue
            sla = tuple(slice(lo[k] - ba[k], hi[k] - ba[k]) for k in range(3))
            slb = tuple(slice(lo[k] - bb[k], hi[k] - bb[k]) for k in range(3))
            if ea["sub"].shape[0] == 0 or eb["sub"].shape[0] == 0:
                continue
            if (sla[0].stop > ea["sub"].shape[0] or sla[1].stop > ea["sub"].shape[1]
                    or sla[2].stop > ea["sub"].shape[2]):
                continue
            if (slb[0].stop > eb["sub"].shape[0] or slb[1].stop > eb["sub"].shape[1]
                    or slb[2].stop > eb["sub"].shape[2]):
                continue
            ova = ea["sub"][sla] & eb["sub"][slb]
            if not ova.any():
                continue
            ii = np.where(ova)
            coords = np.stack([ii[k] + lo[k] for k in range(3)], axis=1).astype(float)
            ca, cb = centers[id(ea)], centers[id(eb)]
            if not ca or not cb:
                continue

            def _dmin(coords_, cs):
                d = np.full(len(coords_), 1e18)
                for c in cs:
                    dd = np.sqrt((((coords_ - c) * sp) ** 2).sum(axis=1))
                    d = np.minimum(d, dd)
                return d

            da, db = _dmin(coords, ca), _dmin(coords, cb)
            to_a = da <= db
            to_b = ~to_a
            if to_a.any():
                pts = coords[to_a].astype(int)
                eb["mask"][pts[:, 0], pts[:, 1], pts[:, 2]] = False
            if to_b.any():
                pts = coords[to_b].astype(int)
                ea["mask"][pts[:, 0], pts[:, 1], pts[:, 2]] = False
            touched.update([id(ea), id(eb)])

    if not touched:
        return
    for e in entries:
        if id(e) not in touched:
            continue
        bb = e["bbox"]
        sl = (slice(bb[0], bb[3]), slice(bb[1], bb[4]), slice(bb[2], bb[5]))
        sub = np.ascontiguousarray(e["mask"][sl])
        # 划界可能在边角留下孤立体素：只保留最大连通块，保证一个病灶一条单连通网格
        try:
            from scipy import ndimage as _ndi
            _lb, _n = _ndi.label(sub, structure=np.ones((3, 3, 3), dtype=int))
            if _n > 1:
                _sz = np.bincount(_lb.ravel())
                _sz[0] = 0
                sub = (_lb == int(_sz.argmax()))
                e["mask"][sl] = sub
        except Exception:
            pass
        e["sub"] = sub
        idx = np.where(sub)
        nv = int(idx[0].size)
        if nv == 0:
            if log is not None:
                log("    重叠划分后 %s 为空（保留空掩膜）" % e.get("name"))
            continue
        vol = round(nv * float(np.prod(sp)) / 1000.0, 3)
        pts = np.stack([(idx[k] + bb[k]) * sp[k] for k in range(3)], axis=1)
        ext = [round(float((idx[k].max() - idx[k].min() + 1) * sp[k]), 1)
               for k in range(3)]
        try:
            hp = pts[ConvexHull(pts).vertices]
            cal = round(float(pdist(hp).max()) if len(hp) > 1 else 0.0, 1)
        except Exception:
            cal = 0.0
        info = e.get("shape")
        if isinstance(info, dict):
            info["volume_cm3"] = vol
            info["voxels"] = nv
            info["extent_mm"] = ext
            info["caliper_mm"] = cal
            info["overlap_partitioned"] = True
        it = items_by_id.get(e.get("id"))
        if it is not None:
            it["volume_cm3"] = vol
            if it.get("shape") is not None:
                it["shape"]["volume_cm3"] = vol
                it["shape"]["voxels"] = nv
                it["shape"]["extent_mm"] = ext
                it["shape"]["caliper_mm"] = cal
                it["shape"]["overlap_partitioned"] = True
        if log is not None:
            log("    相邻病灶重叠按最近中心划分：%s -> %.2fcm³（%d 体素）"
                % (e.get("name"), vol, nv))


def build_lesion_masks(report, shape, affine, spacing_mm,
                       label_base=LESION_LABEL_BASE,
                       min_mm=LESION_MIN_MM,
                       min_mm_faint=LESION_MIN_MM_FAINT,
                       max_items=LESION_MAX_ITEMS,
                       log=None, hu=None, lung=None,
                       reject_out_frac=LESION_REJECT_OUT_FRAC,
                       reject_min_hu=LESION_REJECT_MIN_HU,
                       clip_lung=True,
                       clip_keep_min=LESION_CLIP_KEEP_MIN):
    """逐病灶生成独立标签掩膜与结构登记。

    返回 (entries, skipped)。entries 每项：
      {label, key, name, color, role, diameter_mm, mask, id, type, type_cn,
       bbox, sub}
    编号按直径从大到小连续排（结节1 是最大的），跳过的极小病灶不占号，
    这样「结节1..N」始终是完整的一段，读起来不会断号。

    ``mask`` 是全卷布尔掩膜（兼容老调用方）；``bbox`` + ``sub`` 是同一块几何
    的局部表示，写入标签体时用 ``paint_lesion`` 走局部路径即可，不必再对
    1 亿体素的全卷做布尔赋值。

    `hu` + `lung` 都给出时启用肺外丢弃判据（2026-11-19）：
    球体有 >reject_out_frac 的体素落在肺野之外，**且**球内平均 HU 高于
    reject_min_hu（即球里装的不是含气肺实质，而是胸壁/骨/纵隔），
    就判定为肺外假阳性，不画进三维（仍留在 lesions.json 供复核）。
    只有两条同时成立才丢：真实胸膜下结节虽然贴着胸膜，球内主体仍是肺气。

    另外 `clip_lung` 打开时（需要 `lung`），球体一律裁到肺野内：越出胸膜
    的那部分切掉，球贴着胸膜，三维里不再穿出肺表面；裁完不足
    `clip_keep_min` 的视为整球在肺外，同样丢弃。直径标注仍是检测框
    尺寸（不是裁剪后的几何尺寸），裁剪比例记在 report 条目的 clip_kept 里。

    副作用：把 report["items"] 里的 in_3d / structure_key / structure_name
    按实际绘制情况回填，lesions.json 因此能对上三维里那一条；
    被丢弃的条目额外写 drop_reason。
    """
    items = list((report or {}).get("items") or [])
    if not items or shape is None or affine is None:
        return [], 0
    items_by_id = {}
    for _it in items:
        if _it.get("id") is not None:
            items_by_id[_it.get("id")] = _it
    entries = []
    skipped = 0
    dropped = 0
    dropped_names = []
    trimmed = []
    seq = 0
    use_reject = (hu is not None and lung is not None)
    use_clip = (lung is not None and bool(clip_lung))
    use_ggo_shape = (os.environ.get("LESION_GGO_SHAPE", "1") != "0")
    for it in items:
        try:
            d = float(it.get("diameter_mm") or 0.0)
        except (TypeError, ValueError):
            d = 0.0
        # 软通道候选（敏感模式补的淡磨玻璃）单独卡更高下限：它们的框虚高、
        # 误判集中在 4~6mm 这一档（见 LESION_MIN_MM_FAINT 注释）
        thr = float(min_mm_faint) if it.get("faint_only") else float(min_mm)
        if (d < max(1.0, thr) or len(entries) >= max(0, int(max_items))
                or not it.get("center_mm_ras")):
            skipped += 1
            it["in_3d"] = False
            if d and d < max(1.0, thr):
                it["drop_reason"] = "below_min_mm: %.1f < %.1f%s" % (
                    d, max(1.0, thr), " (faint)" if it.get("faint_only") else "")
            continue
        _mg = it.get("merged") or {}
        _parts = _mg.get("members") or []
        _typ = it.get("type") or "unknown"
        _shape_info = None
        got = None
        # 磨玻璃按 CT 实际密度形态分割（2026-12-28）：不再用球体/胶囊拼出病灶。
        # 实性结节仍用球体；分割失败（对比度不足/不连通）退回原方案。
        if use_ggo_shape and hu is not None and lung is not None and _typ != "solid":
            _sp_parts = _parts if len(_parts) >= 2 else [{
                "center_mm_ras": it.get("center_mm_ras"),
                "center_voxel": it.get("center_voxel"),
                "diameter_mm": d,
            }]
            try:
                _res = _actual_shape_local(shape, affine, spacing_mm, _sp_parts,
                                           hu, lung)
            except Exception as _e:
                _res = None
                if log is not None:
                    log("    实际形态分割失败 D%s %.1fmm: %s（退回球体）"
                        % (int(it.get("id") or 0), d, _e))
            if _res is not None:
                lo, hi, sub, _shape_info = _res
                got = (lo, hi, sub)
                if log is not None:
                    log("    实际形态 D%s %.1fmm: 阈值 %.0fHU(基线 %.0f/核心 %.0f) "
                        "体积 %.2fcm³ 跨度 %.1fmm"
                        % (int(it.get("id") or 0), d,
                           _shape_info["threshold_hu"], _shape_info["baseline_hu"],
                           _shape_info["core_hu"], _shape_info["volume_cm3"],
                           _shape_info["caliper_mm"]))
        if got is None:
            if len(_parts) >= 2:
                got = _parts_local(shape, affine, spacing_mm, _parts)
            else:
                got = _sphere_local(shape, affine, spacing_mm, it["center_mm_ras"], d)
        if got is None:
            skipped += 1
            it["in_3d"] = False
            continue
        lo, hi, sub = got
        n_all = int(sub.sum())
        if not n_all:
            skipped += 1
            it["in_3d"] = False
            continue
        # 以下全部在包围盒块里做：肺野 / CT 也只切同尺寸的一块出来。
        # 旧实现每个球都要在全卷上做 & ~lung、hu[mask]、np.where，1 亿体素。
        sl = (slice(int(lo[0]), int(hi[0])),
              slice(int(lo[1]), int(hi[1])),
              slice(int(lo[2]), int(hi[2])))
        if use_reject:
            n_out = n_all - int((sub & lung[sl]).sum())
            out_frac = (n_out / float(n_all)) if n_all else 0.0
            mean_hu = None
            if out_frac > float(reject_out_frac):
                mean_hu = float(np.asarray(hu[sl][sub], dtype=np.float32).mean())
            if mean_hu is not None and mean_hu > float(reject_min_hu):
                dropped += 1
                dropped_names.append("D%d %.1fmm（越出%.0f%%，HU%.0f）"
                                     % (int(it.get("id") or 0), d,
                                        100.0 * out_frac, mean_hu))
                it["in_3d"] = False
                it["drop_reason"] = ("sphere_outside_lung: out=%.2f hu=%.1f"
                                     % (out_frac, mean_hu))
                if log is not None:
                    log("    丢弃 D%s %.1fmm：球体 %.0f%% 在肺野外，球内均 HU %.0f"
                        "（肺外假阳性）"
                        % (int(it.get("id") or 0), d, 100.0 * out_frac, mean_hu))
                del sub
                continue
        if use_clip:
            clipped, kept = _clip_sphere_to_lung(sub, lung[sl], clip_keep_min)
            if clipped is None:
                dropped += 1
                dropped_names.append("D%d %.1fmm（裁后仅剩%.0f%%）"
                                     % (int(it.get("id") or 0), d, 100.0 * kept))
                it["in_3d"] = False
                it["drop_reason"] = "clip_outside_lung: kept=%.2f" % kept
                if log is not None:
                    log("    丢弃 D%s %.1fmm：球体裁到肺野后只剩 %.0f%%（整球在肺外）"
                        % (int(it.get("id") or 0), d, 100.0 * kept))
                del sub
                continue
            if clipped is not sub:
                trimmed.append("D%d 裁%.0f%%" % (int(it.get("id") or 0),
                                                100.0 * (1.0 - kept)))
                it["clip_kept"] = round(float(kept), 3)
                del sub
                sub = clipped
        seq += 1
        key = "nodule_%d" % seq
        typ = it.get("type") or "unknown"
        # 边界清晰→病灶（沿用「结节N」）；边界模糊→「考虑炎症」（名字与颜色分开显示）
        nat = it.get("nature") or (it.get("margin") or {}).get("nature")
        infl = (nat == "inflammation")
        name = ("炎症%d %.1fmm" if infl else "结节%d %.1fmm") % (seq, d)
        # 全卷掩膜照旧给出（外部脚本/GUI 可能直接用），但调用方优先走
        # bbox + sub 的局部写入路径：病灶只占全卷万分之几，全卷布尔赋值
        # 每个球要扫 1 亿体素，24 个球就是 24 遍。
        full = np.zeros(tuple(int(v) for v in shape), dtype=bool)
        full[sl] = sub
        entries.append({
            "label": int(label_base) + seq - 1,
            "key": key,
            "name": name,
            "color": (TYPE_COLOR["inflammation"] if infl
                      else TYPE_COLOR.get(typ, TYPE_COLOR["unknown"])),
            "role": "lesion",
            "nature": nat,
            "nature_cn": NATURE_CN.get(nat),
            "inflammation": bool(infl),
            "margin": it.get("margin"),
            "diameter_mm": round(d, 1),
            "merged_count": int(_mg.get("count") or len(_parts)) if _parts else 0,
            "shape_model": ("actual" if _shape_info is not None
                            else ("merged_parts" if len(_parts) >= 2 else "sphere")),
            "shape": _shape_info,
            "type": typ,
            "type_cn": it.get("type_cn"),
            "id": it.get("id"),
            # 敏感模式独有（软通道 / 组回退）：网页端「显示淡磨玻璃」开关按此过滤
            "faint_only": bool(it.get("faint_only")),
            "mask": full,
            "bbox": (int(lo[0]), int(lo[1]), int(lo[2]),
                     int(hi[0]), int(hi[1]), int(hi[2])),
            "sub": sub,
        })
        it["in_3d"] = True
        it["structure_key"] = key
        it["structure_name"] = name
        if _shape_info is not None:
            # 三维按实际形态分割后，报告体积换成真实分割体积并记录形态参数
            it["volume_cm3"] = round(float(_shape_info["volume_cm3"]), 3)
            it["volume_source"] = "segmentation"
            it["shape_model"] = "actual"
            it["shape"] = _shape_info
        elif len(_parts) >= 2:
            it["shape_model"] = "merged_parts"

    # 相邻磨玻璃实际形态掩膜可能互相重叠：按离病灶中心更近划界，避免后画覆盖先画
    try:
        _split_entry_overlaps(entries, items_by_id, spacing_mm, log=log, affine=affine)
    except Exception as _e:
        if log is not None:
            log("    ! 相邻病灶重叠划分失败: %s" % _e)

    if log is not None:
        if entries:
            log(
                "  逐病灶结节：%d 个独立结构（%s），标签 %d~%d"
                % (len(entries),
                   " / ".join(e["name"] for e in entries[:6])
                   + (" …" if len(entries) > 6 else ""),
                   entries[0]["label"], entries[-1]["label"]))
        if dropped:
            log("    其中 %d 个判为肺外假阳性已丢弃（%s；仍在 lesions.json，"
                "标记 in_3d=false）"
                % (dropped,
                   " / ".join(dropped_names[:6])
                   + (" …" if len(dropped_names) > 6 else "")))
        if trimmed:
            log("    裁到肺野内：%d 个（%s），球体不再穿出胸膜"
                % (len(trimmed),
                   " / ".join(trimmed[:6]) + (" …" if len(trimmed) > 6 else "")))
        if skipped:
            log("    另有 %d 个候选未画入三维（<%.0fmm，敏感模式的淡磨玻璃需 ≥%.0fmm；"
                "仍在 lesions.json）"
                % (skipped, max(1.0, float(min_mm)),
                   max(1.0, float(min_mm_faint))))
    return entries, skipped + dropped

