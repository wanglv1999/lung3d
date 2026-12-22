"""18 肺段分割（ImPulSe）+ 网格化，供 lung3d_reconstruct 调用。

模型输入 9 通道：airway / artery / vein + 6 类肺叶 one-hot，输出 19 类
（0 背景 + 18 段）。权重约 320 MB，推理需要 GPU。

为什么接进来：肺段是肺叶的下一级解剖单位，亚肺叶切除、穿刺定位都要看它。
肺叶自 2026-10-26 起不再上网页（用户决定），但它仍是本模型的输入通道之一，
所以管线里照常算、只是不输出。

代码与权重的默认位置按 E:\\lung3D 归档布局探测，也可用环境变量覆盖：
    SEG_CODE_ROOT   官方代码目录（含 configs/ models/ utils/）
    SEG_SCRIPT_ROOT 含 train_local.py 的目录
    SEG_MODEL_DIR   模型包目录（含 weights.pth 与 label_map.json）
"""
import json
import os
import sys
import tempfile
from pathlib import Path

# 必须先于 nibabel / SimpleITK / VTK 加载 torch。
# 这几个库会带入自己的运行时 DLL，之后 torch 的 c10.dll 就会
# [WinError 1114] 初始化失败（实测：单 import nibabel 就能触发）。
# lung3d_reconstruct 顶部已有同样一段，这里再加一次是为了本模块能独立运行/测试。
try:
    import torch  # noqa: F401
except Exception:
    pass

import numpy as np

# 段编号规范（2026-10-26）：解剖学 S 号 + 侧别前缀 R/L。
# 左肺没有 S7（左下叶内基底段缺如），左上叶尖后段 S1+S2 合并为 LS1+2，
# 所以 16~18 对应 S8/S9/S10 而不是 S7/S8/S9。
SEG_KEYS = {
    1: "RS1", 2: "RS2", 3: "RS3", 4: "RS4", 5: "RS5",
    6: "RS6", 7: "RS7", 8: "RS8", 9: "RS9", 10: "RS10",
    11: "LS1+2", 12: "LS3", 13: "LS4", 14: "LS5",
    15: "LS6", 16: "LS8", 17: "LS9", 18: "LS10",
}
SEG_CN = {
    1: "右肺上叶尖段", 2: "右肺上叶后段", 3: "右肺上叶前段",
    4: "右肺中叶外侧段", 5: "右肺中叶内侧段",
    6: "右肺下叶背段", 7: "右肺下叶内基底段", 8: "右肺下叶前基底段",
    9: "右肺下叶外基底段", 10: "右肺下叶后基底段",
    11: "左肺上叶尖后段", 12: "左肺上叶前段",
    13: "左肺上叶上舌段", 14: "左肺上叶下舌段",
    15: "左肺下叶背段", 16: "左肺下叶前基底段",
    17: "左肺下叶外基底段", 18: "左肺下叶后基底段",
}
# 同侧相邻叶相近色系、左右肺主色区分（右红橙系 / 左蓝绿系）
SEG_COLORS = {
    1: "#E6194B", 2: "#F58220", 3: "#FFD21E", 4: "#C48B00", 5: "#8C5A00",
    6: "#B8322F", 7: "#E06A3B", 8: "#F2A33C", 9: "#A8452B", 10: "#7A2E1E",
    11: "#1F6FB2", 12: "#2E9BD6", 13: "#54C4E0", 14: "#1B4F86",
    15: "#3F8F6B", 16: "#5BC08C", 17: "#2A6E52", 18: "#7FD1A8",
}

# 肺叶 -> 0-5 标签。顺序必须与训练时 prepare_cache 的 LOBE_MAP 一致：
# 模型是按「右肺上叶=1、右肺中叶=2、右肺下叶=3、左肺上叶=4、左肺下叶=5」
# 学出来的，顺序错了 18 段会整体错位（看起来像左右反了）。
LOBE_TO_MODEL = {
    "lung_upper_lobe_right": 1,
    "lung_middle_lobe_right": 2,
    "lung_lower_lobe_right": 3,
    "lung_upper_lobe_left": 4,
    "lung_lower_lobe_left": 5,
}

IN_RES = (128, 128, 128)

# ---------------------------------------------------------- 滑窗工具的内置副本
# train/scripts/grid_utils.py 只有 57 行，但 predict() 在函数开头就 import 它，
# 缺了会让整段肺段丢光——2026-11-19 在桌面发布目录（AppData\Local\Programs\
# Lung3D）实测就是 "No module named 'grid_utils'"。那个目录不是仓库副本，
# train/scripts 不在旁边，所以这里留一份与训练目录逐位相同的实现兜底。
# 注意：只在 import 失败时使用，数值必须与 train/scripts/grid_utils.py 一致，
# 否则滑窗降级（win>0）的融合结果会变。
_WIN_MIN_WEIGHT = 0.05


def _window_weights_1d(win):
    """长度 win 的一维融合权重，处处严格为正，中心最高、两端最低但不为 0。"""
    win = int(win)
    if win < 2:
        raise ValueError("滑窗尺寸 win 必须 >= 2，实际 %r" % (win,))
    w = np.sin(np.linspace(0.0, np.pi, win + 2)[1:-1]) ** 2
    return (_WIN_MIN_WEIGHT + (1.0 - _WIN_MIN_WEIGHT) * w).astype(np.float32)


def _window_weights_3d(win):
    cw = _window_weights_1d(win)
    return (cw[:, None, None] * cw[None, :, None] * cw[None, None, :]).astype(np.float32)


def _window_starts(n, win, stride=None):
    """窗口起点列表；保证最后一个窗口贴住 n-win，且步长恒 >= 1。"""
    n, win = int(n), int(win)
    if win < 2 or win > n:
        raise ValueError("滑窗尺寸 win 必须落在 [2, %d]，实际 %d" % (n, win))
    s = int(stride) if stride else max(1, win // 2)
    s = max(1, s)
    r = list(range(0, n - win + 1, s))
    if not r or r[-1] != n - win:
        r.append(n - win)
    return r


# 候选目录：先按项目根相对推导，再退回旧的 Windows 绝对路径。
# 相对推导让同一份代码在两边都能自己找到位置：
#   Windows: <root> = E:\         -> E:\lung3d_train\code
#   Linux:   <root> = ~/lung3D    -> ~/lung3D/lung3d_train/code
# 环境变量（_first_dir 的 env_name）优先级最高，可任意覆盖。
_HERE_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _HERE_DIR.parent

_DEFAULT_CODE_DIRS = [
    str(_ROOT_DIR / "lung3d_train" / "code"),
    str(_ROOT_DIR / "train" / "code"),
    str(_ROOT_DIR / "lung3D" / "07_肺段训练" / "官方代码"),
    r"E:\lung3D\07_肺段训练\官方代码",
    r"E:\lung3d_train\code",
]
_DEFAULT_SCRIPT_DIRS = [
    str(_ROOT_DIR / "lung3d_train"),
    str(_ROOT_DIR / "train"),
    str(_ROOT_DIR / "lung3D" / "07_肺段训练" / "脚本"),
    r"E:\lung3D\07_肺段训练\脚本",
    r"E:\lung3d_train",
]
_DEFAULT_MODEL_DIRS = [
    str(_ROOT_DIR / "lung3d_train" / "model" / "lungsegment_v1"),
    str(_ROOT_DIR / "lung3D" / "03_模型" / "lungsegment_v1"),
    r"E:\lung3D\03_模型\lungsegment_v1",
    r"E:\lung3d_train\model\lungsegment_v1",
]

_model_cache = {"model": None, "dev": None, "cfg": None}


def _first_dir(env_name, defaults, marker):
    """按 环境变量 -> 默认候选 的顺序找第一个含 marker 的目录。"""
    cands = []
    v = (os.environ.get(env_name) or "").strip()
    if v:
        cands.append(v)
    cands += defaults
    for c in cands:
        p = Path(c)
        if marker and not (p / marker).exists():
            continue
        if p.is_dir():
            return p
    return None


def resolve_paths():
    """返回 (代码目录, 脚本目录, 模型目录)；任一缺失返回 None。"""
    code = _first_dir("SEG_CODE_ROOT", _DEFAULT_CODE_DIRS, "configs")
    script = _first_dir("SEG_SCRIPT_ROOT", _DEFAULT_SCRIPT_DIRS, "train_local.py")
    model = _first_dir("SEG_MODEL_DIR", _DEFAULT_MODEL_DIRS, "weights.pth")
    if not (code and script and model):
        return None
    return code, script, model


def available():
    """(是否可用, 说明)。不可用时管线只跳过肺段，不影响其他结构。"""
    r = resolve_paths()
    if not r:
        return False, ("未找到肺段模型或代码（可设 SEG_CODE_ROOT / "
                       "SEG_SCRIPT_ROOT / SEG_MODEL_DIR）")
    code, script, model = r
    try:
        import torch  # noqa: F401
    except Exception as e:
        return False, "缺少 torch：%s" % e
    if not torch.cuda.is_available():
        return True, "CPU 推理会非常慢（约 10 分钟）"
    return True, "model=%s" % model


def _prepare_import(code_dir: Path, script_dir: Path):
    """把官方代码与 train_local 挂进 sys.path，只做一次。"""
    for p in (str(code_dir), str(script_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_model(log=None):
    """载入并缓存模型（320MB 权重，反复载入没必要）。"""
    if _model_cache["model"] is not None:
        return _model_cache["model"], _model_cache["dev"]

    import torch
    from importlib import import_module

    code, script, model_dir = resolve_paths()
    _prepare_import(code, script)
    from train_local import build_model

    cfg = import_module("configs.lbav_config")
    wpath = model_dir / "weights.pth"
    # 先全部在 CPU 上建网+载权重，再只搬一次到目标卡：原实现先 .to(dev)
    # 再 torch.load(map_location=dev)，会在卡上同时留两份 320MB，且写死
    # cuda:0；本机两张卡常被桌面/其他进程占着，选空闲多的那张、并在载入
    # 失败时换卡重试，避免只差一两百 MB 就把整段肺段丢掉。
    if torch.cuda.is_available():
        try:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        env = (os.environ.get("SEG_GPU") or "").strip()
        if env:
            devs = ["cuda:" + env if env.isdigit() else env]
        else:
            cands = []
            for i in range(torch.cuda.device_count()):
                try:
                    free, _total = torch.cuda.mem_get_info(i)
                except Exception:
                    continue
                cands.append((free, i))
            devs = ["cuda:%d" % i for _free, i in sorted(cands, reverse=True)] or ["cuda:0"]
    else:
        devs = ["cpu"]
    net = build_model(cfg)
    w = torch.load(str(wpath), map_location="cpu", weights_only=False)
    state = {k.replace("module.", ""): v for k, v in w.get("model", w).items()}
    net.load_state_dict(state)
    net.eval()
    last_err = None
    dev = devs[0]
    for dev in devs:
        try:
            net = net.to(dev)
            last_err = None
            break
        except RuntimeError as e:
            last_err = e
            if "out of memory" not in str(e).lower():
                raise
            if log:
                log("  肺段模型在 %s 显存不足，换卡重试" % dev)
            try:
                net = net.cpu()
                torch.cuda.empty_cache()
            except Exception:
                pass
    if last_err is not None:
        raise last_err
    if log:
        log("  肺段模型：%s  epoch=%s  best_dice=%.4f (%s)" % (
            wpath.name, w.get("epoch"),
            float(w.get("best_dice") or w.get("best_mean_dice") or 0), dev))
    _model_cache.update(model=net, dev=dev, cfg=cfg)
    return net, dev


def make_lobe_label(lobe_files, shape, log=None, lobe_arrays=None):
    """5 个肺叶 nii -> 0-5 标签体（模型输入通道）。

    TotalSegmentator 的肺叶掩膜互相不重叠，直接按 LOBE_TO_MODEL 写入即可。

    ``lobe_arrays`` 给出 ``{key: bool 数组}`` 时直接用，不再读盘——调用方
    通常已经为别处读过同一批掩膜（2026-11-19：三个地方各读一遍 133MB）。
    """
    import nibabel as nib

    lab = np.zeros(shape, dtype=np.uint8)
    got = 0
    for key, val in LOBE_TO_MODEL.items():
        p = (lobe_files or {}).get(key)
        a = None
        if lobe_arrays:
            a = lobe_arrays.get(key)
        if a is None:
            if not p:
                continue
            try:
                a = np.asarray(nib.load(str(p)).dataobj) > 0.5
            except Exception:
                continue
        if a.shape != tuple(shape):
            continue
        lab[a] = val
        got += 1
    if log:
        log("  肺段模型输入：肺叶 %d/5 叶" % got)
    return lab


def _iface_rms(full, a, b, sp, thick=1):
    """段 a/b 界面的平面拟合残差 RMS（mm）与点数，只在 a|b 的包围盒内算。

    界面越像"从肺门张开的平面"残差越小；指状嵌套会把它顶到十几毫米。
    实测病例 14090000：RS1-RS3 是 10.7mm（用户反馈的那一对），
    RS1-RS2 只有 1.9mm，RS6-RS9 只有 1.4mm。诊断用。
    """
    from scipy import ndimage as ndi

    m = (full == a) | (full == b)
    if not m.any():
        return None
    pos = np.argwhere(m)
    lo = np.maximum(pos.min(0) - (thick + 1), 0)
    hi = np.minimum(pos.max(0) + (thick + 2), np.asarray(full.shape))
    del pos
    sl = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    sub = full[sl]
    A = sub == a
    B = sub == b
    if not A.any() or not B.any():
        return None
    st = np.ones((3, 3, 3), dtype=bool)     # 26 邻域：贴面的都算
    band = (ndi.binary_dilation(A, st) & B) | (ndi.binary_dilation(B, st) & A)
    n = int(band.sum())
    if n < 100:
        return None
    idx = np.argwhere(band).astype(np.float64) + np.asarray(lo)
    pts = idx * sp
    C = pts.mean(0)
    Q = pts - C
    w, v = np.linalg.eigh((Q.T @ Q) / n)
    s = Q @ v[:, int(np.argmin(w))]
    return dict(n=n, rms=float(np.sqrt((s ** 2).mean())),
                p90=float(np.percentile(np.abs(s), 90)))


def _core_mm(mask, mm, sp):
    """按毫米腐蚀出核心（包围盒内做欧氏距离变换），只保留最大连通块。"""
    from scipy import ndimage as ndi

    if not mask.any():
        return np.zeros_like(mask)
    pad = [int(np.ceil(mm / float(s))) + 1 for s in sp]
    pos = np.argwhere(mask)
    lo = np.maximum(pos.min(0) - np.asarray(pad), 0)
    hi = np.minimum(pos.max(0) + 1 + np.asarray(pad), np.asarray(mask.shape))
    del pos
    sl = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    sub = np.ascontiguousarray(mask[sl])
    d = ndi.distance_transform_edt(sub, sampling=tuple(float(x) for x in sp))
    k = d >= mm
    out = np.zeros_like(mask)
    if not k.any():
        return out
    cc, n = ndi.label(k)
    if n > 1:
        sz = np.bincount(cc.ravel())[1:]
        k = cc == (int(np.argmax(sz)) + 1)
    out[sl] = k
    return out


def _conify(full, spacing, lobe=None, log=None):
    """把段界规整成"从肺门张开的锥面"，消除段间嵌套。

    用户 2026-10-26 反馈「右上尖段和前段之间有嵌套」。渲染确认问题是：
    RS3（前段）在 RS1 外面是一层**壳**，还往 RS1 里插进去，两段的接触面
    在 10.7mm 尺度上互相咬合（正常界面只有 1~3mm）。

    做法（核心 Voronoi，一次求解）：
      1) 每段按毫米腐蚀核心（默认 8mm），核心 = "模型最可靠的那部分"
      2) 每个体素归给"到最近核心距离最小"的段 —— 边界就是两组核心之间的
         垂直平分面，天然是平面、天然不嵌套，而且因为种子是整块核心而不是
         单点，边界会自然贴着原界面走，体积漂移很小
      3) 每个肺叶独立做，叶间裂是硬边界，绝不跨叶

    试过并弃用的两种：
      · 按到肺门射线的垂距划分：会系统性放大方向偏转大的段（RS2 +30%、
        LS6 +35%），跨叶率 2.3%→11.6%（射线跑出叶外抢体素）
      · 拟合界面平面再逐对切割：顺序切割互相破坏，实测残差反而涨 50~80%，
        而且把"壳状"的段切成多层薄片

    full: (z, y, x) uint8 标签体；spacing: 同序 (z, y, x) 毫米
    lobe: (z, y, x) uint8，0 背景 / 1-5 肺叶；None = 不按叶约束
    """
    from scipy import ndimage as ndi

    sp = np.asarray(spacing, dtype=np.float64).reshape(3)

    def _env_f(key, default):
        try:
            return float(os.environ.get(key, default) or default)
        except ValueError:
            return float(default)

    core_mm = _env_f("SEG_CONIFY_CORE_MM", 14.0)

    LOBE_SEGS = ((1, (1, 2, 3)), (2, (4, 5)), (3, (6, 7, 8, 9, 10)),
                 (4, (11, 12, 13, 14)), (5, (15, 16, 17, 18)))
    # 一次 bincount 拿到全部段体积。原来逐段 (full == c).sum() 是全卷比较，
    # 18 个段就是 18 遍 1 亿体素的扫描（约 3~5s）；uint8 标签体 bincount 只扫一遍。
    counts = np.bincount(np.asarray(full).ravel(), minlength=19)
    present = [c for c in range(1, 19) if c < len(counts) and counts[c] >= 50]
    if not present:
        return full

    out = full.copy()
    fell = 0
    for lid, segs in LOBE_SEGS:
        cur = [c for c in segs if c in present]
        if len(cur) < 2:
            continue
        union = np.isin(full, cur)
        if lobe is not None:
            union &= (lobe == lid)
        if not union.any():
            continue

        core = np.zeros_like(full)
        got = 0
        for c in cur:
            m = (full == c)
            if lobe is not None:
                m = m & (lobe == lid)
            if not m.any():
                continue
            k = _core_mm(m, core_mm, sp)
            if not k.any():                     # 细段腐蚀后没了，退回半量
                k = _core_mm(m, core_mm * 0.5, sp)
            if not k.any():
                continue
            core[k] = c
            got += 1
        if got < 2:
            continue

        # 只在该叶 bbox 内做带索引的距离变换（全图做要十几分钟）
        pos = np.argwhere(union)
        lo = np.maximum(pos.min(0) - 2, 0)
        hi = np.minimum(pos.max(0) + 3, np.asarray(full.shape))
        del pos
        sl = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
        core_sub = np.ascontiguousarray(core[sl])
        un_sub = np.ascontiguousarray(union[sl])
        _, idx = ndi.distance_transform_edt(
            core_sub == 0, sampling=tuple(float(x) for x in sp),
            return_indices=True)
        lab = core_sub[tuple(idx)]
        tmp = out[sl]
        put = un_sub & (lab > 0)
        tmp[put] = lab[put]

        # 统计漂移：每个肺叶循环结束算一次 bincount，代替逐段两遍全卷比较
        out_counts = np.bincount(out.ravel(), minlength=19)
        for c in cur:
            was = int(counts[c])
            now = int(out_counts[c]) if c < len(out_counts) else 0
            if was and abs(now - was) > 0.25 * was:
                fell += 1
    if log:
        log("  段界规整（核心 Voronoi，核心 %0.0fmm）：%d 段体积变动超过 25%%"
            % (core_mm, fell))
    return out


def _dilate_mm(mask, mm, sp):
    """离 mask 不超过 mm 的全部体素（真欧氏球，按包围盒外扩计算）。"""
    from scipy import ndimage as ndi

    if not mask.any():
        return np.zeros_like(mask)
    pad = [int(np.ceil(mm / float(s))) + 1 for s in sp]
    pos = np.argwhere(mask)
    lo = np.maximum(pos.min(0) - np.asarray(pad), 0)
    hi = np.minimum(pos.max(0) + 1 + np.asarray(pad), np.asarray(mask.shape))
    del pos
    sl = tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))
    sub = np.ascontiguousarray(mask[sl])
    d = ndi.distance_transform_edt(~sub, sampling=tuple(float(x) for x in sp))
    out = np.zeros_like(mask)
    out[sl] = d <= mm
    return out


def _segment_logits_chunked(net, inputs, base, chunk):
    """分块跑 ImPulSe：编码器只跑一次，解码/校正按 z 块逐点计算并直接取 argmax。

    原实现一次性把 4 个多尺度特征在 128^3 网格上采样并拼接成
    (1, 963, 128, 128, 128) 半精度张量，单这一份就约 4.0 GiB（float32 约
    8.0 GiB），在显卡同时被桌面/其他进程占用时必然 CUDA OOM，整段肺段就会
    被上层 except 吞掉（只留一行「肺段生成失败」，网页/上传包直接少 18 段）。
    解码器与校正器全是 1x1x1 卷积 + 逐体素 LayerNorm，对每个体素独立，
    因此沿输出网格的最后一维（base 的 z 维）切块后逐块推理，数学结果与
    整卷一次推理一致，峰值显存降到约 1/10。
    """
    import torch
    import torch.nn.functional as F

    n = int(base.shape[3])
    chunk = max(1, int(chunk))
    out = np.empty((n, int(base.shape[2]), int(base.shape[1])), dtype=np.uint8)
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            features = net.impulse.encoder(inputs)
            template = net.template_generator(base.shape[0])
        for k0 in range(0, n, chunk):
            k1 = min(k0 + chunk, n)
            g = base[:, :, :, k0:k1, :]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pe = net.impulse.make_point_encoding(features, g)
                deformation = net.impulse.decoder(pe)
                correction = net.impulse.corrector(pe)
            deformation = deformation.permute(0, 4, 3, 2, 1)
            deformation_field = torch.tanh(g + deformation)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                output = F.grid_sample(template, deformation_field, mode="bilinear",
                                       align_corners=True)
            output = output.permute(0, 1, 4, 3, 2)
            output = output + correction
            out[k0:k1] = output.float().argmax(1)[0].cpu().numpy().astype(np.uint8)
            del pe, deformation, correction, deformation_field, output
    return out


def predict(arrays, affine, log=None, win=0):
    """跑 18 段推理。

    arrays: dict，需含 lung / airway / artery / vein（bool 数组）与 lobe（0-5 标签）。
            **一律按 nibabel 的 (x, y, z) 顺序**传，内部自动转置，见下面的轴序说明。
    affine: 4x4，与原 CT 一致
    返回 (uint8 标签体, 元信息 dict)，标签体同样是 (x, y, z)
    """
    import torch
    from scipy import ndimage as ndi

    code, script, model_dir = resolve_paths()
    _prepare_import(code, script)
    from importlib import import_module
    from predict_case import bbox_of, resize as _resize
    try:
        from grid_utils import window_starts, window_weights_3d
    except ImportError:
        # SEG_SCRIPT_ROOT 指向外部训练目录时，回退到仓库自带的副本
        sys.path.insert(0, str(Path(__file__).resolve().parent / "train" / "scripts"))
        try:
            from grid_utils import window_starts, window_weights_3d
        except ImportError:
            # 桌面发布目录（AppData\Local\Programs\Lung3D）不是仓库副本，
            # train/scripts 不在旁边，2026-11-19 实测这里会让整段肺段丢光
            # （只有滑窗降级路径用得上，但 import 在函数开头，缺了就全丢）。
            # 内置副本与 train/scripts/grid_utils.py 逐位相同（F06/F07 实现）。
            window_starts = _window_starts
            window_weights_3d = _window_weights_3d

    net, dev = load_model(log)
    cfg = import_module("configs.lbav_config")

    # ---- 轴序（2026-10-26 修复，必读）----
    # 训练缓存 prepare_cache.py 用 SimpleITK 读盘，数组是 (z, y, x)；
    # 本管线里掩膜都是 nibabel 读的，数组是 (x, y, z)。两者互为转置。
    # 模型的轴向关系是在 (z, y, x) 上学的，直接把 (x, y, z) 喂进去等于把
    # 整个体数据转置后再推理，实测后果：
    #   官方原始分辨率病例 跨叶体素 19.8%、自家病例 19.3%，
    #   每个段都碎成几十~几百块，并在对侧肺出现大块（用户反馈的
    #   「区域不正确 / 一个段标注到左右肺好几个区域」就是这个）。
    # 在 (x, y, z) 与全 128^3 的缓存上跑时转置是幂等的，所以当初的
    # 离线验证没能暴露；只有走「原始分辨率 -> 裁剪 -> 128^3」才会现形。
    # 修法：进模型前统一转成 (z, y, x)，出模型再转回 (x, y, z)。
    def _zxy(a):
        return np.transpose(a, (2, 1, 0))

    lung = _zxy(np.asarray(arrays["lung"], dtype=bool))
    if not lung.any():
        raise ValueError("肺掩膜为空，无法确定肺段推理范围")
    # 留着全分辨率副本：段界锥形化要按肺叶约束，必须用原分辨率的肺叶标签
    lobe_zxy = _zxy(np.asarray(arrays["lobe"], dtype=np.uint8))
    bb = bbox_of(lung)
    sl = tuple(slice(int(bb[i, 0]), int(bb[i, 1]) + 1) for i in range(3))

    parts = []
    for k in ("airway", "artery", "vein"):
        a = _zxy(np.asarray(arrays[k], dtype=np.float32))
        parts.append(torch.from_numpy(_resize(a[sl], IN_RES).astype(np.float32)).unsqueeze(0))
    lobe = torch.from_numpy(_resize(_zxy(np.asarray(arrays["lobe"], dtype=np.uint8))[sl],
                                    IN_RES).astype(np.int64)).clamp(0, 5)
    onehot = torch.eye(6)[lobe].permute(3, 0, 1, 2)
    inputs = torch.cat(parts + [onehot], 0)[None]

    n = IN_RES[0]
    axes = torch.linspace(-1, 1, n)
    base = torch.stack(torch.meshgrid(axes, axes, axes, indexing="ij"), -1)[None].to(dev)

    if win <= 0 or win >= n:
        # 分块推理（默认 8 层一块）：避开一次性 4 GiB 的 point_encodings 拼接。
        # 设 SEG_CHUNK=0 可退回旧的整卷一次前向；OOM 时自动减半重试。
        try:
            chunk = int(os.environ.get("SEG_CHUNK", "8"))
        except ValueError:
            chunk = 8
        if chunk > 0 and hasattr(net, "impulse"):
            xs = inputs.to(dev)
            while True:
                try:
                    pred = _segment_logits_chunked(net, xs, base, chunk)
                    break
                except torch.OutOfMemoryError:
                    if chunk <= 1:
                        raise
                    nxt = max(1, chunk // 2)
                    if log:
                        log("  肺段显存不足，分块 %d → %d 重试" % (chunk, nxt))
                    chunk = nxt
                    torch.cuda.empty_cache()
            del xs
            torch.cuda.empty_cache()
        else:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logit, _ = net(inputs.to(dev), base)
            pred = logit.float().argmax(1)[0].cpu().numpy().astype(np.uint8)
    else:
        # 显存不足时降级：余弦窗加权滑窗融合
        acc = np.zeros((19, n, n, n), dtype=np.float32)
        wgt = np.zeros((n, n, n), dtype=np.float32)
        # 严格正值窗（F06）：与 train/scripts/predict_case.py 共用同一实现
        cw = window_weights_3d(win)

        for i in window_starts(n, win, win // 2):
            for j in window_starts(n, win, win // 2):
                for m in window_starts(n, win, win // 2):
                    patch = base[:, m:m + win, j:j + win, i:i + win]
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            logit, _ = net(inputs.to(dev), patch)
                    pr = torch.softmax(logit.float(), 1)[0].cpu().numpy()
                    acc[:, m:m + win, j:j + win, i:i + win] += pr * cw
                    wgt[m:m + win, j:j + win, i:i + win] += cw
        pred = (acc / np.maximum(wgt, 1e-6)).argmax(0).astype(np.uint8)

    # 反算回原分辨率：模型输出在 128^3 的肺部包围盒网格上
    size = tuple(int(bb[i, 1] - bb[i, 0] + 1) for i in range(3))
    rest = _resize(pred.astype(np.float32), size).astype(np.uint8)

    full = np.zeros(tuple(int(s) for s in lung.shape), dtype=np.uint8)
    full[sl] = rest
    # 肺外一律置 0：模型看不到肺外，但插值可能把边界一段糊出去
    full[~ndi.binary_dilation(lung, iterations=2)] = 0

    # 段界锥形化（2026-10-26 用户要求）：把互相咬合的段界改成"顶点在肺门、
    # 底面在外周"的放射扇区。SEG_CONIFY=0 可关掉退回模型的原始逐体素结果。
    if (os.environ.get("SEG_CONIFY", "1") or "").strip().lower() not in (
            "0", "off", "false", "no"):
        sp_zxy = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))[::-1]
        was = {c: int((full == c).sum()) for c in range(1, 19)}
        full = _conify(full, sp_zxy, lobe=lobe_zxy, log=log)
        if log:
            now = {c: int((full == c).sum()) for c in range(1, 19)}
            big = [(SEG_KEYS[c], was[c], now[c]) for c in range(1, 19)
                   if was[c] and abs(now[c] - was[c]) > 0.25 * was[c]]
            lost = [SEG_KEYS[c] for c in range(1, 19) if was[c] >= 200 and now[c] < 200]
            log("  段界锥形化：%d 段体积变动>25%%%s%s"
                % (len(big),
                   "（" + ", ".join("%s %d→%d" % t for t in big[:3]) + "）" if big else "",
                   " 丢失 " + ",".join(lost) if lost else ""))

    # 内部是 (z, y, x)，转回调用方的 (x, y, z)
    full = np.transpose(full, (2, 1, 0))

    vox = float(abs(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000.0
    counts = {c: int((full == c).sum()) for c in range(1, 19)}
    present = [c for c in range(1, 19) if counts[c] >= 200]
    missing = [SEG_KEYS[c] for c in range(1, 19) if c not in present]
    # 太小的碎段并回邻近段，否则会生成一堆米粒大的网格
    for c in range(1, 19):
        if counts[c] and c not in present:
            full[full == c] = 0
    meta = {
        "present": present,
        "missing": missing,
        "counts": counts,
        "volumes_cm3": {SEG_KEYS[c]: round(counts[c] * vox, 2) for c in present},
        "total_cm3": round(sum(counts[c] for c in present) * vox, 2),
        "model_dir": str(model_dir),
    }
    return full, meta


def _mesh_segments_parallel(vol, affine, budget, smooth, offset, ds_factor,
                            min_vox, post_smooth, post_passband, log):
    """18 段并行网格化（复用重建流水线的常驻进程池）。

    串行实测 98.5 s（18 段 × 5.5 s），段与段之间没有任何依赖，是肺段阶段里
    唯一还能整块并行的部分。标签体落成 npy 让 worker 用 mmap 共享，几何与
    串行版完全一致（同一个 mask_to_trimesh、同一面数预算、同一 offset）。
    """
    import shutil
    import tempfile

    import lung3d_parallel as lp
    import lung3d_mesh_vtk as mv
    import trimesh

    old = os.environ.get(mv.ENV_FACE_BUDGET)
    merged = (old + "," if old else "") + "segment:%d" % int(budget)

    tmpdir = tempfile.mkdtemp(prefix="lung3d_segmesh_")
    vol_path = os.path.join(tmpdir, "segvol.npy")
    try:
        np.save(vol_path, np.ascontiguousarray(vol))
        jobs = [dict(tag="seg%d" % c, seg=c, vol_path=vol_path,
                     code_dir=os.path.dirname(os.path.abspath(__file__)),
                     affine=np.asarray(affine, dtype=float),
                     budget_env=merged, ds_factor=ds_factor, smooth=smooth,
                     min_vox=min_vox, post_smooth=post_smooth,
                     post_passband=post_passband, offset=offset)
                for c in range(1, 19)]
        results = lp.run_jobs(lp.segment_mesh_job, jobs, log=log)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    out = {}
    for r in sorted(results, key=lambda x: int(x.get("seg") or 0)):
        c = int(r.get("seg") or 0)
        if not r.get("ok"):
            if r.get("error") and log:
                log("  !!! 肺段 %s 网格化失败：%s" % (SEG_KEYS.get(c, c), r["error"]))
            continue
        out[c] = trimesh.Trimesh(np.asarray(r["vertices"]),
                                 np.asarray(r["faces"]), process=False)
    return out


def mesh_segments(vol, affine, budget=1400, smooth=6, offset=0.8,
                  ds_factor=2, min_vox=200, post_smooth=None, post_passband=None,
                  log=None, parallel=True):
    """18 段标签体 -> {seg_id: trimesh}。

    直接复用后端 lung3d_mesh_vtk.mask_to_trimesh：坐标变换、平滑、减面、
    碎块过滤都和后端一致，段网格才能和血管/气管严丝合缝地叠在一起。
    面数预算靠 MESH_FACE_BUDGET 的 segment 项控制，临时设一下再恢复。

    ds_factor=2（体素 0.7→1.4mm）：用户 2026-10-26 明确"细小解剖起伏没必要，
    只要大体范围正确，边缘大致相符即可"。在 1.4mm 上跑等值面，台阶的绝对尺度
    变大但数量剧减，后平滑一次就能抹平——实测 1200 面就能达到 0.7mm 下 5000 面
    的平滑度（二面角中位 6.7° vs 5.7°），文件只有 1/4。

    post_smooth / post_passband：减面之后的再平滑（None = 走 MESH_SEG_POST_*
    默认 28 次 / 0.09）。必须有这一步——quadric 减面会把体素台阶塌成沿行列的
    长条棱，看着就是"三角形拼出来的锯齿"。

    为什么还要沿法线外移 offset 毫米：18 段各自独立网格化，两份边界都朝内
    收缩（等值面离散化 + 减面 + 后平滑），段与段之间就露出一圈缝，半透明下
    能直接看到肺里面的黑色沟槽。沿顶点法线统一外移让相邻段互相压住。
    offset=0.8mm 是按体积比标定的：外移后每段网格体积约为体素体积的 1.05 倍，
    相当于相邻段重叠 1mm 以上，缝必然盖住；0.5mm 在 1.4mm 体素上不够（平滑会把
    外移吃掉，体积比只有 1.008）。体素级膨胀做不到，那样体积会 +24%。
    """
    import lung3d_mesh_vtk as mv
    import trimesh

    if parallel:
        # 并行只是把 18 个独立段分给常驻池；任何异常（池已关闭、worker 崩溃）
        # 都退回串行，绝不让肺段因此丢掉。
        try:
            return _mesh_segments_parallel(vol, affine, budget, smooth, offset,
                                           ds_factor, min_vox, post_smooth,
                                           post_passband, log)
        except Exception as e:
            if log:
                log("  ! 肺段网格化并行失败，回退串行: %s" % e)

    out = {}
    old = os.environ.get(mv.ENV_FACE_BUDGET)
    # 追加 segment:<budget>，不动用户原有配置
    merged = (old + "," if old else "") + "segment:%d" % int(budget)
    os.environ[mv.ENV_FACE_BUDGET] = merged
    try:
        for c in range(1, 19):
            m = (vol == c)
            n = int(m.sum())
            if n < min_vox:
                continue
            try:
                mesh = mv.mask_to_trimesh(m, affine, ds_factor=ds_factor,
                                          smooth=smooth,
                                          key="segment", role="segment",
                                          post_smooth=post_smooth,
                                          post_passband=post_passband)
            except Exception as e:
                if log:
                    log("  !!! 肺段 %s 网格化失败：%s" % (SEG_KEYS[c], e))
                continue
            if mesh is None or len(mesh.faces) == 0:
                continue
            if offset:
                v = np.asarray(mesh.vertices) + np.asarray(mesh.vertex_normals) * float(offset)
                mesh = trimesh.Trimesh(v, np.asarray(mesh.faces), process=False)
            out[c] = mesh
    finally:
        if old is None:
            os.environ.pop(mv.ENV_FACE_BUDGET, None)
        else:
            os.environ[mv.ENV_FACE_BUDGET] = old
    return out


def hex_to_rgb(h):
    h = h.lstrip("#")
    return [round(int(h[i:i + 2], 16) / 255.0, 4) for i in (0, 2, 4)]


def write_meshes(meshes, out_dir, log=None):
    """写 seg01.glb..seg18.glb，返回结构清单（供 labels.json / report 使用）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for c, mesh in sorted(meshes.items()):
        name = "seg%02d.glb" % c
        p = out_dir / name
        # include_normals 必须显式打开：trimesh 5.0 默认不写 NORMAL，GLB 里只有
        # POSITION 时浏览器只能按三角形算面法线，每个三角面都会显形。
        mesh.export(str(p), include_normals=True)
        vol = abs(float(mesh.volume)) / 1000.0
        items.append({
            "key": SEG_KEYS[c],
            "name": SEG_CN[c],
            "role": "segment",
            "color": hex_to_rgb(SEG_COLORS[c]),
            "mesh_file": name,
            "faces": int(len(mesh.faces)),
            "kb": round(p.stat().st_size / 1024.0, 1),
            "volume_cm3_mesh": round(vol, 2),
            "seg_id": c,
        })
    if log:
        tot = sum(i["faces"] for i in items)
        tot_kb = sum(i["kb"] for i in items)
        log("  肺段网格：%d 段 / %d 面 / %.2f MB"
            % (len(items), tot, tot_kb / 1024.0))
    return items
