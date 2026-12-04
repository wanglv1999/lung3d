#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lung3D Web 后端服务（FastAPI）
===============================
上传已分割的 nii.gz（或病例目录 zip）→ 提取各结构网格(GLB) → 返回元数据给前端(网页版/小程序)

启动：
  ./.venv/Scripts/python.exe lung3d_api.py --host 0.0.0.0 --port 8000

接口：
  POST /api/process     上传文件(multipart: files)。支持:
                         - 单个多标签分割 nii.gz(自动按标签拆分)
                         - 单个二值 nii.gz(文件名作为结构名)
                         - 病例目录 zip(ct.nii.gz/combined.nii.gz/seg_totalseg/*/report.json/labels.json)
                         - 多个 nii.gz 同时上传(各自为独立结构)
  GET  /api/case/{id}?neutral=1  读取某病例 report.json。neutral=1 时结构的
                         name/key/mesh 替换为中性「结构 N / sN / nN.glb」
                         （微信小程序用，送审安全；缺省返回真实名称，网页端用）
  GET  /api/mesh/{case_id}/{name}.glb   下载网格
  GET  /api/cases       已处理病例列表
  GET  /api/wxacode     生成打开某病例3D页的微信小程序码(PNG)。需配置 wx_config.json(appid/secret)
  GET  /api/qrcode      生成指向网页版深链的普通二维码(PNG，调试用)

小程序码配置(wx_config.json，与 lung3d_api.py 同目录):
  {
    "appid": "wx...",            # 小程序 AppID
    "secret": "...",             # 小程序 AppSecret
    "env_version": "release"     # release/trial/develop
  }

结构命名（外部化）：
  本服务不内置任何领域结构名称。显示名 / 配色 / 处理角色来自数据目录内的
  labels.json（或 structures.json），也可用环境变量 STRUCTURE_LABELS 指定外部文件；
  都缺失时再回退读取 combined.nii.gz 的 NIfTI 头扩展（桌面工具写入的自描述标注）。
  全部缺失时，按标签序号生成中性名称「结构 N」并自动分配配色。

存储位置（持久化）：
  CASE_ROOT            病例产物根目录。默认 <项目>/web_output/cases（容器内=临时盘）。
                       生产指向挂载盘：轻量服务器 bind mount 或云托管 CFS，如 /data/cases。
  UPLOAD_STAGING_DIR   上传暂存目录。默认系统临时盘；处理完自动删除，不占持久盘。
  CASE_EXPIRE_DAYS     自动清理保留天数，默认 7；设为 0 关闭自动删除（持久盘场景）。
  命令行 --case-root   等价于设置 CASE_ROOT（优先级更高）。
  GET /api/health      返回 storage 段（backend/path/writable/free_gb/expire_days）。
"""
import argparse
import base64
import gc
import hmac
import io
import json
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 安全边界（2026-11-11 代码审查修复 · F03 / F11）
# ---------------------------------------------------------------------------
# 结构 key 允许 + . _ -：存量病例的肺段 key 是 "LS1+2" 这种带加号的名称，
# 若收紧成纯 [A-Za-z0-9_-] 会让已生成的病例全部打不开。真正要挡的是
# 路径分隔符与 ".."；写盘/读盘再用 resolve() 的目录包含校验做第二道兜底。
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$")
_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MESH_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}\.glb$", re.IGNORECASE)


def env_int(name, default, minimum=1):
    """环境变量整数（带下限与非法值回退）。"""
    try:
        return max(minimum, int(os.environ.get(name, str(default))))
    except Exception:
        return default


MAX_STRUCTURES = env_int("MAX_STRUCTURES", 256)


def safe_structure_key(key, fallback="s1"):
    """外部可控的结构 key -> 可安全拼进文件名的形式；非法则用 fallback。"""
    s = str(key or "").strip()
    if _KEY_RE.fullmatch(s) and ".." not in s:
        return s
    return fallback


def valid_case_id(case_id):
    s = str(case_id or "")
    return bool(_CASE_ID_RE.fullmatch(s)) and ".." not in s


def safe_mesh_path(mesh_dir, filename):
    """返回 mesh_dir 内解析后的 Path；文件名非法或越界返回 None。"""
    if not isinstance(filename, str) or not filename or not _MESH_FILE_RE.fullmatch(filename):
        return None
    base = Path(mesh_dir).resolve()
    dst = (base / filename).resolve()
    try:
        dst.relative_to(base)
    except ValueError:
        return None
    return dst


def safe_upload_name(fname):
    """上传文件名只保留安全字符，避免奇怪名字落进暂存目录。"""
    s = Path(str(fname or "file")).name
    s = re.sub(r"[^A-Za-z0-9_.+-]", "_", s).lstrip(".")
    if not s or ".." in s:
        s = "upload.bin"
    return s[:128]


# ---- 写接口鉴权（F11）-----------------------------------------------------
# 生产必须设置 LUNG3D_WRITE_TOKEN；未设置时写接口一律 401（安全默认）。
# 仅在内网/单机调试时可显式设 LUNG3D_ALLOW_ANON_WRITE=1 关闭鉴权。
WRITE_TOKEN_ENV = "LUNG3D_WRITE_TOKEN"
ANON_WRITE_ENV = "LUNG3D_ALLOW_ANON_WRITE"


def anonymous_write_allowed():
    return (os.environ.get(ANON_WRITE_ENV) or "").strip().lower() in (
        "1", "true", "yes", "on")


def require_write(request: Request):
    """写接口统一依赖：X-API-Token 或 Authorization: Bearer <token>。"""
    if anonymous_write_allowed():
        return True
    token = (os.environ.get(WRITE_TOKEN_ENV) or "").strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="写操作未启用：请配置 LUNG3D_WRITE_TOKEN（内网可用 LUNG3D_ALLOW_ANON_WRITE=1）")
    got = (request.headers.get("x-api-token") or "").strip()
    if not got:
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            got = auth[7:].strip()
    if not hmac.compare_digest(got, token):
        raise HTTPException(status_code=401, detail="写操作凭据无效")
    return True


def require_admin(request: Request):
    """管理类只读接口的统一依赖（病例清单、存储详情）。

    这些接口会暴露**全量病例**与存储路径：清单里带患者姓名（report.json 的 name），
    等于把「扫码观看」的凭据整批发出去，任何人一次 GET 就能拿到名录再逐个看片。
    因此与写接口同级，必须带 X-API-Token / Authorization: Bearer。
    正常的扫码观看不经过这里，不受影响。
    """
    if anonymous_write_allowed():
        return True
    try:
        require_write(request)
    except HTTPException:
        raise HTTPException(
            status_code=401,
            detail="管理接口需要凭据：X-API-Token 或 Authorization: Bearer")
    return True


MAX_LABEL_CONFIG_BYTES = env_int("MAX_LABEL_CONFIG_BYTES", 1024 * 1024)


# 中心线包（方案A）：上传带 centerlines.bin 时，血管/气管不再出三角网格，
# 前端按中心线扫掠成圆台。读不了就当作没有，自动退回网格。
try:
    from lung3d_vessels import read_centerlines_bin as _read_centerlines
except Exception:  # pragma: no cover
    _read_centerlines = None

# 隐式曲面包：上传带 implicit.bin 时，血管/气管直接用服务端算好的 SDF 等值面
# （分叉处天然圆角），不再用中心线扫掠。读不了就退回中心线。
try:
    from lung3d_vessels import read_implicit_bin as _read_implicit
except Exception:  # pragma: no cover
    _read_implicit = None

# [mesh-vtk-patch] 全精度等值面引擎（可选）。导入失败时自动退回 skimage 老路径，
# 这样即使容器里没装 vtk，后端也能照常启动。
try:
    import lung3d_mesh_vtk as _mesh_vtk
except Exception as _e:  # pragma: no cover
    _mesh_vtk = None
    print("  [mesh] lung3d_mesh_vtk 不可用（%s），网格仍走 skimage" % _e)

# ---------------------------------------------------------------------------
# 存储位置（持久化改造）
# ---------------------------------------------------------------------------
# 病例产物默认落在 web_output/cases（容器内即临时盘，重启/缩容会丢）。
# 生产环境用环境变量 CASE_ROOT 指到持久化位置：
#   轻量服务器 / 云主机：bind mount 宿主机目录，CASE_ROOT=/data/cases
#   微信云托管：挂载 CFS 文件存储，CASE_ROOT=/data/cases
# 上传的原始文件另有暂存目录 UPLOAD_STAGING_DIR（默认系统临时盘），
# 处理完即删除 —— 大文件不必写进持久盘，病例目录也不再残留 upload/。
CASE_ROOT_ENV = "CASE_ROOT"
UPLOAD_STAGING_ENV = "UPLOAD_STAGING_DIR"
DEFAULT_CASE_ROOT = ROOT / "web_output" / "cases"
STORAGE_CACHE_TTL = 30.0  # 健康检查里存储探测的缓存秒数（NFS 抖动时别拖慢探针）


def _resolve_dir(env_name, default):
    """环境变量里的目录 -> 绝对 Path；相对路径按项目根解析；空值用默认。"""
    raw = (os.environ.get(env_name) or "").strip()
    if not raw:
        return Path(default)
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (ROOT / p).resolve()
    return p


def storage_backend():
    """external = 已指向持久化位置（挂载盘/CFS）；local = 容器内临时盘。"""
    return "external" if (os.environ.get(CASE_ROOT_ENV) or "").strip() else "local"


def case_expire_days():
    """自动清理保留天数；<=0 表示不自动删除（持久盘场景可关掉）。"""
    try:
        return int(os.environ.get("CASE_EXPIRE_DAYS", "7"))
    except Exception:
        return 7


OUTPUT_DIR = _resolve_dir(CASE_ROOT_ENV, DEFAULT_CASE_ROOT)
UPLOAD_STAGING = _resolve_dir(UPLOAD_STAGING_ENV,
                              Path(tempfile.gettempdir()) / "lung3d_uploads")

_storage_cache = {"at": 0.0, "info": None}

# 旧 case_id → 现行 case_id 的别名表（放在病例目录内，随数据盘一起持久化）。
# 起因：只要重传（改面数/改算法/重建），服务器就会得到新 case_id，已经打印或
# 发出去的旧二维码立刻变成 404「病例不存在」。在这里维护映射后，旧码永远指向
# 最新结果，不必让医生重新换码。
ALIAS_FILE = OUTPUT_DIR / "_aliases.json"


def load_aliases():
    try:
        d = json.loads(ALIAS_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def set_alias(old_id, new_id):
    """登记 old_id -> new_id。返回是否写入成功（病例目录不可写时静默失败）。"""
    old_id, new_id = str(old_id).strip(), str(new_id).strip()
    if not valid_case_id(old_id) or not valid_case_id(new_id) or old_id == new_id:
        return False
    al = load_aliases()
    al[old_id] = new_id
    try:
        write_json_atomic(ALIAS_FILE, al)
        return True
    except Exception:
        return False


def resolve_case_id(case_id):
    """把可能已失效的 case_id 解析成磁盘上真实存在的那个。

    沿别名链最多跳 8 跳（防 A->B->A 死循环）；自指或断链时返回能到达的最后一环，
    让调用方照常走 404 分支。别名表本身也可能被写入非法值，逐跳校验。
    """
    if not valid_case_id(case_id):
        return ""
    if (OUTPUT_DIR / case_id / "report.json").exists():
        return case_id
    al = load_aliases()
    if not al:
        return case_id
    cur, seen = case_id, {case_id}
    for _ in range(8):
        nxt = al.get(cur)
        if not nxt or not valid_case_id(nxt) or nxt in seen:
            return cur
        seen.add(nxt)
        cur = nxt
        if (OUTPUT_DIR / cur / "report.json").exists():
            return cur
    return cur


def write_json_atomic(path, obj):
    """先写同目录临时文件再 os.replace —— 跨实例/挂载盘上不会读到半截 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("%s.tmp.%d.%d" % (path.name, os.getpid(), threading.get_ident()))
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def storage_info(refresh=False):
    """存储状态（供 /api/health 与启动自检使用），带 TTL 缓存。

    探测失败不抛异常 —— 健康检查必须始终能返回，挂载盘掉线时由
    writable=False / free_gb=null 体现。
    """
    now = time.time()
    if not refresh and _storage_cache["info"] and now - _storage_cache["at"] < STORAGE_CACHE_TTL:
        return _storage_cache["info"]

    info = {
        "backend": storage_backend(),
        "path": str(OUTPUT_DIR),
        "staging": str(UPLOAD_STAGING),
        "writable": False,
        "free_gb": None,
        "total_gb": None,
        "expire_days": case_expire_days(),
    }
    try:
        info["writable"] = OUTPUT_DIR.is_dir() and os.access(str(OUTPUT_DIR), os.W_OK)
    except Exception:
        info["writable"] = False
    try:
        probe = OUTPUT_DIR if OUTPUT_DIR.exists() else OUTPUT_DIR.parent
        usage = shutil.disk_usage(str(probe))
        info["free_gb"] = round(usage.free / (1024.0 ** 3), 2)
        info["total_gb"] = round(usage.total / (1024.0 ** 3), 2)
    except Exception:
        pass
    _storage_cache["info"] = info
    _storage_cache["at"] = now
    return info


def ensure_storage():
    """启动自检：建目录 + 真实写一个探针文件，返回 (ok, message)。"""
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        UPLOAD_STAGING.mkdir(parents=True, exist_ok=True)
        probe = OUTPUT_DIR / ".write_probe"
        probe.write_text(str(time.time()), encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True, "ok"
    except Exception as e:
        return False, str(e)

# 并发处理上限：固定数量的 worker 从有界队列取任务，避免「每请求一个线程」
# 把 1.5G 容器拖崩；队列满时明确拒绝新上传，而不是无限排队（F11）。
MAX_CONCURRENT_PROCESSING = env_int("MAX_CONCURRENT_PROCESSING", 1)
_PROCESS_SEM = threading.BoundedSemaphore(MAX_CONCURRENT_PROCESSING)

MAX_UPLOAD_FILES = env_int("MAX_UPLOAD_FILES", 32)
MAX_UPLOAD_FILE_BYTES = env_int("MAX_UPLOAD_FILE_BYTES", 512 * 1024 * 1024)
MAX_UPLOAD_TOTAL_BYTES = env_int("MAX_UPLOAD_TOTAL_BYTES", 1024 * 1024 * 1024)
MAX_UPLOAD_QUEUE = env_int("MAX_UPLOAD_QUEUE", 2 * MAX_CONCURRENT_PROCESSING)
MAX_ZIP_ENTRIES = env_int("MAX_ZIP_ENTRIES", 512)
MAX_ZIP_UNCOMPRESSED = env_int("MAX_ZIP_UNCOMPRESSED", 2 * 1024 * 1024 * 1024)
try:
    MAX_ZIP_RATIO = float(os.environ.get("MAX_ZIP_RATIO", "200"))
except Exception:
    MAX_ZIP_RATIO = 200.0

_UPLOAD_QUEUE = queue.Queue(maxsize=MAX_UPLOAD_QUEUE)
_UPLOAD_WORKERS_LOCK = threading.Lock()
_UPLOAD_WORKERS_STARTED = False


def _upload_worker_loop():
    while True:
        job = _UPLOAD_QUEUE.get()
        try:
            _process_upload_worker(*job)
        except Exception as e:      # 单个病例失败不能弄死 worker
            print("[Lung3D] upload worker error:", e)
        finally:
            _UPLOAD_QUEUE.task_done()


def start_upload_workers():
    """幂等启动固定数量 worker；startup 与首次上传都会调用。"""
    global _UPLOAD_WORKERS_STARTED
    with _UPLOAD_WORKERS_LOCK:
        if _UPLOAD_WORKERS_STARTED:
            return
        for i in range(MAX_CONCURRENT_PROCESSING):
            threading.Thread(target=_upload_worker_loop, name="lung3d-upload-%d" % i,
                             daemon=True).start()
        _UPLOAD_WORKERS_STARTED = True
        print("[Lung3D] upload workers: %d, queue capacity: %d" % (
            MAX_CONCURRENT_PROCESSING, MAX_UPLOAD_QUEUE))

# ---------------------------------------------------------------------------
# 结构标注（外部化，服务本身不内置任何领域名词）
# ---------------------------------------------------------------------------
# 本服务是通用的三维模型生成 / 分发后端，不内置任何具体领域的结构名称。
# 结构的显示名、配色、处理角色全部来自「数据侧」提供的标注配置：
#   1) 上传的数据目录内的 labels.json / structures.json（推荐，随数据走）
#   2) 环境变量 STRUCTURE_LABELS 指向的外部配置文件（运维侧可选）
#   3) combined.nii.gz 的 NIfTI 头扩展（桌面工具随文件内嵌的同款 JSON）
# 都没有时，按标签序号生成中性名称（结构 1、结构 2 …）并自动分配配色。
LABELS_FILENAMES = ("labels.json", "structures.json")
LABELS_ENV = "STRUCTURE_LABELS"

# 处理角色：由标注配置的 role 字段声明，缺省空串（按普通结构处理）。
#   vessel —— 管状结构，按管径阈值剪除远端细支后重建
#   wall   —— 管壁类结构，单独降采样且不做平滑，保留细节
ROLE_VESSEL = "vessel"
ROLE_WALL = "wall"

PALETTE = [
    [1.0, 0.5, 0.2], [0.5, 0.2, 1.0], [0.2, 0.9, 0.9],
    [0.9, 0.4, 0.8], [0.6, 0.8, 0.2], [0.4, 0.6, 1.0],
]


def default_structure_name(key):
    """中性结构名：label_3 -> 结构 3；其余（由文件名派生）原样使用。"""
    m = re.fullmatch(r"label_(\d+)", str(key))
    return "结构 %s" % m.group(1) if m else str(key)


def empty_label_config():
    return {"by_label": {}, "by_key": {}}


def parse_label_config(path):
    """解析结构标注配置文件。成功返回 {"by_label": ..., "by_key": ...}，失败返回 None。

    格式（structures 列表的先后顺序即缺省 label 顺序）：
      {
        "schema": "lung3d.labels/1",
        "structures": [
          {"label": 1, "key": "s1", "name": "结构 1",
           "color": [1.0, 0.5, 0.2], "role": "vessel"}
        ]
      }
    """
    try:
        p = Path(path)
        if p.stat().st_size > MAX_LABEL_CONFIG_BYTES:
            print("[Lung3D] WARN 标注配置过大，忽略:", p)
            return None
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    items = raw.get("structures") if isinstance(raw, dict) else raw
    return _label_config_from_items(items)


def _label_config_from_items(items):
    """structures 列表 -> {"by_label": {int: st}, "by_key": {str: st}}；输入不合法返回 None。"""
    if not isinstance(items, list):
        return None
    by_label, by_key = {}, {}
    for i, it in enumerate(items, start=1):
        if len(by_label) >= MAX_STRUCTURES:
            print("[Lung3D] WARN 结构数超过上限 %d，忽略余下条目" % MAX_STRUCTURES)
            break
        if not isinstance(it, dict):
            continue
        try:
            label = int(it.get("label", i))
        except Exception:
            label = i
        raw_key = it.get("key") or ("label_%d" % label)
        key = safe_structure_key(raw_key, "s%d" % i)
        if key != str(raw_key):
            print("[Lung3D] WARN 非法结构 key %r -> %r" % (raw_key, key))
        color = it.get("color")
        if isinstance(color, (list, tuple)) and len(color) == 3:
            try:
                color = [float(c) for c in color]
            except Exception:
                color = None
        else:
            color = None
        st = {
            "key": key,
            "name": str(it.get("name") or default_structure_name(key)),
            "color": color,
            "role": str(it.get("role") or ""),
        }
        by_label[label] = st
        by_key.setdefault(key, st)
    return {"by_label": by_label, "by_key": by_key}


def parse_label_config_from_nifti(path):
    """从 NIfTI 头扩展读取结构标注 JSON（combined.nii.gz 自描述，桌面工具写入）。

    扩展码 4(Comment) 内容为 labels.json 同款 JSON；读不到/解析失败返回 None。
    """
    try:
        import nibabel as nib
        img = nib.load(str(path))
        for ext in img.header.extensions:
            try:
                content = ext.get_content()
            except Exception:
                continue
            if isinstance(content, bytes):
                try:
                    content = content.decode("utf-8")
                except UnicodeDecodeError:
                    continue
            if not isinstance(content, str) or not content.strip():
                continue
            if len(content) > MAX_LABEL_CONFIG_BYTES:
                continue
            try:
                raw = json.loads(content)
            except Exception:
                continue
            items = raw.get("structures") if isinstance(raw, dict) else raw
            cfg = _label_config_from_items(items)
            if cfg is not None and cfg["by_label"]:
                return cfg
    except Exception:
        return None
    return None


def load_label_config(*roots):
    """按顺序在给定目录中查找标注配置，再回退到 STRUCTURE_LABELS 环境变量。

    查找顺序：
      1) 各目录内的 labels.json / structures.json
      2) 环境变量 STRUCTURE_LABELS 指向的文件
      3) 各目录内 *.nii(.gz) 的 NIfTI 头扩展（combined.nii.gz 自描述标注）

    返回 {"by_label": ..., "by_key": ...}；一处都找不到时返回空配置
    （调用方据此生成中性结构名）。
    """
    cands = []
    for r in roots:
        if r:
            cands.extend(Path(r) / fn for fn in LABELS_FILENAMES)
    env_path = os.environ.get(LABELS_ENV, "").strip()
    if env_path:
        cands.append(Path(env_path))
    for p in cands:
        if p.is_file():
            cfg = parse_label_config(p)
            if cfg is not None:
                print("[Lung3D] structure labels loaded from", p)
                return cfg
    # 回退：NIfTI 头扩展（上传/zip 数据里可能没有 labels.json，但 combined 自带标注）
    for r in roots:
        if not r:
            continue
        r = Path(r)
        if not r.is_dir():
            continue
        for p in sorted(r.glob("*.nii*")):
            cfg = parse_label_config_from_nifti(p)
            if cfg is not None:
                print("[Lung3D] structure labels loaded from NIfTI header of", p)
                return cfg
    return empty_label_config()


# 文档端点默认关闭（2026-11-24 加固）：/docs、/redoc、/openapi.json 会把全部
# 接口签名与参数结构公开，对公网暴露的医疗数据服务没必要。本地调试需要时用
# LUNG3D_ENABLE_DOCS=1 临时打开。
_docs_on = os.environ.get("LUNG3D_ENABLE_DOCS", "0") == "1"
app = FastAPI(title="Lung3D API", version="1.1",
              docs_url="/docs" if _docs_on else None,
              redoc_url="/redoc" if _docs_on else None,
              openapi_url="/openapi.json" if _docs_on else None)
# CORS 默认关闭（同源访问即可）。需要跨域时显式列白名单：
#   LUNG3D_CORS_ORIGINS=https://a.example.com,https://b.example.com
# 不再默认 allow_origins=["*"]：那等于允许任意站点读取/调用本服务的接口。
_cors_origins = [o.strip() for o in
                 (os.environ.get("LUNG3D_CORS_ORIGINS") or "").split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "HEAD", "OPTIONS", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Token", "Authorization"],
        allow_credentials=False,
        max_age=600,
    )
    print("[Lung3D] CORS 白名单:", ", ".join(_cors_origins))


# ---------------------------------------------------------------------------
# 写操作审计（2026-11-13）
# ---------------------------------------------------------------------------
# 医疗数据要能回答「谁在什么时候对哪个病例做了什么」。只记写操作（上传/删除/改名/重出），
# 读操作靠 nginx access log。注意只记 url.path 不记 query：管理链接的凭据在 ?token= 里，
# 写进日志等于把口令落到磁盘上。
AUDIT_DIR = OUTPUT_DIR / "_audit"
_audit_logger = None
_audit_lock = threading.Lock()


def audit_logger():
    global _audit_logger
    if _audit_logger is not None:
        return _audit_logger
    import logging
    from logging.handlers import RotatingFileHandler
    lg = logging.getLogger("lung3d.audit")
    lg.setLevel(logging.INFO)
    lg.propagate = False
    try:
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        h = RotatingFileHandler(str(AUDIT_DIR / "audit.log"),
                                maxBytes=5 * 1024 * 1024, backupCount=5,
                                encoding="utf-8")
        h.setFormatter(logging.Formatter("%(message)s"))
        lg.addHandler(h)
    except Exception as e:  # 审计不可用不能阻断业务，但要吼一声
        print("[Lung3D] 审计日志不可用:", e)
    _audit_logger = lg
    return lg


def _client_ip(request):
    ip = (request.headers.get("x-real-ip") or "").strip()
    if not ip:
        ip = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if not ip and request.client:
        ip = request.client.host
    return ip


@app.middleware("http")
async def audit_write_requests(request: Request, call_next):
    if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
        return await call_next(request)
    t0 = time.time()
    try:
        response = await call_next(request)
    except Exception:
        try:
            with _audit_lock:
                audit_logger().info(json.dumps({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "ip": _client_ip(request), "method": request.method,
                    "path": request.url.path, "status": 500,
                    "ms": int((time.time() - t0) * 1000)}, ensure_ascii=False))
        except Exception:
            pass
        raise
    try:
        with _audit_lock:
            audit_logger().info(json.dumps({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "ip": _client_ip(request), "method": request.method,
                "path": request.url.path, "status": response.status_code,
                "ms": int((time.time() - t0) * 1000)}, ensure_ascii=False))
    except Exception:
        pass
    return response


# ---------------------------------------------------------------------------
# 网格提取（复用桌面版逻辑，输出 trimesh -> GLB）
# ---------------------------------------------------------------------------
def np_affine_parts(affine):
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    R = affine[:3, :3] / spacing[np.newaxis, :]
    origin = (affine @ np.array([0, 0, 0, 1.0]))[:3]
    return spacing, origin, R


def downsample_binary(mask, factor):
    if factor <= 1 or mask.ndim != 3:
        return mask
    from scipy import ndimage
    return (ndimage.zoom(mask.astype(np.uint8), 1.0 / factor, order=0) > 0.5)


def smooth_mesh_safe(mesh, iterations=15, lamb=0.5, nu=0.5):
    """Taubin 平滑 + 非流形顶点保护 + 位移钳制（防止放射状毛刺）。

    背景（2026-10-19 定位）：marching_cubes 对薄壁管状结构（气管）降采样后
    会产生**非流形顶点**（被 8~12 个三角面共用，正常闭合曲面约 6）。trimesh
    的 laplacian_calculation 用 `edges_to_coo(mesh.edges)` 构建邻接矩阵，只加
    单向边，非流形顶点的入度 ≠ 出度；随后的行归一化对这些行失效，行和变成
    0.67~0.88 而不是 1。此时 `L·v` 算出的"邻居均值"严重偏离，**第一轮迭代
    就把顶点推出上百毫米**，渲染出来就是很长的放射状毛刺。

    实测 MESH_DS_FACTOR=3 时气管 7974 个顶点里恰好有 19 个行和 ≠ 1，与 19 个
    被推飞的顶点完全重合（最长边 285mm）。ds=2/4 时为 0 个，所以默认配置下
    看不到这个问题；本机 viewer3d.py 直读 nii.gz 不走这条链路，也正常。

    对策两层：
      1. 检测行和 ≠ 1 的顶点，作为 pinned_vertices 传给 trimesh（该顶点
         只与自己相邻，Taubin 迭代时原地不动），从源头消除发散；
      2. 兜底位移钳制：任何顶点位移超过 3 倍中位边长就回滚原值。

    正常网格（行和全为 1）两条都不触发，几何与未加保护时逐位一致。
    返回被回滚的顶点数。
    """
    import trimesh
    if iterations <= 0 or len(mesh.faces) <= 4:
        return 0
    before = np.array(mesh.vertices, copy=True)
    try:
        med_edge = float(np.median(mesh.edges_unique_length))
    except Exception:
        med_edge = 1.0
    limit = max(3.0 * med_edge, 1.5)

    # --- 1) 固定归一化失效的非流形顶点 ---
    pinned = None
    operator = None
    try:
        operator = trimesh.smoothing.laplacian_calculation(mesh)
        rowsum = np.asarray(operator.sum(axis=1)).ravel()
        bad = np.where(np.abs(rowsum - 1.0) > 1e-6)[0]
        if len(bad):
            pinned = bad
            operator = trimesh.smoothing.laplacian_calculation(
                mesh, pinned_vertices=bad)
        else:
            operator = None
    except Exception:
        pinned = None
        operator = None

    try:
        if operator is not None:
            trimesh.smoothing.filter_taubin(
                mesh, lamb=lamb, nu=nu, iterations=iterations,
                laplacian_operator=operator)
        else:
            trimesh.smoothing.filter_taubin(
                mesh, lamb=lamb, nu=nu, iterations=iterations)
    except Exception:
        return 0

    # --- 2) 兜底：位移钳制 ---
    after = np.asarray(mesh.vertices)
    shift = np.linalg.norm(after - before, axis=1)
    over = shift > limit
    n = int(over.sum())
    if n:
        fixed = np.array(after, copy=True)
        fixed[over] = before[over]
        mesh.vertices = fixed
    if pinned is not None or n:
        print("  [平滑保护] 固定非流形顶点 %d 个，回滚越界顶点 %d 个（位移上限 %.2fmm）"
              % (0 if pinned is None else len(pinned), n, limit))
    return n


def mesh_max_edge(mesh):
    """返回 (最长边mm, 中位边mm, 超10倍中位边长的边数)，用于网格质量自检。"""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return 0.0, 0.0, 0
    tri = v[f]
    e = np.stack([tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2]], axis=1)
    L = np.linalg.norm(e, axis=2)
    med = float(np.median(L))
    return float(L.max()), med, int((L > med * 10).sum())


# [mesh-vtk-patch] 引擎分发
# MESH_ENGINE=vtk      -> 全精度 VTK 引擎（推荐，2 核 2G 实测峰值 880MB）
# MESH_ENGINE=skimage  -> 退回原来的 skimage 实现（默认行为不变）
# MESH_ENGINE=auto      -> 装了 vtk 就用 vtk（本补丁的默认）
MESH_ENGINE_ENV = "MESH_ENGINE"


def mesh_engine():
    """当前生效的网格引擎名：vtk / skimage。

    安全阀：如果显式要求 vtk 但模块不可用，**直接抛错**而不是静默退回
    skimage —— 因为退回后会带着 MESH_DS_FACTOR=1 走 skimage，峰值约 4.6GB，
    2G 容器必被 OOM killer 杀掉，而且现象是"上传一直失败"，极难排查。
    """
    want = (os.environ.get(MESH_ENGINE_ENV) or "auto").strip().lower()
    if _mesh_vtk is None:
        if want == "vtk":
            raise RuntimeError(
                "MESH_ENGINE=vtk 但 vtk 模块不可用。请先 pip install vtk，"
                "或把 MESH_ENGINE 改回 skimage。注意 skimage 不能跑全精度"
                "（MESH_DS_FACTOR=1 约需 4.6GB 内存）。")
        return "skimage"
    if want in ("vtk", "skimage"):
        return want
    return _mesh_vtk.engine_name()


def mask_to_trimesh(mask, affine, ds_factor=2, smooth=None, prune_mm=0.0,
                    key=None, role=None):
    """按 MESH_ENGINE 分发到具体实现。

    smooth=None 时：vtk 走 MESH_SMOOTH（默认 5），skimage 走原来的 15。
    key/role 只用来查面数预算（MESH_FACE_BUDGET），不影响几何。
    """
    eng = mesh_engine()
    if eng == "vtk":
        return _mesh_vtk.mask_to_trimesh(
            mask, affine, ds_factor=ds_factor, smooth=smooth,
            prune_mm=prune_mm, key=key, role=role)
    # skimage 兜底：它撑不住全精度，硬性钳到 2 档，避免整机 OOM
    if ds_factor is None or int(ds_factor) < 2:
        print("  [WARN] skimage 引擎不支持全精度（峰值约 4.6GB），已回退 ds_factor=2")
        ds_factor = 2
    s = 15 if smooth is None else int(smooth)
    return _mask_to_trimesh_skimage(
        mask, affine, ds_factor=ds_factor, smooth=s, prune_mm=prune_mm)


def _mask_to_trimesh_skimage(mask, affine, ds_factor=2, smooth=15, prune_mm=0.0):
    """二值掩膜 -> trimesh（RAS 世界坐标，与桌面查看器一致）。
    prune_mm: >0 时按管径阈值剪除细血管（在降采样后计算，避免内存爆槓）。"""
    import skimage.measure
    import trimesh

    arr = downsample_binary((mask > 0), ds_factor) if ds_factor > 1 else (mask > 0)
    if arr.sum() == 0:
        return None
    if prune_mm > 0:
        from scipy import ndimage
        spacing_ds = np.linalg.norm(affine[:3, :3], axis=0) * ds_factor
        d = ndimage.distance_transform_edt(arr, sampling=spacing_ds)
        arr = (d >= prune_mm)
        if arr.sum() == 0:
            return None
    verts, faces, _, _ = skimage.measure.marching_cubes(arr, level=0.5)
    spacing, origin, R = np_affine_parts(affine)
    world = verts @ (R @ np.diag(spacing * ds_factor)).T + origin
    mesh = trimesh.Trimesh(vertices=world.astype(np.float32), faces=faces.astype(np.int64))
    mesh.remove_unreferenced_vertices()
    try:
        mesh.update_faces(mesh.nondegenerate_faces())
    except Exception:
        pass
    try:
        mesh.update_faces(mesh.unique_faces)
    except Exception:
        pass
    if smooth > 0:
        smooth_mesh_safe(mesh, iterations=smooth)
    try:
        _ = mesh.vertex_normals  # 触发法线计算
    except Exception:
        pass
    return mesh


def prune_thin_vessels(mask, affine, prune_mm=1.5, ds_factor=1):
    """按管径阈值剪除远端细血管：移除到边缘距离 < prune_mm(mm) 的体素，保留主干。
    ds_factor: 堵膜已降采样的倍数（用于校准 sampling）。"""
    if prune_mm <= 0:
        return mask
    from scipy import ndimage
    spacing = np.linalg.norm(affine[:3, :3], axis=0) * ds_factor
    d = ndimage.distance_transform_edt((mask > 0), sampling=spacing)
    return (d >= prune_mm)


def ct_surface_trimesh(ct_data, affine, ds_factor=4, threshold=-400.0):
    """CT 等值面（胸腔轮廓，可选背景）。"""
    import skimage.measure
    import trimesh

    from scipy import ndimage
    if ds_factor > 1:
        ct_data = ndimage.zoom(ct_data.astype(np.float32), 1.0 / ds_factor, order=1)
    arr = (ct_data > threshold).astype(np.uint8)
    if arr.sum() == 0:
        return None
    try:
        verts, faces, _, _ = skimage.measure.marching_cubes(arr, level=0.5)
    except Exception:
        return None
    spacing, origin, R = np_affine_parts(affine)
    world = verts @ (R @ np.diag(spacing * ds_factor)).T + origin
    mesh = trimesh.Trimesh(vertices=world.astype(np.float32), faces=faces.astype(np.int64))
    mesh.remove_unreferenced_vertices()
    try:
        _ = mesh.vertex_normals
    except Exception:
        pass
    return mesh


def export_glb(mesh, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # include_normals 必须显式打开：trimesh 5.0 默认**不写 NORMAL 属性**，
    # GLB 里只剩 POSITION，three.js 侧就只能按三角形算面法线（flat shading），
    # 于是每个三角面都看得清清楚楚，曲面像"由小平面拼出来的锯齿"。
    # 写入顶点法线后浏览器按共享顶点做平滑着色，轮廓之外不再有分面感。
    try:
        mesh.vertex_normals  # 触发计算，空网格会抛异常
        data = mesh.export(file_type="glb", include_normals=True)
    except Exception:
        data = mesh.export(file_type="glb")
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")


# ---------------------------------------------------------------------------
# 输入解析
# ---------------------------------------------------------------------------
def load_nifti(path):
    import nibabel as nib
    return nib.load(str(path))


def nifti_is_segmentation(img):
    d = np.asarray(img.dataobj)
    if d.dtype.kind == "f" or d.dtype.kind == "i":
        if d.min() < -500:  # HU 数据更像 CT
            return False
    return True


def masks_from_nifti(path, base_name, label_cfg=None):
    """返回 {key: (bool_mask, affine)}。

    多标签体数据按标注配置拆分（配置里没有的标签用 label_<数值>），
    二值体数据作为单个结构，键名取自文件名。
    """
    import nibabel as nib

    by_label = (label_cfg or {}).get("by_label", {})
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    if data.ndim != 3:
        return None
    labels = np.unique(data)
    labels = labels[labels > 0]
    out = {}
    if len(labels) > 1:
        for lab in labels:
            st = by_label.get(int(lab))
            key = st["key"] if st else ("label_%d" % int(lab))
            out[key] = ((data == lab), img.affine)
    else:
        key = base_name[:-7] if base_name.lower().endswith(".nii.gz") else Path(base_name).stem
        out[key] = ((data > 0), img.affine)
    return out


def load_ct(path):
    img = load_nifti(path)
    data = np.asarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    if data.dtype.kind in ("u", "i") and data.min() >= 0 and data.max() <= 4095:
        data = data.astype(np.int16) - 1024
    return np.ascontiguousarray(data), img.affine


def load_report_json(case_dir):
    rp = Path(case_dir) / "report.json"
    if not rp.exists():
        return {}
    try:
        return json.loads(rp.read_text(encoding="utf-8"))
    except Exception:
        return {}


def extract_from_case_dir(case_dir):
    """从数据目录收集：masks / ct / report / 标注配置。

    返回 (masks, ct_or_None, ct_affine, report, label_cfg)。
    """
    case_dir = Path(case_dir)
    label_cfg = load_label_config(case_dir)
    masks = {}
    affine = None
    ct_data, ct_affine = None, None

    combined = case_dir / "combined.nii.gz"
    if combined.exists():
        res = masks_from_nifti(combined, "combined.nii.gz", label_cfg)
        if res:
            for k, (m, a) in res.items():
                masks[k] = (m, a)
                if affine is None:
                    affine = a

    seg_dir = case_dir / "seg_totalseg"
    if seg_dir.is_dir():
        for p in sorted(seg_dir.glob("*.nii.gz")):
            key = p.name[:-7]
            if key in masks:
                continue
            img = load_nifti(p)
            masks[key] = (np.asarray(img.dataobj) > 0.5, img.affine)
            if affine is None:
                affine = img.affine

    for p in sorted(case_dir.glob("*.nii.gz")):
        key = p.name[:-7]
        if p.name == "combined.nii.gz" or key in masks:
            continue
        img = load_nifti(p)
        d = np.asarray(img.dataobj)
        if nifti_is_segmentation(img):
            masks[key] = ((d > 0.5), img.affine)
            if affine is None:
                affine = img.affine
        else:
            ct_data, ct_affine = np.ascontiguousarray(d), img.affine

    ct = case_dir / "ct.nii.gz"
    if ct.exists() and ct_data is None:
        ct_data, ct_affine = load_ct(ct)

    report = load_report_json(case_dir)
    if affine is None and ct_affine is not None:
        affine = ct_affine
    return masks, ct_data, ct_affine, report, label_cfg


# ---------------------------------------------------------------------------
# 构建病例
# ---------------------------------------------------------------------------
def build_case(case_dir, masks, ct_data, ct_affine, report, label_cfg=None):
    case_dir = Path(case_dir)
    mesh_dir = case_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    affine = None
    structures = []
    by_key = (label_cfg or {}).get("by_key", {})
    palette_idx = 0
    # ---- 中心线包：这类结构跳过网格化 ----
    # 传 180 KB 中心线代替 8.8 MB 网格，前端扫掠成真圆柱（任意放大都没有棱）。
    # 想回退成三角网格：容器里设 MESH_CENTERLINE=0。
    cline_keys = set()
    cl_path = case_dir / "centerlines.bin"
    if (os.environ.get("MESH_CENTERLINE", "1") != "0" and _read_centerlines
            and cl_path.exists()):
        try:
            cline_keys = set(_read_centerlines(str(cl_path)).keys())
            print("  [中心线] %s：按中心线渲染 %s"
                  % (cl_path.stat().st_size, sorted(cline_keys)))
        except Exception as e:
            print("  [WARN] centerlines.bin 解析失败，退回三角网格:", e)
            cline_keys = set()
    cline_url = ("/api/centerlines/%s" % case_dir.name) if cline_keys else None
    # ---- 隐式曲面包：优先级高于中心线 ----
    # 扫掠版的折痕来自「过渡球与管壁相切」，隐式曲面（SDF smooth-min）没有这个问题，
    # 但几何必须由服务端算好传回来（浏览器算不动 4000 万体素），约 1.2 MB。
    # 关掉：MESH_IMPLICIT=0（退回中心线扫掠）。
    im_keys = set()
    im_path = case_dir / "implicit.bin"
    if (os.environ.get("MESH_IMPLICIT", "1") != "0" and _read_implicit
            and im_path.exists()):
        try:
            im_keys = set(_read_implicit(str(im_path)).keys())
            print("  [隐式曲面] %s：按 SDF 网格渲染 %s"
                  % (im_path.stat().st_size, sorted(im_keys)))
        except Exception as e:
            print("  [WARN] implicit.bin 解析失败，退回中心线:", e)
            im_keys = set()
    im_url = ("/api/implicit/%s" % case_dir.name) if im_keys else None
    try:
        distal_prune_mm = float(os.environ.get("DISTAL_PRUNE_MM", "0.75"))
    except Exception:
        distal_prune_mm = 0.75
    # 网格降采样系数：数值越大内存/耗时越低（质量略降），容器内存紧张时调大
    try:
        ds_env = max(1, int(os.environ.get("MESH_DS_FACTOR", "2")))
    except Exception:
        ds_env = 2
    try:
        ds_wall = max(1, int(os.environ.get("WALL_DS_FACTOR", str(ds_env))))
    except Exception:
        ds_wall = ds_env
    used_keys = set()
    for idx, (raw_key, (m, a)) in enumerate(masks.items(), start=1):
        if not m.any():
            continue
        # key 可能直接来自上传文件名 / labels.json / NIfTI 头扩展，一律规范化，
        # 再保证互不覆盖（两个不同的非法名不能落到同一个 sN.glb 上）。
        key = safe_structure_key(raw_key, "s%d" % idx)
        base_key, n_dup = key, 1
        while key in used_keys:
            key = "%s_%d" % (base_key, n_dup)
            n_dup += 1
        used_keys.add(key)
        if affine is None:
            affine = a
        st = by_key.get(key)
        name = st["name"] if st else default_structure_name(key)
        if st and st.get("color"):
            color = st["color"]
        else:
            color = PALETTE[palette_idx % len(PALETTE)]
            palette_idx += 1
        role = st.get("role", "") if st else ""
        vox = abs(np.linalg.det(a)) / 1000.0  # cm^3
        if key in im_keys:
            # 隐式曲面：几何已经在 implicit.bin 里（量化顶点 + uint16 索引），
            # 前端解析后直接成 BufferGeometry。
            structures.append({
                "key": key,
                "name": name,
                "color": color,
                "role": role,
                "implicit": True,
                "implicit_url": im_url,
                "mesh": None,
                "volume_cm3": round(float(m.sum() * vox), 3),
                "voxels": int(m.sum()),
            })
            continue
        if key in cline_keys:
            # 中心线渲染：不建网格，前端按 centerlines.bin 扫掠成圆台。
            # 体积仍按掩膜体素算，结构条上的 cm³ 不受影响。
            structures.append({
                "key": key,
                "name": name,
                "color": color,
                "role": role,
                "centerline": True,
                "centerline_url": cline_url,
                "mesh": None,
                "volume_cm3": round(float(m.sum() * vox), 3),
                "voxels": int(m.sum()),
            })
            continue
        if role == ROLE_WALL:
            mesh = mask_to_trimesh(m, a, ds_factor=ds_wall, smooth=0,
                                   key=key, role=role)
        elif role == "lesion":
            # 逐病灶结节是小球（3~20mm）。默认 ds_factor=2 会把 3mm 的球降成
            # 半径 1~2 体素，marching cubes 出来是带棱角的小方块；病灶本来就小，
            # 全分辨率网格只有几百个面，代价可以忽略，所以这里不降采样。
            # smooth 给一点点，抹掉体素台阶但基本不改直径。
            mesh = mask_to_trimesh(m, a, ds_factor=1, smooth=8,
                                   key=key, role=role)
        else:
            prune_mm = distal_prune_mm if role == ROLE_VESSEL else 0.0
            mesh = mask_to_trimesh(m, a, ds_factor=ds_env, prune_mm=prune_mm,
                                   key=key, role=role)
        if mesh is None:
            continue
        fname = key + ".glb"
        dst = safe_mesh_path(mesh_dir, fname)
        if dst is None:       # 理论上不可达（key 已规范化），保留作纵深防御
            print("  [WARN] 非法网格文件名，跳过:", repr(fname))
            continue
        _mx, _med, _nlong = mesh_max_edge(mesh)
        if _nlong:
            print("  [网格自检] %s 有 %d 条超长边（最长 %.1fmm / 中位 %.2fmm），渲染可能出现毛刺"
                  % (key, _nlong, _mx, _med))
        export_glb(mesh, dst)
        structures.append({
            "key": key,
            "name": name,
            "color": color,
            # role 一并返回：前端据此把肺叶(lobe)默认渲染成 20% 半透明，
            # 否则五个肺叶一上来就把血管全遮住
            "role": role,
            "mesh": f"/api/mesh/{case_dir.name}/{fname}",
            "volume_cm3": round(float(m.sum() * vox), 3),
            "voxels": int(m.sum()),
        })
        gc.collect()

    # ---- 补充通道补出的淡磨玻璃：打 faint 标记 ----
    # 网页端侧栏的「显示淡磨玻璃结节」开关按这个字段过滤。lesions.json 里
    # faint_only=True 的条目来自补充通道（环形 / 大而淡软通道 / 组回退），按
    # structure_key 对上结构即可。读不到就当没有，不影响出图。
    try:
        _lp = case_dir / "lesions.json"
        if _lp.exists():
            _ld = json.loads(_lp.read_text(encoding="utf-8"))
            _faint_keys = {it.get("structure_key") for it in (_ld.get("items") or [])
                           if it.get("faint_only")}
            _faint_keys.discard(None)
            for s in structures:
                if s.get("role") == "lesion" and s.get("key") in _faint_keys:
                    s["faint"] = True
    except Exception as _e:
        print("  [WARN] 淡磨玻璃标记读取失败:", _e)

    case_info = {
        "case_id": case_dir.name,
        "name": report.get("case", case_dir.name),
        "structures": structures,
        "ct_mesh": None,
    }
    # ---- 肺段：桌面端预先网格化好的 18 段，这里只登记 ----
    # 服务端不重新网格化：18 段全分辨率 marching cubes 在 1.5G 内存上限的
    # 容器里会顶到上限，也比本地慢 3~4 倍。关掉：MESH_SEGMENTS=0。
    seg_json = case_dir / "segments.json"
    if seg_json.exists() and os.environ.get("MESH_SEGMENTS", "1") != "0":
        try:
            seg_data = json.loads(seg_json.read_text(encoding="utf-8"))
            n_add = 0
            for it in (seg_data.get("structures") or []):
                fname = str(it.get("mesh_file") or "")
                # mesh_file 来自上传包，同样按「basename + resolve 目录包含」校验
                seg_path = safe_mesh_path(mesh_dir, fname)
                if seg_path is None or not seg_path.is_file():
                    print("  [WARN] 跳过非法/缺失的肺段网格:", repr(fname))
                    continue
                seg_key = safe_structure_key(it.get("key"), "seg%d" % (n_add + 1))
                structures.append({
                    "key": seg_key,
                    "name": str(it.get("name")),
                    "color": it.get("color") or [0.8, 0.8, 0.8],
                    "role": "segment",
                    "mesh": "/api/mesh/%s/%s" % (case_dir.name, fname),
                    "volume_cm3": it.get("volume_cm3"),
                })
                n_add += 1
            case_info["segments"] = {"count": n_add,
                                     "missing": seg_data.get("missing", [])}
            print("  [肺段] 登记 %d 段网格" % n_add)
        except Exception as e:
            print("  [WARN] segments.json 解析失败，跳过肺段:", e)

    # ---- 病灶：不再单独下发清单 ----
    # 2026-11-16 起桌面端把每个病灶写成独立标签（40 起），后端在
    # structures 里就已经是「结节1 20.0mm」这样一条独立结构，自带显隐与
    # 透明度，不需要额外的清单区块。lesions.json 仍随病例落盘供追溯。
    if cline_url:
        case_info["centerline_url"] = cline_url
    if im_url:
        case_info["implicit_url"] = im_url

    if ct_data is not None:
        m = ct_surface_trimesh(ct_data, ct_affine)
        if m is not None:
            fname = "ct_surface.glb"
            ct_dst = safe_mesh_path(mesh_dir, fname)
            if ct_dst is not None:
                export_glb(m, ct_dst)
                case_info["ct_mesh"] = f"/api/mesh/{case_dir.name}/{fname}"

    if affine is not None:
        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        case_info["spacing_mm"] = [round(float(x), 4) for x in spacing]
        case_info["dimensions"] = list(masks[list(masks.keys())[0]][0].shape) if masks else None

    write_json_atomic(case_dir / "report.json", case_info)
    return case_info


# ---------------------------------------------------------------------------
# 上传包预算（F11）
# ---------------------------------------------------------------------------
def validate_zip_budget(z):
    """zip 解压前的预算检查；任何一项超限或路径越界都抛 ValueError。"""
    infos = z.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        raise ValueError("zip 内文件数超过上限 %d" % MAX_ZIP_ENTRIES)
    uncompressed = sum(it.file_size for it in infos)
    if uncompressed > MAX_ZIP_UNCOMPRESSED:
        raise ValueError("zip 解压后体积超过上限")
    compressed = sum(it.compress_size for it in infos) or 1
    if uncompressed > 64 * 1024 * 1024 and uncompressed / compressed > MAX_ZIP_RATIO:
        raise ValueError("zip 压缩比异常，疑似压缩炸弹")
    for it in infos:
        path = Path(it.filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("zip 内含越界路径: %s" % it.filename)
        if not it.is_dir() and it.file_size > MAX_UPLOAD_FILE_BYTES:
            raise ValueError("zip 内单文件超过上限: %s" % it.filename)


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
def _process_upload_worker(case_dir, case_name, upload_dir=None):
    """后台异步处理上传的病例（受并发信号量限制，避免同时占用内存）。

    upload_dir 为上传暂存目录（本地临时盘）；缺省回退到 case_dir/upload，
    兼容旧调用与历史数据。处理结束（成功或失败）都会清掉暂存目录。
    """
    staging = Path(upload_dir) if upload_dir else (case_dir / "upload")
    with _PROCESS_SEM:
        try:
            tmp = staging
            if not tmp.is_dir():
                (case_dir / "error.txt").write_text("上传暂存目录不存在", encoding="utf-8")
                return
            masks, ct_data, ct_affine, report = {}, None, None, {}
            label_cfg = load_label_config(tmp, case_dir)
            for p in sorted(tmp.iterdir()):
                fname = p.name
                if fname.lower().endswith(".zip"):
                    with zipfile.ZipFile(p) as z:
                        validate_zip_budget(z)
                        z.extractall(tmp / "_zip")
                    masks, ct_data, ct_affine, report, label_cfg = extract_from_case_dir(tmp / "_zip")
                    break
                elif fname.lower().endswith((".nii", ".nii.gz")):
                    img = load_nifti(p)
                    if nifti_is_segmentation(img):
                        res = masks_from_nifti(p, fname, label_cfg)
                        if res:
                            masks.update(res)
                    else:
                        ct_data, ct_affine = load_ct(p)
            if not masks and ct_data is None:
                files_info = []
                for p in sorted(tmp.iterdir()):
                    try:
                        files_info.append("%s (%d bytes)" % (p.name, p.stat().st_size))
                    except Exception:
                        files_info.append(p.name)
                (case_dir / "error.txt").write_text(
                    "无法识别文件：需要分割 nii.gz、多标签 nii.gz 或数据目录 zip。收到: " + "; ".join(files_info),
                    encoding="utf-8")
                return
            # 中心线包 / 隐式曲面包 / 病灶清单随病例目录落盘
            # （build_case 从 case_dir 读；暂存目录随后会删）
            for nm in ("centerlines.bin", "implicit.bin", "lesions.json"):
                for src in (tmp / "_zip" / nm, tmp / nm):
                    if src.exists():
                        shutil.copy2(str(src), str(case_dir / nm))
                        break
            # 肺段：桌面端已经网格化成 seg01-18.glb，服务端只做拷贝登记。
            # 不在服务端重新网格化的原因：18 段全分辨率 marching cubes 在
            # 1.5G 内存上限的容器里会顶到上限，而且比本地慢 3~4 倍。
            seg_json_src = tmp / "_zip" / "segments.json"
            if seg_json_src.exists():
                shutil.copy2(str(seg_json_src), str(case_dir / "segments.json"))
                m_src = tmp / "_zip" / "meshes"
                if m_src.is_dir():
                    (case_dir / "meshes").mkdir(parents=True, exist_ok=True)
                    n_cp = 0
                    for g in sorted(m_src.glob("*.glb")):
                        g_dst = safe_mesh_path(case_dir / "meshes", g.name)
                        if g_dst is None:
                            continue
                        shutil.copy2(str(g), str(g_dst))
                        n_cp += 1
                    print("  [肺段] 接收 %d 个 GLB" % n_cp)
            case_info = build_case(case_dir, masks, ct_data, ct_affine, report, label_cfg)
            if not case_info["structures"] and case_info["ct_mesh"] is None:
                (case_dir / "error.txt").write_text("未提取到任何结构网格", encoding="utf-8")
                return
            if case_name and case_name.strip():
                case_info["name"] = case_name.strip()
                write_json_atomic(case_dir / "report.json", case_info)
            print("case processed:", case_dir.name)
        except Exception as e:
            try:
                (case_dir / "error.txt").write_text("处理失败: %s" % e, encoding="utf-8")
            except Exception:
                pass
            print("case processing error:", case_dir.name, e)
        finally:
            # 暂存目录用完即删：持久盘上不再堆积整份上传原件
            if upload_dir:
                shutil.rmtree(staging, ignore_errors=True)
            gc.collect()


@app.post("/api/process", dependencies=[Depends(require_write)])
async def process_files(request: Request, files: list[UploadFile] = File(...),
                        name: str = Form(None), filename: str = Form(None)):
    if not files:
        return JSONResponse({"error": "未上传文件"}, status_code=400)
    if len(files) > MAX_UPLOAD_FILES:
        return JSONResponse({"error": "文件数超过上限 %d" % MAX_UPLOAD_FILES},
                            status_code=413)

    start_upload_workers()
    # case_id 会直接当目录名和 URL 用，也是扫码访问的唯一凭据之一：
    # 原来随机部分只有 6 个 hex（24 bit），爆破空间太小。时间戳部分本身可猜，
    # 所以随机段拉到 16 hex（64 bit）。
    case_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:16]
    case_dir = OUTPUT_DIR / case_id
    # 原始上传先落本地临时盘（快、不占持久盘），处理完由 worker 删除
    tmp = UPLOAD_STAGING / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    def _cleanup():
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(case_dir, ignore_errors=True)

    use_filename = (filename or "").strip()
    total = 0
    try:
        for uf in files:
            fname = safe_upload_name(use_filename or (uf.filename or "file"))
            use_filename = ""
            save_path = tmp / fname
            # 异步分块读入，避免大文件同步读阻塞事件循环
            size = 0
            with save_path.open("wb") as f:
                while True:
                    chunk = await uf.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    total += len(chunk)
                    if size > MAX_UPLOAD_FILE_BYTES or total > MAX_UPLOAD_TOTAL_BYTES:
                        raise ValueError(
                            "上传体积超过上限（单文件 %d MB / 单次 %d MB）" % (
                                MAX_UPLOAD_FILE_BYTES // (1024 * 1024),
                                MAX_UPLOAD_TOTAL_BYTES // (1024 * 1024)))
                    f.write(chunk)
            if size == 0:
                save_path.unlink(missing_ok=True)
    except ValueError as e:
        _cleanup()
        return JSONResponse({"error": str(e)}, status_code=413)
    except Exception as e:
        _cleanup()
        return JSONResponse({"error": "上传失败: %s" % e}, status_code=400)

    try:
        _UPLOAD_QUEUE.put_nowait((case_dir, name, tmp))
    except queue.Full:
        _cleanup()
        return JSONResponse({"error": "服务繁忙：上传队列已满，请稍后重试"}, status_code=503)
    return {"status": "processing", "case_id": case_id}


def neutralize_case_info(info):
    """小程序送审安全：响应中不出现任何人体结构相关字段值。

    - structures[].name  -> 中性「结构 N」
    - structures[].key   -> 中性 sN（原 key 如 lung_arteries 不下发）
    - structures[].mesh  -> /api/mesh/{case}/nN.glb（网格路由按序号别名解析回真实文件）
    只在响应层替换，不改磁盘上的 report.json，网页端仍可取到真实名称。
    """
    if isinstance(info, dict) and isinstance(info.get("structures"), list):
        case_id = str(info.get("case_id") or "")
        structs = []
        for i, st in enumerate(info["structures"], start=1):
            ns = dict(st)
            ns["name"] = "结构 %d" % i
            ns["key"] = "s%d" % i
            if isinstance(st.get("mesh"), str):
                ns["mesh"] = "/api/mesh/%s/n%d.glb" % (case_id, i)
            structs.append(ns)
        info = dict(info)
        info["structures"] = structs
    return info


@app.get("/api/case/{case_id}")
def get_case(case_id: str, neutral: bool = False):
    """neutral=1（小程序请求用）：structures 的 name/key/mesh 一律替换为中性
    「结构 N / sN / nN.glb」，响应中不出现任何人体结构名称；缺省 false 返回
    真实名称（网页端用）。磁盘上的 report.json 不受影响。"""
    if not valid_case_id(case_id):
        return JSONResponse({"error": "非法病例编号"}, status_code=400)
    d = OUTPUT_DIR / case_id
    if not (d / "report.json").exists():
        real = resolve_case_id(case_id)
        if real != case_id:
            case_id = real
            d = OUTPUT_DIR / case_id
    rp = d / "report.json"
    if not rp.exists():
        ep = d / "error.txt"
        if ep.exists():
            return JSONResponse({"error": ep.read_text(encoding="utf-8")}, status_code=400)
        return JSONResponse({"error": "数据不存在或处理中"}, status_code=404)
    info = json.loads(rp.read_text(encoding="utf-8"))
    if neutral:
        info = neutralize_case_info(info)
    return info

@app.delete("/api/case/{case_id}", dependencies=[Depends(require_write)])
def delete_case(case_id: str, alias_to: str = ""):
    """删除病例。alias_to=新 case_id 时顺手登记别名，
    让已经发出去的旧二维码继续指向重传后的新结果。"""
    if not valid_case_id(case_id) or (alias_to and not valid_case_id(alias_to)):
        return JSONResponse({"error": "非法病例编号"}, status_code=400)
    d = OUTPUT_DIR / case_id
    rp = d / "report.json"
    if not rp.exists():
        return JSONResponse({"error": "数据不存在"}, status_code=404)
    shutil.rmtree(d, ignore_errors=True)
    aliased = set_alias(case_id, alias_to) if alias_to else False
    return {"ok": True, "case_id": case_id,
            "alias_to": (alias_to if aliased else None)}

@app.post("/api/case/{case_id}/rename", dependencies=[Depends(require_write)])
def rename_case(case_id: str, payload: dict):
    if not valid_case_id(case_id):
        return JSONResponse({"error": "非法病例编号"}, status_code=400)
    rp = OUTPUT_DIR / case_id / "report.json"
    if not rp.exists():
        return JSONResponse({"error": "数据不存在"}, status_code=404)
    new_name = (payload.get("name") or "").strip()
    if not new_name:
        return JSONResponse({"error": "名称不能为空"}, status_code=400)
    info = json.loads(rp.read_text(encoding="utf-8"))
    info["name"] = new_name
    write_json_atomic(rp, info)
    return {"ok": True, "case_id": case_id, "name": new_name}


@app.get("/api/centerlines/{case_id}")
def get_centerlines(case_id: str):
    """血管/气管的中心线包（方案A）。

    前端拿到后用 DataView 解析，按分支折线+半径扫掠成圆台，替代三角网格。
    体积通常是 100~250 KB，而等价的 GLB 是 8~9 MB。
    """
    case_id = resolve_case_id(case_id)
    if not case_id:
        return JSONResponse({"error": "非法病例编号"}, status_code=400)
    p = OUTPUT_DIR / case_id / "centerlines.bin"
    if not p.exists():
        return JSONResponse({"error": "该病例没有中心线数据"}, status_code=404)
    return FileResponse(p, media_type="application/octet-stream",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/implicit/{case_id}")
def get_implicit(case_id: str):
    """血管/气管的隐式曲面网格包（SDF + marching cubes）。

    量化顶点（uint16 ×3）+ 顶点的包围盒 + uint16 索引，十几万三角约 1 MB。
    前端 implicit.js 解析后用 BufferGeometry 直接渲染，分叉处是 smooth-min
    生成的圆角，没有扫掠过渡球的那圈相切折痕。
    """
    case_id = resolve_case_id(case_id)
    if not case_id:
        return JSONResponse({"error": "非法病例编号"}, status_code=400)
    p = OUTPUT_DIR / case_id / "implicit.bin"
    if not p.exists():
        return JSONResponse({"error": "该病例没有隐式曲面数据"}, status_code=404)
    return FileResponse(p, media_type="application/octet-stream",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/mesh/{case_id}/{name}")
def get_mesh(case_id: str, name: str):
    if not valid_case_id(case_id):
        return JSONResponse({"error": "非法病例编号"}, status_code=400)
    real_id = resolve_case_id(case_id)
    if not real_id:
        return JSONResponse({"error": "非法病例编号"}, status_code=400)
    mesh_dir = OUTPUT_DIR / real_id / "meshes"
    p = safe_mesh_path(mesh_dir, name)
    if p is None or not p.is_file():
        # 中性别名：nN.glb -> report.json 中第 N 个结构的真实网格文件（送审响应用）
        m = re.fullmatch(r"n(\d+)\.glb", name, re.IGNORECASE)
        p = None
        if m:
            try:
                info = json.loads(
                    (OUTPUT_DIR / real_id / "report.json").read_text(encoding="utf-8"))
                idx = int(m.group(1)) - 1
                structs = info.get("structures") or []
                real = safe_structure_key(structs[idx].get("key"), "") + ".glb"
                p = safe_mesh_path(mesh_dir, real)
            except Exception:
                p = None
        if p is None or not p.is_file():
            return JSONResponse({"error": "网格不存在"}, status_code=404)
    return FileResponse(p, media_type="model/gltf-binary")


@app.get("/api/health")
def health():
    """存活探针。只报状态与可写性：不返回挂载路径，避免匿名探测暴露内部布局。"""
    info = storage_info()
    return {"status": "ok",
            "storage": {"writable": bool(info.get("writable")),
                        "free_gb": info.get("free_gb")}}


@app.get("/api/storage")
def storage_status(_: bool = Depends(require_admin)):
    """存储详情（强制刷新缓存），排障用。内部路径信息，需管理凭据。"""
    return storage_info(refresh=True)


@app.get("/api/cases")
def list_cases(_: bool = Depends(require_admin)):
    out = []
    if OUTPUT_DIR.is_dir():
        for d in sorted(OUTPUT_DIR.iterdir()):
            rp = d / "report.json"
            if rp.exists():
                try:
                    info = json.loads(rp.read_text(encoding="utf-8"))
                    out.append({"case_id": d.name, "name": info.get("name", d.name),
                                "n": len(info.get("structures", [])),
                                "created": d.stat().st_mtime})
                except Exception:
                    continue
    return out


# ---------------------------------------------------------------------------
# 微信小程序码
# ---------------------------------------------------------------------------
WX_CONFIG_PATH = ROOT / "wx_config.json"
_wx_token = {"token": None, "expires": 0.0}


def _load_wx_config():
    cfg = {}
    if WX_CONFIG_PATH.exists():
        try:
            cfg = json.loads(WX_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    cfg.setdefault("appid", os.environ.get("WX_APPID", ""))
    cfg.setdefault("secret", os.environ.get("WX_SECRET", ""))
    cfg.setdefault("env_version", "release")
    return cfg


def _wx_access_token():
    cfg = _load_wx_config()
    if not cfg["appid"] or not cfg["secret"]:
        raise RuntimeError("未配置 wx_config.json(appid/secret)，无法生成小程序码")
    now = time.time()
    if _wx_token["token"] and _wx_token["expires"] > now + 60:
        return _wx_token["token"]
    url = ("https://api.weixin.qq.com/cgi-bin/token?grant_type=client_credential"
           "&appid=%s&secret=%s" % (urllib.parse.quote(cfg["appid"]), urllib.parse.quote(cfg["secret"])))
    with urllib.request.urlopen(url, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    if "access_token" not in data:
        raise RuntimeError("获取 access_token 失败: %s" % data)
    _wx_token["token"] = data["access_token"]
    _wx_token["expires"] = now + float(data.get("expires_in", 7200))
    return data["access_token"]


def _case_exists(case_id):
    return (OUTPUT_DIR / case_id / "report.json").exists()


def _wx_post_png(url, body):
    """POST JSON 到微信接口，成功返回 (png_bytes, None)，失败返回 (None, err_dict)。"""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        return None, {"errcode": -1, "errmsg": e.read().decode("utf-8", "ignore")}
    if data[:1] == b"{":  # 微信出错时返回 JSON
        try:
            return None, json.loads(data.decode("utf-8"))
        except Exception:
            return None, {"errcode": -1, "errmsg": "无法解析微信返回"}
    return data, None


@app.get("/api/wxacode")
def wxacode(case: str, env: str = None, env_version: str = None):
    """生成打开该病例 3D 页的微信小程序码(PNG)。

    优先 `getwxacodeunlimit`（scene=c=<id>，不限量）；失败时降级到
    `getwxacode`（path=pages/viewer/viewer?c=<id>，总量 10 万张）。

    ⚠️ 历史坑（2026-10-19 定位）：接口路径是 **`/wxa/getwxacodeunlimit`**，
    没有 "ed" 后缀。此前一直写成 `getwxacodeunlimited`，微信对不存在的路径
    返回的正是 `40066 invalid url` —— 这个错误码极具误导性，会让人以为是
    「页面不存在 / 小程序未发布 / 未备案」，实测与这些都无关，纯路径拼错。
    排查时用 `getwxacode` 作对照即可快速区分（它能通、unlimited 全参数报
    40066，就说明不是页面或账号问题）。

    前端 `viewer.js` 的 resolveCaseId 同时认 `options.c` 与 scene，两种码都能直达。
    响应头 `X-Wxacode-Mode` 标明实际用的是哪种（unlimited / limited）。
    """
    if not _case_exists(case):
        return JSONResponse({"error": "数据不存在"}, status_code=404)
    cfg = _load_wx_config()
    ver = env_version or env or cfg.get("env_version", "release")
    if ver not in ("release", "trial", "develop"):
        ver = "release"
    try:
        token = _wx_access_token()
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    tok_q = urllib.parse.quote(token)
    unlimited_body = {
        "scene": "c=" + case,
        "page": "pages/viewer/viewer",
        "check_path": False,
        "env_version": ver,
        "width": 430,
        "auto_color": False,
    }
    data, err = _wx_post_png(
        "https://api.weixin.qq.com/wxa/getwxacodeunlimit?access_token=" + tok_q, unlimited_body)
    mode = "unlimited"
    if err is not None:
        limited_body = {"path": "pages/viewer/viewer?c=" + case, "width": 430, "auto_color": False}
        data, err2 = _wx_post_png(
            "https://api.weixin.qq.com/wxa/getwxacode?access_token=" + tok_q, limited_body)
        mode = "limited"
        if err2 is not None:
            return JSONResponse({
                "error": "生成小程序码失败: %s" % err2,
                "unlimited_error": err,
                "hint": "两种接口都失败：请确认小程序已发布正式版本，且 viewer 页面在线上版本中存在",
            }, status_code=502)
    # 微信两种接口返回的图片格式不固定（实测 limited 给 JPEG），按魔数标 Content-Type
    if data[:4] == b"\x89PNG":
        media = "image/png"
    elif data[:2] == b"\xff\xd8":
        media = "image/jpeg"
    else:
        media = "image/png"
    return Response(content=data, media_type=media, headers={"X-Wxacode-Mode": mode})


@app.get("/api/qrcode")
def qrcode(case: str, base: str = ""):
    """生成指向网页版深链的普通二维码(PNG)。base 为网页版访问地址，如 http://192.168.1.10:8000。"""
    if not _case_exists(case):
        return JSONResponse({"error": "数据不存在"}, status_code=404)
    # base 由调用方传入并原样编码进二维码：限定协议与长度，阻断 javascript:/data:
    # 这类可以直接塞进扫码结果的 scheme；配置了 LUNG3D_QR_HOST_ALLOW 时再按主机名白名单校验。
    if base:
        base = base.strip().rstrip("/")
        if len(base) > 200 or "\n" in base or "\r" in base:
            return JSONResponse({"error": "base 参数非法"}, status_code=400)
        try:
            _u = urllib.parse.urlsplit(base)
        except ValueError:
            return JSONResponse({"error": "base 参数非法"}, status_code=400)
        if _u.scheme not in ("http", "https") or not _u.netloc:
            return JSONResponse({"error": "base 必须是 http(s) 地址"}, status_code=400)
        _allow = [h.strip().lower() for h in
                  (os.environ.get("LUNG3D_QR_HOST_ALLOW") or "").split(",") if h.strip()]
        if _allow and _u.hostname and _u.hostname.lower() not in _allow:
            return JSONResponse({"error": "base 主机不在白名单内"}, status_code=400)
    try:
        import segno
    except ImportError:
        return JSONResponse({"error": "缺少 segno 库: pip install segno"}, status_code=500)
    link = (base or "http://localhost:8000") + "/?case=" + urllib.parse.quote(case)
    qr = segno.make(link, error="h")
    buf = io.BytesIO()
    qr.save(buf, kind="png", scale=8, border=2)
    return Response(content=buf.getvalue(), media_type="image/png")

def cleanup_old_cases(days=7):
    """删除超过 days 天未更新的病例（存储自动清理）。days<=0 时不做任何删除。"""
    if days is None or days <= 0:
        return 0
    cutoff = time.time() - days * 86400
    if not OUTPUT_DIR.is_dir():
        return 0
    removed = 0
    for d in OUTPUT_DIR.iterdir():
        try:
            # 跳过 _aliases.json 之类的普通文件：对文件 rmtree 会抛异常
            if not d.is_dir():
                continue
            # 内部目录不是病例：_audit 存审计日志（长期留证），绝不能被当成
            # 过期病例删掉。之前只看「是不是目录」，_audit 一旦 30 天没写入
            # 就会被整目录 rmtree，写操作留证直接断档。
            if d.name.startswith("_"):
                continue
            rp = d / "report.json"
            mtime = rp.stat().st_mtime if rp.exists() else d.stat().st_mtime
            if mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
                print("auto-deleted expired case:", d.name)
        except Exception:
            continue
    return removed


def cleanup_stale_uploads(days=1):
    """清掉遗留的上传暂存目录（进程被杀 / 容器重启留下的孤儿）。"""
    cutoff = time.time() - days * 86400
    if not UPLOAD_STAGING.is_dir():
        return 0
    removed = 0
    for d in UPLOAD_STAGING.iterdir():
        try:
            if d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        except Exception:
            continue
    return removed


def _cleanup_loop(interval_hours=6, days=None):
    while True:
        try:
            d = case_expire_days() if days is None else days
            if d and d > 0:
                cleanup_old_cases(d)
            cleanup_stale_uploads()
        except Exception:
            pass
        time.sleep(interval_hours * 3600)


@app.on_event("startup")
def _start_auto_cleanup():
    start_upload_workers()
    ok, msg = ensure_storage()
    info = storage_info(refresh=True)
    if ok:
        print("[Lung3D] storage ready: backend=%s path=%s staging=%s free=%sGB" % (
            info["backend"], info["path"], info["staging"], info["free_gb"]))
        if info["backend"] == "local":
            print("[Lung3D] WARNING 存储为容器本地盘，重启/缩容会丢数据；"
                  "生产请设置 CASE_ROOT 指向挂载盘或 CFS")
    else:
        print("[Lung3D] ERROR 存储不可写: %s (%s)" % (info["path"], msg))
    t = threading.Thread(target=_cleanup_loop, args=(6,), kwargs={"days": None}, daemon=True)
    t.start()
    d = case_expire_days()
    print("[Lung3D] auto cleanup started: CASE_EXPIRE_DAYS=%s (%s), every 6h" % (
        d, "disabled" if d <= 0 else "days"))



def main():
    import uvicorn

    global OUTPUT_DIR

    ap = argparse.ArgumentParser(description="Lung3D Web 后端")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--web", default=str(ROOT / "web"),
                    help="网页前端静态目录(可选)")
    ap.add_argument("--case-root", default=None,
                    help="病例产物根目录（等价于环境变量 CASE_ROOT）")
    args = ap.parse_args()

    # 命令行参数优先于环境变量（必须在挂载静态目录之前生效）
    if args.case_root:
        os.environ[CASE_ROOT_ENV] = args.case_root
        OUTPUT_DIR = _resolve_dir(CASE_ROOT_ENV, DEFAULT_CASE_ROOT)

    web_dir = Path(args.web)
    if web_dir.is_dir():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    ok, msg = ensure_storage()
    info = storage_info(refresh=True)
    print(f"Lung3D API: http://{args.host}:{args.port}")
    print(f"存储后端: {info['backend']}  病例目录: {info['path']}  "
          f"暂存目录: {info['staging']}  可用: {info['free_gb']}GB")
    if not ok:
        print(f"⚠️ 存储不可写: {msg}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()