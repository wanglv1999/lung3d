# -*- coding: utf-8 -*-
"""Lung3D 本地重建 → 按患者姓名归档 → 自动上传到小程序后端 → 出小程序码

用法（三条路，任选）：

  1) 给一个 DICOM 病例目录，自动跑完重建再上传
     python lung3d_publish.py --dicom "F:\\CT数据\\XX　00000000"

  2) 已经跑过重建，直接发布现有病例目录
     python lung3d_publish.py --case "E:\\lung3d_publish\\out\\case_001_XX"

  3) 只看会发生什么，不真的上传
     python lung3d_publish.py --dicom "..." --dry-run

关键设计（不要改）：
  * 上传包 zip 里的文件名**必须**是 `combined.nii.gz`。后端 lung3d_api.py
    的 extract_from_case_dir() 只对这个名字走"按标签拆分"的分支；改名后会落进
    "单个二值 nii.gz"分支，把 4 个标签二值化成一大块，三维图直接报废。
  * 患者姓名通过上传参数 `name` 传，落在 report.json 的 name 上 ——
    小程序列表显示的就是它。本地归档副本才改成 `<患者姓名>.nii.gz`。
"""
import argparse
import atexit
import http.client
import io
import json
import os
import queue
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

_IS_WINDOWS = sys.platform == "win32"
_PUBLISH_DIR = Path(__file__).resolve().parent      # <root>/lung3d_git/publish
_REPO_DIR = _PUBLISH_DIR.parent                     # <root>/lung3d_git
_ROOT_DIR = _REPO_DIR.parent                        # <root>


def _default_lung3d_home():
    """Lung3D 安装目录。

    优先级：环境变量 LUNG3D_HOME > Windows 用户级安装位置 > 本仓库目录。
    换机器或换系统后不必改代码，设环境变量即可。
    """
    env = (os.environ.get("LUNG3D_HOME") or "").strip()
    if env:
        return Path(env)
    if _IS_WINDOWS:
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        cand = Path(local) / "Programs" / "Lung3D"
        if cand.is_dir():
            return cand
        user = os.environ.get("USERNAME", "")
        return Path(r"C:\Users\%s\AppData\Local\Programs\Lung3D" % user)
    return _REPO_DIR


DEFAULT_LUNG3D = _default_lung3d_home()
DEFAULT_WORK = Path((os.environ.get("LUNG3D_WORK") or "").strip()
                    or (_ROOT_DIR / "lung3d_publish"))


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
# 日志：文件同步写 + 控制台交给后台线程
#
# 为什么要绕这一圈：Windows 控制台一旦进了「快速编辑」选区（鼠标在窗口里点一下
# 或拖一下就会进），所有输出都会被挂起，直接 print 的话主线程就永远停在那行上，
# 上传和轮询全部停摆 —— 看着像「后端出网格卡住」，其实服务端早就处理完了。
# 所以：文件日志永远同步落盘（文件不会阻塞），控制台只由后台线程去喂，
# 队列满了就丢几行。宁可少打几个字，也不能拖死主流程。
_LOG_Q = queue.Queue(maxsize=4000)
_LOG_STOP = object()
_LOG_FH = None          # None=还没打开；False=打不开，别每行都重试
_LOG_DROPPED = 0
_LOG_PATH = (DEFAULT_WORK / "logs"
             / ("publish_%s.log" % time.strftime("%Y%m%d_%H%M%S")))


def set_log_file(path):
    """把日志文件指到别处（main 拿到 --work 之后调用）。"""
    global _LOG_FH, _LOG_PATH
    if _LOG_FH not in (None, False):
        try:
            _LOG_FH.close()
        except Exception:
            pass
    _LOG_FH = None
    _LOG_PATH = Path(path)
    return _LOG_PATH


def _log_file():
    global _LOG_FH
    if _LOG_FH is None:
        try:
            _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            _LOG_FH = open(str(_LOG_PATH), "a", encoding="utf-8", buffering=1)
        except Exception:
            _LOG_FH = False
    return None if _LOG_FH is False else _LOG_FH


def _console_pump():
    """唯一往 stdout 写东西的地方。控制台冻结时只阻塞这条线程。"""
    while True:
        item = _LOG_Q.get()
        try:
            if item is _LOG_STOP:
                return
            sys.stdout.write(item)
            sys.stdout.flush()
        except Exception:
            pass            # stdout 为 None（pythonw）/已关闭：吞掉继续跑
        finally:
            _LOG_Q.task_done()


def log(msg):
    global _LOG_DROPPED
    line = time.strftime("[%H:%M:%S] ") + str(msg) + "\n"
    fh = _log_file()
    if fh is not None:
        try:
            fh.write(line)      # 文件不会阻塞，主流程至少留下完整记录
        except Exception:
            pass
    try:
        _LOG_Q.put_nowait(line)
    except queue.Full:
        _LOG_DROPPED += 1       # 控制台卡住了：丢日志，绝不阻塞
        return
    if _LOG_DROPPED:
        n, _LOG_DROPPED = _LOG_DROPPED, 0
        try:
            _LOG_Q.put_nowait(
                "(控制台卡住期间跳过 %d 行输出，完整内容见日志文件)\n" % n)
        except queue.Full:
            _LOG_DROPPED = n


def _flush_logs(timeout=2.0):
    """退出前尽量把队列送空；送不出去也不拦着进程退出。"""
    try:
        _LOG_Q.put_nowait(_LOG_STOP)
    except queue.Full:
        return
    deadline = time.time() + timeout
    while _LOG_Q.unfinished_tasks and time.time() < deadline:
        time.sleep(0.02)


threading.Thread(target=_console_pump, name="console-log", daemon=True).start()
atexit.register(_flush_logs)


def safe_name(s):
    """把患者姓名弄成可用作文件名的形式：全角空格、路径非法字符全部处理掉。"""
    s = (s or "").replace("\u3000", " ").replace("\u00a0", " ")
    s = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s or "未命名病例"


def human(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return "%.1f %s" % (n, unit)
        n /= 1024


def venv_python(lung3d_dir):
    """取虚拟环境里的 Python 解释器；Windows 在 Scripts\\，Linux/macOS 在 bin/。"""
    root = Path(lung3d_dir) / ".venv"
    for rel in (("Scripts", "python.exe"), ("bin", "python"), ("bin", "python3")):
        p = root.joinpath(*rel)
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------
# 1. 读 DICOM 里的患者姓名
# --------------------------------------------------------------------------
def is_dicom_file(p, head=None):
    """PACS 导出的文件常常没有扩展名，只能看 128 字节后的 DICM 魔数。"""
    try:
        if head is None:
            with open(str(p), "rb") as f:
                head = f.read(132)
        return len(head) >= 132 and head[128:132] == b"DICM"
    except OSError:
        return False


def series_dir(dicom_dir):
    """在病例目录里找出真正装切片的那一层（层数最多的子目录；没有子目录就用自身）。"""
    root = Path(dicom_dir)
    if not root.is_dir():
        return None, 0
    best, best_n = None, 0
    for d in [root] + [x for x in root.iterdir() if x.is_dir()]:
        try:
            n = sum(1 for f in d.iterdir() if f.is_file() and is_dicom_file(f))
        except OSError:
            n = 0
        if n > best_n:
            best, best_n = d, n
    return best, best_n


def _fix_pn_encoding(text, raw=None):
    """DICOM 没声明 SpecificCharacterSet 时，pydicom 会把中文按 Latin-1 解成乱码。

    例：GBK 字节 d5 c5 c8 fd（「张三」）在未声明字符集时会被读成「ÕÅÈý」。
    反过来把 latin-1 字符编回字节、再按 GB18030 解即可还原；
    只有「含 Latin-1 扩展字符且解出 CJK」才采用，正常拼音/已正确解码的中文不动。
    """
    if not text or all(ord(c) < 128 for c in text):
        return text
    if any(ord(c) >= 0x2E80 for c in text):      # 已经解出汉字，声明没问题
        return text
    data = raw if isinstance(raw, (bytes, bytearray)) else None
    if data is None:
        try:
            data = text.encode("latin-1")
        except UnicodeEncodeError:
            return text
    data = bytes(data).strip(b"\x00 ")
    try:
        fixed = data.decode("gb18030")
    except UnicodeDecodeError:
        return text
    if any("\u4e00" <= c <= "\u9fff" for c in fixed):
        return fixed.strip()
    return text


def _probe_series(sdir):
    """（需 pydicom）扫描目录，取「层数最多的那个序列」的患者信息与层方位。

    返回 {patient_name, patient_id, study_date, iop, series_files}；
    读不出东西返回 {}。iop 是 ImageOrientationPatient 的 6 个数，
    上层据此判断轴位/矢状位/冠状位。
    """
    import pydicom

    def isd(p):
        try:
            with open(str(p), "rb") as f:
                h = f.read(132)
            return len(h) >= 132 and h[128:132] == b"DICM"
        except OSError:
            return False

    d = Path(sdir)
    files = sorted(p for p in d.iterdir() if p.is_file() and isd(p))
    if not files:
        return {}
    # 层数多的序列通常上千个文件，全读太慢；均匀抽样足够判断方位和序列归属
    stride = max(1, len(files) // 200)
    # 按 SeriesInstanceUID 分组：重建端选的也是层数最多的那个序列，
    # 方位必须取自同一个序列（目录里常常混着定位像/别的重建序列）。
    groups = {}
    for f in files[::stride]:
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        uid = str(ds.get("SeriesInstanceUID", "") or "")
        g = groups.setdefault(uid, {"n": 0, "name": "", "pid": "", "date": "",
                                    "iop": None})
        g["n"] += 1
        if g["iop"] is None:
            iop = ds.get("ImageOrientationPatient", None)
            if iop is not None:
                try:
                    g["iop"] = [float(x) for x in iop]
                except Exception:
                    pass
        if not g["name"]:
            pn = ds.get("PatientName", "")
            g["name"] = _fix_pn_encoding(str(pn or "").strip(),
                                         getattr(pn, "original_string", None))
            g["pid"] = str(ds.get("PatientID", "") or "").strip()
            g["date"] = str(ds.get("StudyDate", "") or "").strip()
    if not groups:
        return {}
    best = max(groups.values(), key=lambda g: g["n"])
    return {"patient_name": best["name"], "patient_id": best["pid"],
            "study_date": best["date"], "iop": best["iop"],
            "series_files": best["n"] * stride}


# 子进程里复用上面同一份实现（发布脚本跑在系统 Python 上时没有 pydicom）
_PROBE_CODE = (
    "import json, sys\n"
    "sys.path.insert(0, %r)\n"
    "try:\n"
    "    import lung3d_publish as m\n"
    "    out = m._probe_series(sys.argv[1])\n"
    "except Exception:\n"
    "    out = {}\n"
    "print(json.dumps(out, ensure_ascii=False))\n"
) % str(Path(__file__).resolve().parent)


def read_patient_info(sdir, py=None):
    """读 DICOM 的 PatientName / PatientID / 层方位（IOP）。

    当前解释器没装 pydicom 时（跑发布脚本用的是系统 Python，而 pydicom 装在
    Lung3D 的 .venv 里），退回到用 .venv 的解释器子进程跑同一段代码。
    """
    try:
        import pydicom  # noqa: F401
        return _probe_series(sdir)
    except ImportError:
        pass
    if not py:
        return {}
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run([str(py), "-c", _PROBE_CODE, str(sdir)],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=180, env=env)
        return json.loads((r.stdout or "").strip() or "{}")
    except Exception as e:
        log("读 DICOM 头失败：%s" % e)
        return {}


# --------------------------------------------------------------------------
# 1.5 读 DICOM 里的 CT 扫描参数（随发布一起存档）
# --------------------------------------------------------------------------
CT_PARAMS_FILENAME = "CT扫描参数.json"


def _pnum(v, nd=4):
    """DICOM 数值 → float（四舍五入到 nd 位），取不到返回 None。"""
    try:
        if v is None or str(v).strip() == "":
            return None
        return round(float(v), nd)
    except (TypeError, ValueError):
        return None


def _pstr(v):
    """DICOM 字段 → 字符串；多值（如 ConvolutionKernel）用空格拼起来。"""
    if v is None:
        return None
    if not isinstance(v, (str, bytes)) and hasattr(v, "__iter__"):
        s = " ".join(str(x).strip() for x in v if str(x).strip())
    else:
        s = str(v).strip()
    return s or None


def _pfloats(v, nd=4):
    """DICOM 数值或多值 → [float,...]；单值也当一项。取不到返回 None。"""
    if v is None:
        return None
    if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
        v = [v]
    try:
        return [round(float(x), nd) for x in v]
    except (TypeError, ValueError):
        return None


def _stat(vals, nd=3):
    """一组数值 → {min,max,mean}；全空返回 None。"""
    xs = [x for x in vals if x is not None]
    if not xs:
        return None
    return {"min": round(min(xs), nd), "max": round(max(xs), nd),
            "mean": round(sum(xs) / len(xs), nd)}


def _ct_params(sdir):
    """（需 pydicom）读整个序列的 DICOM 头，提取 CT 扫描参数。

    返回 dict（分组 patient/study/device/scan/dose/reconstruction/series），
    读不到返回 {}。只读头不读像素；管电流调制会让管电流/曝光量/CTDIvol
    逐层变化，这三个给 min/max/mean。序列取层数最多的那个（= 重建用的序列）。
    """
    import pydicom

    def isd(p):
        try:
            with open(str(p), "rb") as f:
                h = f.read(132)
            return len(h) >= 132 and h[128:132] == b"DICM"
        except OSError:
            return False

    d = Path(sdir)
    files = sorted(p for p in d.iterdir() if p.is_file() and isd(p))
    if not files:
        return {}
    groups = {}
    for f in files:
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        mod = str(ds.get("Modality", "") or "").strip().upper()
        if mod and mod != "CT":
            continue
        uid = str(ds.get("SeriesInstanceUID", "") or "")
        groups.setdefault(uid, []).append(ds)
    if not groups:
        return {}
    # 选序列规则与重建端 _pick_best_series_file 一致：层数最多 → 带层位置的优先 → UID 大者
    dsets = max(groups.items(),
                key=lambda kv: (len(kv[1]),
                                sum(1 for ds in kv[1]
                                    if ds.get("ImagePositionPatient") is not None),
                                kv[0]))[1]
    n = len(dsets)
    ref = dsets[0]

    def first(tag):
        for ds in dsets:
            v = ds.get(tag, None)
            if v is not None and str(v).strip() != "":
                return v
        return None

    def col(tag, nd=4):
        return [_pnum(ds.get(tag, None), nd) for ds in dsets]

    def sval(tag):
        return _pstr(first(tag))

    # 层位置 → 实际层间距（按层法向投影，轴位就是 z 差）
    iop = _pfloats(ref.get("ImageOrientationPatient", None))
    nrm = None
    if iop and len(iop) >= 6:
        r, c = iop[:3], iop[3:6]
        nrm = [r[1] * c[2] - r[2] * c[1], r[2] * c[0] - r[0] * c[2],
               r[0] * c[1] - r[1] * c[0]]
    proj = []
    for ds in dsets:
        ipp = ds.get("ImagePositionPatient", None)
        if ipp is None:
            continue
        try:
            p = [float(x) for x in ipp]
        except (TypeError, ValueError):
            continue
        if nrm:
            proj.append(sum(p[i] * nrm[i] for i in range(3)))
        else:
            proj.append(p[2])
    proj.sort()
    diffs = [round(proj[i + 1] - proj[i], 4) for i in range(len(proj) - 1)]
    diffs = [x for x in diffs if abs(x) > 1e-6]
    gap = None
    if diffs:
        srt = sorted(diffs)
        mid = len(srt) // 2
        gap = srt[mid] if len(srt) % 2 else round((srt[mid - 1] + srt[mid]) / 2, 4)

    # CTDIvol 体模类型（CodeMeaning，如 "32cm Body" / "16cm Head"）
    phantom = None
    seq = ref.get("CTDIPhantomTypeCodeSequence", None)
    if seq:
        try:
            phantom = _pstr(seq[0].get("CodeMeaning", ""))
        except Exception:
            phantom = None

    pn = ref.get("PatientName", "")
    return {
        "extracted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_dir": str(d),
        "patient": {
            "name": _fix_pn_encoding(str(pn or "").strip(),
                                     getattr(pn, "original_string", None)),
            "id": sval("PatientID"),
            "sex": sval("PatientSex"),
            "age": sval("PatientAge"),
            "birth_date": sval("PatientBirthDate"),
            "position": sval("PatientPosition"),
        },
        "study": {
            "study_date": sval("StudyDate"),
            "study_time": sval("StudyTime"),
            "series_date": sval("SeriesDate"),
            "series_time": sval("SeriesTime"),
            "acquisition_datetime": sval("AcquisitionDateTime"),
            "accession_number": sval("AccessionNumber"),
            "study_id": sval("StudyID"),
            "study_description": sval("StudyDescription"),
            "series_description": sval("SeriesDescription"),
            "protocol_name": sval("ProtocolName"),
            "body_part_examined": sval("BodyPartExamined"),
            "requested_procedure_description": sval("RequestedProcedureDescription"),
        },
        "device": {
            "manufacturer": sval("Manufacturer"),
            "model": sval("ManufacturerModelName"),
            "software_version": sval("SoftwareVersions"),
            "station_name": sval("StationName"),
            "institution": sval("InstitutionName"),
            "device_serial_number": sval("DeviceSerialNumber"),
        },
        "scan": {
            "kvp": _pnum(first("KVP")),
            "xray_tube_current_ma": _stat(col("XRayTubeCurrent")),
            "exposure_time_ms": _stat(col("ExposureTime")),
            "exposure_mas": _stat(col("Exposure")),
            "exposure_modulation": sval("ExposureModulationType"),
            "estimated_dose_saving_pct": _pnum(first("EstimatedDoseSaving")),
            "generator_power_kw": _pnum(first("GeneratorPower")),
            "focal_spots": _pstr(first("FocalSpots")),
            "filter_type": sval("FilterType"),
            "rotation_direction": sval("RotationDirection"),
            "gantry_tilt_deg": _pnum(first("GantryDetectorTilt")),
            "table_height_mm": _pnum(first("TableHeight")),
            "single_collimation_width_mm": _pnum(first("SingleCollimationWidth")),
            "total_collimation_width_mm": _pnum(first("TotalCollimationWidth")),
            "table_speed_mm_s": _pnum(first("TableSpeed")),
            "table_feed_per_rotation_mm": _pnum(first("TableFeedPerRotation")),
            "spiral_pitch_factor": _pnum(first("SpiralPitchFactor")),
            "data_collection_diameter_mm": _pnum(first("DataCollectionDiameter")),
            "distance_source_to_detector_mm": _pnum(first("DistanceSourceToDetector")),
            "distance_source_to_patient_mm": _pnum(first("DistanceSourceToPatient")),
        },
        "dose": {
            "ctdivol_mgy": _stat(col("CTDIvol")),
            "ctdi_phantom": phantom,
        },
        "reconstruction": {
            "slice_thickness_mm": _pnum(first("SliceThickness")),
            "spacing_between_slices_mm": _pnum(first("SpacingBetweenSlices")),
            "reconstruction_diameter_mm": _pnum(first("ReconstructionDiameter")),
            "convolution_kernel": _pstr(first("ConvolutionKernel")),
            "rows": int(first("Rows") or 0) or None,
            "columns": int(first("Columns") or 0) or None,
            "pixel_spacing_mm": _pfloats(first("PixelSpacing")),
            "image_orientation_patient": iop,
            "bits_allocated": int(first("BitsAllocated") or 0) or None,
            "bits_stored": int(first("BitsStored") or 0) or None,
            "rescale_intercept": _pnum(first("RescaleIntercept")),
            "rescale_slope": _pnum(first("RescaleSlope")),
            "window_center": _pfloats(first("WindowCenter")),
            "window_width": _pfloats(first("WindowWidth")),
            "image_type": _pstr(first("ImageType")),
            "photometric_interpretation": sval("PhotometricInterpretation"),
        },
        "series": {
            "n_slices": n,
            "series_instance_uid": sval("SeriesInstanceUID"),
            "study_instance_uid": sval("StudyInstanceUID"),
            "slice_spacing_actual_mm": gap,
            "slice_spacing_min_mm": round(min(diffs), 4) if diffs else None,
            "slice_spacing_max_mm": round(max(diffs), 4) if diffs else None,
            "slice_position_range_mm": ([round(proj[0], 2), round(proj[-1], 2)]
                                        if proj else None),
            "series_in_folder": [
                {"series_description": _pstr(g[0].get("SeriesDescription", "")),
                 "modality": _pstr(g[0].get("Modality", "")),
                 "n_slices": len(g)}
                for g in sorted(groups.values(), key=len, reverse=True)
            ],
        },
    }


# 子进程里复用上面同一份实现（发布脚本跑在系统 Python 上时没有 pydicom）
_CT_PARAMS_CODE = (
    "import json, sys\n"
    "sys.path.insert(0, %r)\n"
    "try:\n"
    "    import lung3d_publish as m\n"
    "    out = m._ct_params(sys.argv[1])\n"
    "except Exception:\n"
    "    out = {}\n"
    "print(json.dumps(out, ensure_ascii=False))\n"
) % str(Path(__file__).resolve().parent)


def read_ct_params(sdir, py=None):
    """读 CT 扫描参数；当前解释器没装 pydicom 时退回 .venv 解释器子进程。"""
    try:
        import pydicom  # noqa: F401
        return _ct_params(sdir)
    except ImportError:
        pass
    if not py:
        return {}
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run([str(py), "-c", _CT_PARAMS_CODE, str(sdir)],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=300, env=env)
        return json.loads((r.stdout or "").strip() or "{}")
    except Exception as e:
        log("读 CT 扫描参数失败：%s" % e)
        return {}


def _fmt_stat(st, fmt="%.1f"):
    """{min,max,mean} → '657' 或 '120~800'；空 → '?'。"""
    if not st:
        return "?"
    if st["min"] == st["max"]:
        return fmt % st["mean"]
    return "%s~%s" % (fmt % st["min"], fmt % st["max"])


def save_ct_params(sdir, arch, py=None):
    """把 DICOM 里的 CT 扫描参数写进归档目录（<arch>/CT扫描参数.json）。

    失败只告警，不影响发布（和 SDF 导出同一条原则）。
    """
    if not sdir:
        return None
    params = read_ct_params(sdir, py)
    if not params:
        log("未读到 CT 扫描参数（DICOM 头里没有或读取失败），跳过保存")
        return None
    out = Path(arch) / CT_PARAMS_FILENAME
    try:
        out.write_text(json.dumps(params, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    except OSError as e:
        log("保存 CT 扫描参数失败：%s" % e)
        return None
    sc = params.get("scan") or {}
    dos = params.get("dose") or {}
    rc = params.get("reconstruction") or {}
    se = params.get("series") or {}
    log("CT 扫描参数：%s" % out)
    log("  %s kV / %s mAs / 层厚 %s mm（实际层距 %s）/ 螺距 %s / CTDIvol %s mGy / 卷积核 %s"
        % (sc.get("kvp") or "?", _fmt_stat(sc.get("exposure_mas"), "%.1f"),
           rc.get("slice_thickness_mm") or "?",
           se.get("slice_spacing_actual_mm") or "?",
           sc.get("spiral_pitch_factor") or "?",
           _fmt_stat(dos.get("ctdivol_mgy"), "%.2f"),
           rc.get("convolution_kernel") or "?"))
    return out


# 层法向主轴 -> 方位。与 lung3d_reconstruct.series_plane 用同一套阈值，改一处要改两处。
AXIAL_MIN_NZ = 0.85
_PLANE_CN = {"axial": "轴位(横断面)", "sagittal": "矢状位", "coronal": "冠状位",
             "oblique": "斜位", "unknown": "无法判定"}


def plane_of_iop(iop):
    """由 ImageOrientationPatient 判方位，返回 (plane, normal|None)。

    层法向 = row_dir × col_dir：轴位沿 ±z，矢状位沿 ±x，冠状位沿 ±y。
    CT 机架倾斜(gantry tilt)到 30° 时 |n_z| 仍有 0.87，所以阈值取 0.85 ——
    正常轴位不会被误杀，矢状/冠状位（|n_z|≈0）也不会漏过。
    """
    if not iop or len(iop) < 6:
        return "unknown", None
    try:
        r = [float(x) for x in iop[:3]]
        c = [float(x) for x in iop[3:6]]
    except Exception:
        return "unknown", None
    n = [r[1] * c[2] - r[2] * c[1],
         r[2] * c[0] - r[0] * c[2],
         r[0] * c[1] - r[1] * c[0]]
    ln = (n[0] ** 2 + n[1] ** 2 + n[2] ** 2) ** 0.5
    if not (ln > 1e-6):
        return "unknown", None
    n = [x / ln for x in n]
    if abs(n[2]) >= AXIAL_MIN_NZ:
        return "axial", n
    ax = max(range(3), key=lambda i: abs(n[i]))
    if abs(n[ax]) < 0.94:          # 落在两轴之间 -> 斜位，别硬套矢状/冠状
        return "oblique", n
    return ("sagittal", "coronal", "axial")[ax], n


def masked_name(info, fallback):
    """脱敏显示名：姓 + * + 检查号后 4 位（例：王**5904）。"""
    name = (info.get("patient_name") or fallback or "").strip()
    pid = re.sub(r"\D", "", info.get("patient_id") or "")
    surname = name[0] if name else "某"
    tail = pid[-4:] if len(pid) >= 4 else ""
    return "%s**%s" % (surname, tail)


# --------------------------------------------------------------------------
# 2. 跑重建
# --------------------------------------------------------------------------
def run_reconstruct(py, lung3d_dir, dicom_dir, out_root, variant=None, extra=None,
                    refine=True, lobes=True, segments=True):
    """调 lung3d_reconstruct.py，带 --upload-pack 直接产出小程序上传包。

    默认打开的后处理（都是手机上看着更好的那版）：
      --vessel-refine  血管骨架细径化：按肺门距离分级剪枝，并把分支重建成
                       等半径管状，比原始掩膜的膨胀感更接近圆柱
      --lobes --lobes-fast  五个肺叶（3mm 模型，权重已随安装包缓存，不联网）
      --segments       18 个肺段。2026-10-26 起网页端只输出
                       「动脉 / 静脉 / 气管 / 结节 / 肺段」，肺叶只当模型输入、
                       不进上传包。肺段在本地网格化后随包上传。

    日志写文件而不是管道：TotalSegmentator 会派生孙进程占住 stdout，
    用管道读会永远等不到 EOF（实测踩过，任务永远停在"重建中"）。
    """
    script = Path(lung3d_dir) / "lung3d_reconstruct.py"
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    log_f = out_root / ("reconstruct_%s.log" % time.strftime("%H%M%S"))

    cmd = [str(py), str(script), "--input", str(dicom_dir),
           "--output", str(out_root), "--upload-pack"]
    if refine:
        cmd.append("--vessel-refine")
    if lobes:
        cmd += ["--lobes", "--lobes-fast"]
    if segments and lobes:
        # 肺段模型的 9 通道输入里含 6 类肺叶 one-hot，没肺叶就跑不了
        cmd.append("--segments")
    if extra:
        cmd += list(extra)
    log("起重建进程：%s" % " ".join(cmd[-6:]))

    with open(str(log_f), "wb") as fh:
        proc = subprocess.Popen(cmd, cwd=str(lung3d_dir), stdout=fh,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8"))

        # 心跳：每 10 秒报告一次日志尾部，让人知道没死
        t0 = time.time()
        while True:
            code = proc.poll()
            if code is not None:
                break
            time.sleep(10)
            try:
                tail = log_f.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                last = tail[-1][:110] if tail else "(等待输出)"
            except OSError:
                last = "(日志暂不可读)"
            log("  ... %3ds  %s" % (int(time.time() - t0), last))
    if code != 0:
        log("重建退出码 %s，日志尾部：" % code)
        try:
            for line in log_f.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]:
                log("    " + line)
        except OSError:
            pass
    return code, out_root


def newest_case_dir(out_root):
    cands = [d for d in Path(out_root).iterdir() if d.is_dir() and d.name.startswith("case_")]
    if not cands:
        return None
    return max(cands, key=lambda d: d.stat().st_mtime)


def find_pack(case_dir, prefer=None):
    """找 upload/lung3d_upload_<variant>.zip。prefer 指定 original / refined。"""
    updir = Path(case_dir) / "upload"
    if not updir.is_dir():
        return None
    zips = sorted(updir.glob("lung3d_upload_*.zip"))
    if not zips:
        return None
    if prefer:
        for z in zips:
            if prefer in z.name:
                return z
    for z in zips:
        if "original" in z.name:
            return z
    return zips[0]


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# 2.5 写操作凭据
# --------------------------------------------------------------------------
# 2026-11-13 起服务端写接口要求 X-API-Token / Authorization: Bearer，
# 没带或值不匹配都回 401「写操作凭据无效」。凭据按
# 参数 > 环境变量 > ~/.lung3d/upload_token 的顺序取。
TOKEN_ENV = "LUNG3D_WRITE_TOKEN"
TOKEN_FILE = Path.home() / ".lung3d" / "upload_token"


def resolve_write_token(explicit=""):
    """取写接口凭据；拿不到返回空串（由调用方报清楚，不硬传空值去试）。"""
    for v in (explicit, os.environ.get(TOKEN_ENV)):
        v = (v or "").strip()
        if v:
            return v
    try:
        if TOKEN_FILE.is_file():
            return TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def token_fingerprint(tok):
    """只暴露指纹：能核对「本机凭据与服务器是不是同一份」又不打印明文。"""
    import hashlib
    return hashlib.sha256((tok or "").encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------
# 3. 上传（纯标准库 multipart，不引入 requests 依赖）
# --------------------------------------------------------------------------
def _build_multipart(zip_path, fields):
    """拼 multipart body。返回 (data, boundary)。重试时复用同一份，不再读盘。"""
    boundary = "----lung3d" + uuid.uuid4().hex
    body = io.BytesIO()
    for k, v in fields.items():
        body.write(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n" %
                    (boundary, k)).encode("utf-8"))
        body.write(str(v).encode("utf-8"))
        body.write(b"\r\n")
    fname = Path(zip_path).name
    body.write(("--%s\r\nContent-Disposition: form-data; name=\"files\"; filename=\"%s\"\r\n"
                "Content-Type: application/zip\r\n\r\n" % (boundary, fname)).encode("utf-8"))
    with open(str(zip_path), "rb") as f:
        body.write(f.read())
    body.write(b"\r\n")
    body.write(("--%s--\r\n" % boundary).encode("utf-8"))
    return body.getvalue(), boundary


def _post_once(url, data, boundary, timeout, token):
    """一次完整的 POST（连接 + 分块发送 + 读响应）。

    用 http.client 而不是 urlopen 的两个理由：
      1. 分块发，能记住「已经发出多少」，心跳才有内容可报；
      2. send() 卡住时心跳线程仍能打日志 —— 这正是要诊断的场景
         （2026-12-01 那次卡满 180 秒，日志里只有一个「上传中 ...」）。
    失败原样抛出，由 http_post_file 决定要不要重试。
    """
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https":
        raise urllib.error.URLError("上传只支持 https：%s" % url)
    conn = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=timeout,
                                       context=ssl.create_default_context())
    total = len(data)
    sent = [0]
    t0 = time.time()
    stop = threading.Event()

    def _beat():
        # 首拍 3 秒：正常上传只要 9 秒左右，等满 10 秒就永远看不到进度；
        # 之后每 10 秒一拍，卡住时能看出「停在多少 MB、已多久」。
        first = True
        while not stop.wait(3 if first else 10):
            first = False
            log("  ... 已传 %.2f / %.2f MB（%.0fs）"
                % (sent[0] / 1048576.0, total / 1048576.0, time.time() - t0))

    hb = threading.Thread(target=_beat, name="upload-heartbeat", daemon=True)
    hb.start()
    try:
        path = u.path or "/"
        if u.query:
            path += "?" + u.query
        conn.putrequest("POST", path)
        conn.putheader("Content-Type", "multipart/form-data; boundary=" + boundary)
        conn.putheader("Content-Length", str(total))
        if token:
            conn.putheader("X-API-Token", token)
        conn.endheaders()

        chunk = 64 * 1024
        while sent[0] < total:
            n = min(chunk, total - sent[0])
            conn.send(data[sent[0]:sent[0] + n])
            sent[0] += n

        resp = conn.getresponse()
        raw = resp.read()
        if resp.status >= 400:
            raise urllib.error.HTTPError(url, resp.status, resp.reason,
                                         resp.headers, io.BytesIO(raw))
        return json.loads(raw.decode("utf-8"))
    finally:
        stop.set()
        try:
            conn.close()
        except Exception:
            pass


def http_post_file(url, zip_path, fields, timeout=180, token="", retries=3):
    """上传 zip。连接级失败（超时/断链/DNS）自动重试，4xx 不重试、5xx 重试。

    为什么重试是必须的：移动网络下 NAT 会话中途失效后，旧 socket 会变成黑洞
    —— TCP 重传永远等不到回应，只能干等到 timeout。重建连接才走得通
    （2026-12-01 09:36 实测：服务器一条 POST 记录都没收到，同一包 4 分钟后 9 秒传完）。
    """
    data, boundary = _build_multipart(zip_path, fields)
    size_mb = len(data) / 1048576.0
    reason = ""
    for attempt in range(1, retries + 1):
        try:
            if attempt == 1:
                log("上传 %.2f MB → %s" % (size_mb, url))
            else:
                log("第 %d/%d 次尝试上传 %.2f MB ..." % (attempt, retries, size_mb))
            return _post_once(url, data, boundary, timeout, token)
        except urllib.error.HTTPError as e:
            # 4xx 是请求本身不对（凭据、参数），重试只会重复挨骂；5xx 值得再试
            if e.code < 500 or attempt >= retries:
                log("上传失败 HTTP %s（不再重试）" % e.code)
                raise
            reason = "HTTP %s" % e.code
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            # OSError 覆盖 socket.timeout / ConnectionReset / 各种 WinError
            if attempt >= retries:
                log("上传失败，已重试 %d 次：%s" % (retries, e))
                raise
            reason = "%s: %s" % (type(e).__name__, getattr(e, "reason", e) or e)
        delay = (2, 5, 10)[min(attempt - 1, 2)]
        log("  ✗ %s" % reason)
        log("  %d 秒后重试（%d/%d）..." % (delay, attempt, retries))
        time.sleep(delay)
    raise urllib.error.URLError("上传重试 %d 次仍失败：%s" % (retries, reason))


def case_expire_days(base, fallback=30):
    """问后端实际保留多少天（/api/health 的 storage.expire_days）。

    别在这写死天数：服务器改 CASE_EXPIRE_DAYS 后这里的文案会跟着对不上。
    """
    try:
        # http_get_json 返回 (status, dict)；原来直接把元组当 dict 用，
        # .get("storage") 永远拿不到东西，于是这里恒定退回 fallback。
        _code, h = http_get_json(base.rstrip("/") + "/api/health", timeout=10)
        n = int(((h or {}).get("storage") or {}).get("expire_days") or 0)
        if n > 0:
            return n
    except Exception:
        pass
    return fallback


def http_get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def poll_case(base, case_id, timeout=420, interval=3):
    """后端是异步的：POST 只回 processing，report.json 出现才算好。"""
    url = "%s/api/case/%s" % (base, case_id)
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            code, info = http_get_json(url)
            if code == 200:
                return info
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read().decode("utf-8"))
            except Exception:
                err = {}
            if e.code == 400:  # error.txt 已写：后端处理失败
                raise RuntimeError("后端处理失败：%s" % err.get("error", "未知原因"))
            if e.code != 404:
                raise
        except Exception:
            pass
        time.sleep(interval)
        log("  ... 后端处理中 %ds" % int(time.time() - t0))
    raise TimeoutError("等待后端超过 %ds 仍未出结果" % timeout)


def fetch_wxacode(base, case_id, out_png, env_version="release"):
    url = "%s/api/wxacode?case=%s&env_version=%s" % (
        base, urllib.parse.quote(case_id), env_version)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
            mode = r.headers.get("X-Wxacode-Mode", "?")
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read().decode("utf-8"))
        except Exception:
            err = {"error": "HTTP %s" % e.code}
        return None, err
    if data[:1] == b"{":
        try:
            return None, json.loads(data.decode("utf-8"))
        except Exception:
            return None, {"error": "无法解析返回"}
    Path(out_png).write_bytes(data)
    return mode, None


def fetch_qrcode(base, case_id, out_png, web_base=None):
    """生成"网页版深链"的普通二维码（PNG）。

    扫码 → 微信内置浏览器打开 <web_base>/?case=<case_id> → H5(three.js) 直接渲染三维。
    与小程序码的区别：不需要微信审核发布、不依赖 appid/secret，任何手机浏览器都能开。

    坑：后端 `/api/qrcode` 的 base 默认是 http://localhost:8000，
    不显式传就会生成一个"扫了指向手机自己"的死码，所以这里必须传线上域名。
    """
    wb = (web_base or base).rstrip("/")
    url = "%s/api/qrcode?case=%s&base=%s" % (
        base, urllib.parse.quote(case_id), urllib.parse.quote(wb, safe=""))
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        try:
            err = json.loads(e.read().decode("utf-8"))
        except Exception:
            err = {"error": "HTTP %s" % e.code}
        return None, err
    if data[:1] == b"{":
        try:
            return None, json.loads(data.decode("utf-8"))
        except Exception:
            return None, {"error": "无法解析返回"}
    if not data.startswith(b"\x89PNG"):
        return None, {"error": "返回的不是 PNG（%d 字节）" % len(data)}
    Path(out_png).write_bytes(data)
    return wb + "/?case=" + urllib.parse.quote(case_id), None


# --------------------------------------------------------------------------
# 二维码图片加患者姓名（防止多张码混在一起发错）
# --------------------------------------------------------------------------
FONT_CANDIDATES = ("msyhbd.ttc", "msyh.ttc", "simhei.ttf", "simsun.ttc")


def _font_dirs():
    """各平台可能存放字体的目录。"""
    if _IS_WINDOWS:
        return [Path(os.environ.get("WINDIR") or r"C:\Windows") / "Fonts"]
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts"), Path("/Library/Fonts"),
                Path.home() / "Library" / "Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
            Path.home() / ".local" / "share" / "fonts", Path.home() / ".fonts"]


def _cjk_font_candidates():
    """按优先级产出可用于中文渲染的字体文件路径。

    Linux 的字体通常散在多级子目录里（如 /usr/share/fonts/truetype/noto/），
    所以先按文件名直查，再递归兜底。
    """
    names = list(FONT_CANDIDATES) + [
        "NotoSansCJK-Regular.ttc", "NotoSansCJKsc-Regular.otf",
        "NotoSansCJK-Medium.ttc", "wqy-zenhei.ttc", "wqy-microhei.ttc",
        "SourceHanSansSC-Regular.otf",
    ]
    dirs = [d for d in _font_dirs() if d.is_dir()]
    for d in dirs:
        for n in names:
            p = d / n
            if p.is_file():
                yield p
    wanted = set(names)
    for d in dirs:
        try:
            for p in d.rglob("*"):
                if p.name in wanted and p.is_file():
                    yield p
        except Exception:
            continue


def _qr_font(size):
    """取一个能显示中文的字体；找不到返回 None（由调用方回退）。"""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for p in _cjk_font_candidates():
        try:
            return ImageFont.truetype(str(p), size)
        except Exception:
            continue
    return None


def stamp_qr_name(png_path, text):
    """在二维码图片下方加一条白边，居中写患者姓名，就地覆盖原文件。

    二维码本体一个像素都不动（动了就扫不出来），只往下接一条白栏。
    任何一步失败都只记一行日志、返回 False —— 二维码本身仍然可用，
    绝不能因为加字失败把已经上传好的病例流程搞挂。
    """
    text = (text or "").strip()
    if not text:
        return False
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        log("  (二维码未加姓名：当前 Python 没有 Pillow)")
        return False
    try:
        src = Image.open(str(png_path))
    except Exception as e:
        log("  (二维码未加姓名：打不开图片 %s)" % e)
        return False
    try:
        im = src.convert("RGB")
        W, H = im.size
        # 二维码本体是正方形；H 明显大于 W 说明这条姓名栏是之前加过的，
        # 先裁回正方形再重画，避免重复调用把白栏越积越高
        if H > W + 8:
            im = im.crop((0, 0, W, W))
            H = W
        # 白栏高度按二维码宽度走，二维码多大字就配多大
        bar = max(56, int(round(W * 0.17)))
        canvas = Image.new("RGB", (W, H + bar), (255, 255, 255))
        canvas.paste(im, (0, 0))
        draw = ImageDraw.Draw(canvas)

        size = int(bar * 0.60)
        font = None
        while size >= 12:
            f = _qr_font(size)
            if f is None:
                break
            try:
                w = draw.textlength(text, font=f)
            except Exception:
                w = len(text) * size
            if w <= W * 0.90:
                font = f
                break
            size -= 2
        if font is None:
            font = _qr_font(16) or None
        if font is None:
            log("  (二维码未加姓名：系统里没找到微软雅黑/黑体/宋体)")
            return False

        try:
            box = draw.textbbox((0, 0), text, font=font)
        except Exception:
            box = (0, 0, int(draw.textlength(text, font=font)), size)
        tw, th = box[2] - box[0], box[3] - box[1]
        draw.text(((W - tw) / 2.0 - box[0], H + (bar - th) / 2.0 - box[1]),
                  text, fill=(0, 0, 0), font=font)
        canvas.save(str(png_path), format="PNG")
        return True
    except Exception as e:
        log("  (二维码加姓名失败，忽略: %s)" % e)
        return False


def stamp_archive_qr(work):
    """把 archive 下历史二维码逐个补上患者姓名（按各自的发布记录.json）。

    历史码是加姓名功能之前出的，医生手里可能已经打印；这里只重画本地
    PNG 副本，不影响服务器上的病例，也不改 case_id。
    """
    arch_root = Path(work) / "archive"
    if not arch_root.is_dir():
        log("没有 archive 目录：%s" % arch_root)
        return 0
    n_ok = 0
    for rec_path in sorted(arch_root.glob("*/发布记录.json")):
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
        except Exception as e:
            log("跳过 %s（记录读取失败: %s）" % (rec_path.parent.name, e))
            continue
        name = (rec.get("name") or rec_path.parent.name).strip()
        png = rec.get("qr")
        if not png:
            log("跳过 %s（记录里没有二维码）" % rec_path.parent.name)
            continue
        p = Path(png)
        if not p.exists():
            log("跳过 %s（二维码文件不在：%s）" % (rec_path.parent.name, p))
            continue
        if stamp_qr_name(p, name):
            # 文件名带上姓名，归档里一眼能认出是谁的码
            # （比较时把空格/全角空格都去掉，否则「Patient A」会被判成不含姓名而重复追加）
            def _norm(s):
                return (s or "").replace(" ", "").replace("\u3000", "")
            stem = p.name[:-4]
            if _norm(name) not in _norm(stem):
                newp = p.with_name("%s_%s.png" % (stem, safe_name(name)))
                try:
                    if newp.exists():
                        newp.unlink()
                    p.rename(newp)
                    rec["qr"] = str(newp)
                    rec_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
                    p = newp
                except OSError as e:
                    log("  改名失败（保留原文件名）: %s" % e)
            log("已加姓名：%s -> %s" % (name, p.name))
            n_ok += 1
        else:
            log("未处理：%s" % p.name)
    return n_ok


# --------------------------------------------------------------------------
# 4.5 导出网页实际渲染的几何（implicit.bin 的 SDF 等值面 → STL/OBJ）
# --------------------------------------------------------------------------
EXPORT_DIRNAME = "三维模型_SDF等值面"


def export_tool_path(lung3d_dir):
    """找 lung3d_export_implicit.py：先看安装目录，再看本脚本所在仓库。

    仓库里这个脚本跟 publish/ 同级（<repo>/lung3d_export_implicit.py）；
    装到用户目录的发行版则放在 Lung3D 安装目录下。两处都找，省得换机器就失灵。
    """
    for p in (Path(lung3d_dir) / "lung3d_export_implicit.py",
              Path(__file__).resolve().parent.parent / "lung3d_export_implicit.py"):
        if p.is_file():
            return p
    return None


def export_implicit(lung3d_dir, case_dir, arch, formats="stl,obj",
                    fast=False, timeout=600):
    """把 implicit.bin 里的等值面导一份到归档目录，供 3D Slicer 打开。

    为什么要单独导一份：网页端肺动脉/肺静脉/气管不是读 mesh/ 下的 GLB，而是读
    implicit.bin（中心线胶囊并集 → SDF → smooth-min 融合 → marching cubes →
    减面 → uint16 量化）。末梢更细、分叉更圆，跟同一病例的 mesh/*.stl 不是一条
    管线，体积能差一倍。要拿「网页上看到的那个形状」去跟分割比，只能用这份。

    产物（默认 LPS，Slicer 直接叠 CT）：
        <arch>/三维模型_SDF等值面/meshes/<key>.stl|.obj
        <arch>/三维模型_SDF等值面/masks/<key>.nii.gz   （有 combined.nii.gz 时）
        <arch>/三维模型_SDF等值面/manifest.json        顶点/三角/体积/包围盒/对比

    实测耗时（512×512×345 病例）：只出网格 7s，带掩膜 62s，掩膜+对比 114s。
    所以 fast=True 就把掩膜和对比全省掉 —— 光栅化 + 全卷 EDT 是那 55 秒的来源，
    而医生要的是 STL 本身。

    失败只记警告：二维码和上传都已经成功了，附带产物不该把整个发布判失败。
    """
    tool = export_tool_path(lung3d_dir)
    if tool is None:
        log("跳过 SDF 等值面导出：没找到 lung3d_export_implicit.py"
            "（既不在 %s，也不在仓库根目录）" % lung3d_dir)
        log("  （把仓库里的这个脚本放到 Lung3D 安装目录即可，下次发布会自动带上）")
        return None
    py = venv_python(lung3d_dir) or Path(sys.executable)
    out = Path(arch) / EXPORT_DIRNAME
    cmd = [str(py), str(tool), str(case_dir), "-o", str(out),
           "--formats", formats]
    if fast:
        cmd += ["--no-mask"]
    elif (Path(case_dir) / "seg_totalseg").is_dir():
        cmd += ["--compare", "seg_totalseg"]

    log("")
    log("导出 SDF 等值面模型（网页端真正渲染的那套三角形）%s ..."
        % ("[快速档：只出 STL/OBJ]" if fast else "，约 1~2 分钟"))
    t0 = time.time()
    try:
        # PYTHONIOENCODING 是硬保险：导出脚本里的「cm³」在 GBK 控制台下会抛
        # UnicodeEncodeError（2026-12-10 连挂三例），就算脚本自己没改也能压住。
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", bufsize=1,
                             env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    except OSError as e:
        log("导出启动失败：%s" % e)
        return None

    # 不放任它闷头跑：输出逐行转进日志，控制台看到进度就不会以为又卡住了。
    # 超时由定时器兜底（子进程不吭声时也能收掉）。
    killer = threading.Timer(timeout, p.kill)
    killer.daemon = True
    killer.start()
    try:
        for ln in p.stdout:
            ln = ln.rstrip()
            if ln:
                log("  " + ln)
        code = p.wait()
    except Exception as e:                       # 读管道被中断之类
        p.kill()
        log("导出中断：%s" % e)
        return None
    finally:
        killer.cancel()
        if p.poll() is None:
            p.kill()

    if code != 0 or not (out / "manifest.json").exists():
        log("导出失败（退出码 %s，耗时 %.1fs），不影响本次发布。"
            "可事后手工补：%s" % (code, time.time() - t0, " ".join(cmd)))
        return None

    try:
        man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        man = {"structures": []}
    log("已导出到：%s（%.1fs）" % (out, time.time() - t0))
    for st in man.get("structures") or []:
        log("  · %-8s %6.2f cm³  %s 三角" % (
            st.get("name") or st.get("key"), st.get("volume_cm3") or 0,
            st.get("n_tris")))
    n_mask = len(list((out / "masks").glob("*.nii.gz")))
    log("  坐标：STL/OBJ 是 LPS（Slicer 模型约定%s）"
        % ("；masks 是 RAS（NIfTI 标准）" if n_mask else "；本次没带掩膜"))
    return out


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="重建 → 按患者姓名归档 → 自动上传小程序")
    ap.add_argument("--dicom", help="DICOM 病例目录（会先跑重建）")
    ap.add_argument("--case", help="已完成的重建病例目录（含 upload/*.zip）")
    ap.add_argument("--base", default=os.environ.get("LUNG3D_API",
                    "https://your-domain.example.com"),
                    help="后端地址（默认 https://your-domain.example.com，用域名不要用裸 IP："
                         "裸 IP 会被 nginx 301 到 https 且证书 CN 不匹配导致校验失败）")
    ap.add_argument("--token", default="",
                    help="写接口管理凭据（也可用环境变量 %s 或 %s）"
                         % (TOKEN_ENV, TOKEN_FILE))
    ap.add_argument("--name", default="real",
                    help="显示名：real=DICOM 里的 PatientName(默认) / folder=用目录名 "
                         "/ mask=脱敏（姓+检查号后4位）/ 或直接给字符串")
    ap.add_argument("--variant", default="refined",
                    help="上传哪一版：refined（默认，骨架细径化后）/ original（原始血管）")
    ap.add_argument("--no-refine", action="store_true",
                    help="重建时不做血管骨架细径化（原始掩膜，血管偏粗、末梢更多）")
    ap.add_argument("--no-lobes", action="store_true",
                    help="重建时不做五个肺叶分割（网页端就不出肺叶结构条）")
    ap.add_argument("--work", default=str(DEFAULT_WORK), help="工作根目录")
    ap.add_argument("--lung3d", default=str(DEFAULT_LUNG3D), help="Lung3D 安装目录")
    ap.add_argument("--qr", default="url", choices=("url", "wxacode", "both", "none"),
                    help="取哪种码：url=网页版普通二维码(默认，微信扫即可开三维) / "
                         "wxacode=小程序码(需 appid+secret，且云端需新版镜像) / both / none")
    ap.add_argument("--web-base", default="",
                    help="二维码里指向的网页地址，默认同 --base（云端网页版与 API 同域）")
    ap.add_argument("--no-qr", action="store_true", help="等价于 --qr none")
    ap.add_argument("--stamp-archive-qr", action="store_true",
                    help="只给 archive 里已有的二维码补上患者姓名，不重建也不上传")
    ap.add_argument("--dry-run", action="store_true", help="只到打包为止，不上传")
    ap.add_argument("--no-export", action="store_true",
                    help="上传成功后不导出 SDF 等值面模型（默认导出到归档目录）")
    ap.add_argument("--export-fast", action="store_true",
                    help="导出只出 STL/OBJ（约 7 秒）；默认连掩膜和 Dice 对比一起做"
                         "（约 1~2 分钟，掩膜光栅化 + 全卷 EDT 是大头）")
    ap.add_argument("--allow-nonaxial", action="store_true",
                    help="允许矢状位/冠状位重建序列进入重建（默认拒绝：本流程按轴位写死，"
                         "非轴位能跑完但几何不可信）")
    ap.add_argument("--timeout", type=int, default=420, help="等后端处理出结果的秒数")
    a = ap.parse_args()

    if a.stamp_archive_qr:
        n = stamp_archive_qr(a.work)
        log("完成：%d 张历史二维码已补患者姓名" % n)
        if not a.dicom and not a.case:
            return 0

    if not a.dicom and not a.case:
        ap.error("需要 --dicom 或 --case 其中之一")

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    log_path = set_log_file(work / "logs"
                            / ("publish_%s.log" % time.strftime("%Y%m%d_%H%M%S")))
    log("日志文件：%s" % log_path)
    log("提示：别在这个窗口里点鼠标/拖选文字 —— Windows 会冻结输出、把进度卡住；"
        "万一不小心点了，按一下 Esc 就恢复。")
    base = a.base.rstrip("/")
    write_token = resolve_write_token(a.token)
    log("写操作凭据：%s" % (("已加载 sha256:%s" % token_fingerprint(write_token))
                          if write_token else "未配置（上传会被拒 401）"))

    # ---------- 准备病例目录 ----------
    if a.case:
        case_dir = Path(a.case)
        if not case_dir.is_dir():
            sys.exit("病例目录不存在: %s" % case_dir)
        info = {}
        src_note = "已有病例"
        # --case 没有 DICOM 目录：试 report.json 里记的原始输入路径，还在就顺手补存扫描参数
        sdir, py = None, venv_python(a.lung3d)
        try:
            _rep = case_dir / "report.json"
            if _rep.is_file():
                _inp = json.loads(_rep.read_text(encoding="utf-8")).get("input", "")
                if _inp and Path(_inp).is_dir():
                    _sd, _n = series_dir(_inp)
                    if _sd and _n >= 10:
                        sdir = _sd
        except Exception:
            sdir = None
        if a.name == "real":
            log("注意：--case 模式读不到 DICOM 头，--name real 只能退回用目录名当显示名；"
                "补传已有病例请用 --name \"患者姓名\" 显式指定，避免挂到别人名下")
    else:
        sdir, n = series_dir(a.dicom)
        if not sdir or n < 10:
            sys.exit("在 %s 下没找到 DICOM 切片（按 DICM 魔数判定，共 %d 个）" % (a.dicom, n))
        py = venv_python(a.lung3d)
        if not py:
            sys.exit("找不到 %s 下的虚拟环境 Python（.venv/Scripts/python.exe 或 .venv/bin/python）" % a.lung3d)

        info = read_patient_info(sdir, py)
        log("序列：%s（%d 层）" % (sdir, n))
        if info:
            log("DICOM 患者：%s / 检查号 %s / %s" % (
                info.get("patient_name") or "?", info.get("patient_id") or "?",
                info.get("study_date") or "?"))
        else:
            log("DICOM 患者：未读到（将用目录名代替）")

        # ---------- 方位闸门：矢状位/冠状位重建序列直接拒绝 ----------
        plane, nrm = plane_of_iop(info.get("iop"))
        log("序列方位：%s%s" % (
            _PLANE_CN.get(plane, plane),
            "" if nrm is None else "（层法向 %.2f,%.2f,%.2f，|n_z|=%.2f）"
            % (nrm[0], nrm[1], nrm[2], abs(nrm[2]))))
        if plane not in ("axial", "unknown"):
            if a.allow_nonaxial:
                log("⚠ 非轴位序列，因 --allow-nonaxial 放行 —— 几何（结节位置/体积/"
                    "三维朝向）可能不可信")
            else:
                # 走 log() 而不是 sys.exit(msg)：stderr 与日志线程的 stdout 会交错，
                # 提示顺序颠倒；统一走日志通道，再非 0 退出。
                log(
                    "拒绝重建：这批 DICOM 是【%s】重建序列，不是轴位(横断面)薄层。\n"
                    "  依据：ImageOrientationPatient 算出的层法向为 (%.3f, %.3f, %.3f)，"
                    "轴位应接近 (0,0,±1)。\n"
                    "\n"
                    "  本流程的肺叶/肺段/血管分割、结节直径与体积、网页端三维摆位，都建立在\n"
                    "  「层栈方向 = 头足方向、层间距 = 层厚」这个前提上。%s的层栈方向是\n"
                    "  左右/前后，能跑完但几何不可信。\n"
                    "\n"
                    "  请改用 PACS 里原始的轴位薄层序列重新导出（Series Description 多为\n"
                    "  Axial / 横断面，层数数百，ImageOrientationPatient ≈ 1\\0\\0\\0\\1\\0）。\n"
                    "  确实要用非轴位数据加 --allow-nonaxial（后果自负）。"
                    % (_PLANE_CN.get(plane, plane),
                       nrm[0] if nrm else 0, nrm[1] if nrm else 0,
                       nrm[2] if nrm else 0, _PLANE_CN.get(plane, plane)))
                sys.exit(1)
        elif plane == "unknown":
            log("⚠ 读不到 ImageOrientationPatient，无法判定方位；重建端会再判一次")

        out_root = work / ("out_" + time.strftime("%Y%m%d_%H%M%S"))
        code, out_root = run_reconstruct(py, a.lung3d, Path(a.dicom), out_root,
                                         refine=not a.no_refine,
                                         lobes=not a.no_lobes,
                                         extra=(["--allow-nonaxial"]
                                                if a.allow_nonaxial else None))
        case_dir = newest_case_dir(out_root)
        if case_dir is None:
            sys.exit("重建没有产出病例目录，看日志：%s" % out_root)
        if code != 0:
            # 退出码非 0 且连上传包都没生出来 = 在「出包」之前就失败了
            # （典型：序列方位被拒、DICOM 读不出体数据、分割异常）。
            # 以前这里只警告一句就往下走，最后报「没找到上传包」，很容易误导。
            if find_pack(case_dir) is None:
                sys.exit("重建失败（退出码 %s），没有生成上传包。原因见上面的日志尾部，"
                         "或 %s" % (code, case_dir.parent))
            log("警告：重建退出码非 0，但已产出病例目录，继续尝试打包")
        src_note = "本次重建"

    # ---------- 决定显示名 ----------
    src_name = (info.get("patient_name") or "").strip()
    folder_name = Path(a.dicom or case_dir).name
    if a.name == "real":
        display = src_name or folder_name
        policy = "DICOM 姓名"
    elif a.name == "folder":
        display = folder_name
        policy = "目录名"
    elif a.name == "mask":
        display = masked_name(info, folder_name)
        policy = "脱敏"
    else:
        display = a.name.strip()
        policy = "自定义"
    if a.name == "real" and src_name and folder_name and src_name != folder_name:
        log("提示：DICOM 里是「%s」，目录名是「%s」。DICOM 常存拼音，"
            "要汉字名用 --name folder 或 --name XX" % (src_name, folder_name))
    if not src_name and a.name in ("real", "mask") and a.dicom:
        log("注意：没能从 DICOM 头读到 PatientName，退回用目录名「%s」" % folder_name)
    # 显示名可以带 *（云端只当字符串用），文件名的字符集另算
    display = display.strip() or "未命名病例"
    stem = safe_name(display)

    # ---------- 归档：combined.nii.gz → <患者姓名>.nii.gz ----------
    arch = work / "archive" / stem
    arch.mkdir(parents=True, exist_ok=True)
    archived = []
    full = case_dir / "combined.nii.gz"
    if full.exists():
        tgt = arch / (stem + ".nii.gz")
        shutil.copy2(str(full), str(tgt))
        archived.append(tgt)
    rep = case_dir / "report.json"
    if rep.exists():
        tgt = arch / (stem + ".report.json")
        shutil.copy2(str(rep), str(tgt))
        archived.append(tgt)

    # ---------- 归档附带：DICOM 里的 CT 扫描参数 ----------
    ct_path = save_ct_params(sdir, arch, py) if sdir else None
    if ct_path:
        archived.append(ct_path)

    # ---------- 上传包 ----------
    pack = find_pack(case_dir, a.variant)
    if pack is None:
        sys.exit("没找到上传包：%s\\upload\\lung3d_upload_*.zip\n"
                 "重建时要带 --upload-pack；已有病例请重跑一次重建。" % case_dir)
    with zipfile.ZipFile(str(pack)) as z:
        inner = z.namelist()
    log("上传包：%s（%s）内含 %s" % (pack.name, human(pack.stat().st_size), ", ".join(inner)))
    if "combined.nii.gz" not in inner:
        sys.exit("上传包里没有 combined.nii.gz，后端无法按标签拆分，终止")

    # ---------- 发布 ----------
    log("")
    log("病例：%s" % case_dir.name)
    log("归档：%s" % arch)
    for p in archived:
        log("  - %s  %s" % (p.name, human(p.stat().st_size)))
    log("显示名：%s（%s）" % (display, policy))
    log("目标：%s" % base)

    if a.dry_run:
        log("")
        log("--dry-run：到此为止，未上传。")
        return 0

    log("")
    log("上传中 ...")
    t0 = time.time()
    try:
        res = http_post_file(base + "/api/process", pack, {"name": display},
                             token=write_token)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        if e.code == 401:
            state = (("已带 sha256:%s，但与服务端不匹配" % token_fingerprint(write_token))
                     if write_token else "本次没带凭据")
            sys.exit(
                "上传被拒 HTTP 401：%s\n"
                "  服务端写接口需要管理凭据（X-API-Token）。本次：%s\n"
                "  三种给法任选其一：\n"
                "    1) 命令行加 --token <token>\n"
                "    2) set %s=<token>\n"
                "    3) 把 token 写进 %s（单行，无引号）\n"
                "  token 在服务器 /opt/lung3d/.env 的 LUNG3D_WRITE_TOKEN，"
                "管理链接在 /opt/lung3d/ADMIN_UPLOAD_URL.txt。"
                % (detail, state, TOKEN_ENV, TOKEN_FILE))
        sys.exit("上传失败 HTTP %s：%s" % (e.code, detail))
    except urllib.error.URLError as e:
        sys.exit("连不上后端 %s：%s" % (base, e.reason))
    case_id = res.get("case_id")
    if not case_id:
        sys.exit("后端没返回 case_id：%s" % res)
    log("已接收 case_id=%s（上传 %.1fs），等后端出网格 ..." % (case_id, time.time() - t0))

    try:
        c = poll_case(base, case_id, timeout=a.timeout)
    except RuntimeError as e:
        sys.exit(str(e))

    structs = c.get("structures") or []
    log("后端完成：%d 个结构，耗时 %.1fs" % (len(structs), time.time() - t0))
    for s in structs:
        log("  · %-8s %8.3f cm³" % (s.get("name", "?"), s.get("volume_cm3", 0)))

    qr_path = None
    web_link = None
    qmode = "none" if a.no_qr else a.qr

    if qmode in ("url", "both"):
        p = arch / ("网页二维码_%s_%s.png" % (stem, case_id))
        link, err = fetch_qrcode(base, case_id, p, a.web_base or base)
        if err:
            log("网页版二维码失败：%s" % err.get("error", err))
            if "segno" in str(err):
                log("  云端缺 segno：requirements-web.txt 里本已包含 segno>=1.6，")
                log("  说明线上镜像过期，需重新部署（和 40066 是同一件事）。")
            elif "404" in str(err) or "不存在" in str(err):
                log("  注意：本接口要求病例已存在，传输刚完成时可稍等几秒再取码。")
        else:
            qr_path = p
            web_link = link
            if stamp_qr_name(p, display):
                log("二维码已标注患者姓名：%s（写在图下方）" % display)
            log("网页二维码：%s" % p)
            log("  扫码打开：%s" % link)
            log("  这是普通二维码，微信「扫一扫」直接进浏览器看三维，无需小程序。")

    if qmode in ("wxacode", "both"):
        p = arch / ("小程序码_%s_%s.png" % (stem, case_id))
        mode, err = fetch_wxacode(base, case_id, p)
        if err:
            log("小程序码失败：%s" % err.get("error", err))
            if "40066" in str(err):
                log("  40066 基本只有一个原因：云端跑的 lung3d_api.py 是旧版，")
                log("  里面对着不存在的接口 /wxa/getwxacodeunlimited 发请求（正确是 unlimit）。")
                log("  实测：同一套 appid/secret 在本机直连微信能出图，云端不行 → 镜像过期。")
                log("  修：%s\\deploy\\package_code.ps1 重新打包 → 控制台上传部署；" % a.lung3d)
                log("      或 build_push.ps1 推镜像。只打包不部署等于没改。")
                log("  临时可用：--qr url（普通二维码，不依赖 appid/secret）。")
        else:
            log("小程序码：%s（%s）" % (p, mode))
            stamp_qr_name(p, display)
            if qr_path is None:
                qr_path = p

    # ---------- 归档附带产物：implicit.bin 的 SDF 等值面 ----------
    # 放在取码之后：二维码是交付物，别让 40 秒的导出拖慢它。
    export_dir = None
    if a.no_export:
        log("")
        log("--no-export：跳过 SDF 等值面导出")
    else:
        export_dir = export_implicit(a.lung3d, case_dir, arch,
                                     fast=a.export_fast)

    record = {
        "case_id": case_id,
        "name": display,
        "policy": policy,
        "source": src_note,
        "pack": pack.name,
        "pack_size": pack.stat().st_size,
        "structures": [{"name": s.get("name"), "volume_cm3": s.get("volume_cm3")}
                       for s in structs],
        "archive": [str(p) for p in archived],
        "export": (str(export_dir) if export_dir else None),
        "ct_params": (str(ct_path) if ct_path else None),
        "qr": str(qr_path) if qr_path else None,
        "web_link": web_link,
        "uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "expire_hint": "服务器保留 %d 天后自动清理（CASE_EXPIRE_DAYS）"
                       % case_expire_days(base),
    }
    (arch / "发布记录.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 结果邮件通知：二维码 PNG + 链接发到本人邮箱（失败不影响发布） ----------
    if qr_path or web_link:
        try:
            import lung3d_mail_notify
            lung3d_mail_notify.notify_record(arch / "发布记录.json", log=log)
        except Exception as _mail_e:
            log("邮件通知异常（不影响已完成的发布）：%s: %s" % (type(_mail_e).__name__, _mail_e))

    log("")
    log("=== 完成 ===")
    log("小程序打开方式：打开 Lung3D 小程序首页 → 列表里点「%s」" % display)
    log("小程序直达：pages/viewer/viewer?c=%s" % case_id)
    if web_link:
        log("网页版直达（可发微信/短信）：%s" % web_link)
    if qr_path:
        log("二维码文件（可打印/发给医生扫）：%s" % qr_path)
    if export_dir:
        log("SDF 等值面模型（Slicer 可直接打开）：%s" % export_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
