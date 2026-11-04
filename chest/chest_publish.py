# -*- coding: utf-8 -*-
"""胸廓三维重建 → 上传后端 → 生成网页二维码（独立软件）。

与肺结节发布脚本（lung3d_git/publish）完全独立，但复用同一套后端
（默认 https://your-domain.example.com）与二维码接口。

流程：
  1) 跑 chest_reconstruct.py 重建（生成 upload/lung3d_upload.zip）
  2) 按患者姓名归档
  3) 上传到后端 /api/process
  4) 轮询 /api/case/{id} 直到网格就绪
  5) 生成网页版二维码（普通二维码，微信扫一扫直接浏览器看三维）
"""
import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

DEFAULT_BASE = "https://your-domain.example.com"
DEFAULT_WORK = r"E:\lung3d_chest"
DEFAULT_PY = r"E:\lung3D\04_环境\app_venv\Scripts\python.exe"


def log(msg):
    print(msg, flush=True)


def is_dicom_file(p):
    try:
        with open(str(p), "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def safe_name(s):
    s = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", s or "")
    return s.strip() or "case"


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return "%.0f %s" % (n, unit)
        n /= 1024.0
    return "%.1f TB" % n


def series_dir(dicom_dir):
    """找 DICOM 切片最多的子目录（真 CT 序列）。"""
    d = Path(dicom_dir)
    if not d.is_dir():
        return None, 0
    files = [p for p in d.iterdir() if p.is_file() and is_dicom_file(p)]
    if files:
        return d, len(files)
    best, best_n = None, 0
    for sub in d.iterdir():
        if not sub.is_dir():
            continue
        n = sum(1 for p in sub.iterdir() if p.is_file() and is_dicom_file(p))
        if n > best_n:
            best, best_n = sub, n
    return best, best_n


_PROBE_CODE = r"""
import json, sys
from pathlib import Path
try:
    import pydicom
except Exception:
    print("{}"); sys.exit(0)
d = Path(sys.argv[1])
out = {}
for f in sorted(d.iterdir()):
    if not f.is_file():
        continue
    try:
        ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
    except Exception:
        continue
    name = str(getattr(ds, "PatientName", "") or "").strip()
    pid = str(getattr(ds, "PatientID", "") or "").strip()
    date = str(getattr(ds, "StudyDate", "") or "").strip()
    if name or pid:
        out = {"patient_name": name, "patient_id": pid, "study_date": date}
        break
print(json.dumps(out, ensure_ascii=False))
"""


def read_patient_info(sdir, py=None):
    try:
        import pydicom
    except ImportError:
        if not py:
            return {}
        try:
            r = subprocess.run([str(py), "-c", _PROBE_CODE, str(sdir)],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=180)
            return json.loads((r.stdout or "").strip() or "{}")
        except Exception as e:
            log("读 DICOM 头失败：%s" % e)
            return {}
    for f in sorted(Path(sdir).iterdir()):
        if not f.is_file() or not is_dicom_file(f):
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        name = str(getattr(ds, "PatientName", "") or "").strip()
        pid = str(getattr(ds, "PatientID", "") or "").strip()
        date = str(getattr(ds, "StudyDate", "") or "").strip()
        if name or pid:
            return {"patient_name": name, "patient_id": pid, "study_date": date}
    return {}


def run_reconstruct(py, dicom_dir, out_root):
    script = Path(__file__).resolve().parent / "chest_reconstruct.py"
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    log_f = out_root / ("reconstruct_%s.log" % time.strftime("%H%M%S"))
    cmd = [str(py), str(script), "--input", str(dicom_dir),
           "--output", str(out_root), "--upload-pack"]
    log("起重建进程：%s" % " ".join(cmd[-4:]))
    with open(str(log_f), "wb") as fh:
        proc = subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parent),
                                stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
        t0 = time.time()
        while proc.poll() is None:
            time.sleep(10)
            try:
                tail = log_f.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                last = tail[-1][:100] if tail else "(等待输出)"
            except OSError:
                last = "(日志暂不可读)"
            log("  ... %3ds  %s" % (int(time.time() - t0), last))
    if proc.returncode != 0:
        log("重建退出码 %s，日志尾部：" % proc.returncode)
        try:
            for line in log_f.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]:
                log("    " + line)
        except OSError:
            pass
    return proc.returncode, out_root


def newest_case_dir(out_root):
    cands = [d for d in Path(out_root).glob("case_*") if d.is_dir()]
    if not cands:
        return None
    return max(cands, key=lambda d: d.stat().st_mtime)


def find_pack(case_dir):
    zips = sorted((Path(case_dir) / "upload").glob("lung3d_upload*.zip"))
    return zips[0] if zips else None


def http_post_file(url, zip_path, fields, timeout=180):
    boundary = "----chest" + uuid.uuid4().hex
    body = io.BytesIO()
    for k, v in fields.items():
        body.write(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n"
                    % (boundary, k)).encode("utf-8"))
        body.write(str(v).encode("utf-8"))
        body.write(b"\r\n")
    fname = Path(zip_path).name
    body.write(("--%s\r\nContent-Disposition: form-data; name=\"files\"; filename=\"%s\"\r\n"
                "Content-Type: application/zip\r\n\r\n" % (boundary, fname)).encode("utf-8"))
    with open(str(zip_path), "rb") as f:
        body.write(f.read())
    body.write(b"\r\n")
    body.write(("--%s--\r\n" % boundary).encode("utf-8"))
    req = urllib.request.Request(url, data=body.getvalue(), method="POST", headers={
        "Content-Type": "multipart/form-data; boundary=" + boundary,
        "Content-Length": str(len(body.getvalue())),
    })
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def poll_case(base, case_id, timeout=600, interval=3):
    url = "%s/api/case/%s" % (base, case_id)
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            req = urllib.request.urlopen(url, timeout=30)
            return json.loads(req.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read().decode("utf-8"))
            except Exception:
                err = {}
            if e.code == 400:
                raise RuntimeError("后端处理失败：%s" % err.get("error", "未知原因"))
        except Exception:
            pass
        time.sleep(interval)
        log("  ... 后端处理中 %ds" % int(time.time() - t0))
    raise TimeoutError("等待后端超过 %ds 仍未出结果" % timeout)


def fetch_qrcode(base, case_id, out_png, web_base=None):
    wb = (web_base or base).rstrip("/")
    url = "%s/api/qrcode?case=%s&base=%s" % (base, urllib.parse.quote(case_id),
                                             urllib.parse.quote(wb, safe=""))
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


def main():
    ap = argparse.ArgumentParser(description="胸廓重建 → 归档 → 上传 → 二维码")
    ap.add_argument("--dicom", help="DICOM 病例目录（会先跑重建）")
    ap.add_argument("--case", help="已完成的重建病例目录（含 upload/lung3d_upload.zip）")
    ap.add_argument("--base", default=os.environ.get("LUNG3D_API", DEFAULT_BASE),
                    help="后端地址（默认 %s）" % DEFAULT_BASE)
    ap.add_argument("--name", default="real",
                    help="显示名：real=DICOM 姓名 / folder=目录名 / mask=脱敏 / 或直接给字符串")
    ap.add_argument("--work", default=DEFAULT_WORK, help="工作根目录")
    ap.add_argument("--python", default=DEFAULT_PY, help="app_venv 的 python.exe 路径")
    ap.add_argument("--dry-run", action="store_true", help="只到打包为止，不上传")
    ap.add_argument("--timeout", type=int, default=600, help="等后端出结果的秒数")
    a = ap.parse_args()

    if not a.dicom and not a.case:
        ap.error("需要 --dicom 或 --case 其中之一")

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    base = a.base.rstrip("/")

    if a.case:
        case_dir = Path(a.case)
        if not case_dir.is_dir():
            sys.exit("病例目录不存在: %s" % case_dir)
        info = {}
    else:
        sdir, n = series_dir(a.dicom)
        if not sdir or n < 10:
            sys.exit("在 %s 下没找到 DICOM 切片（共 %d 个）" % (a.dicom, n))
        py = Path(a.python)
        if not py.exists():
            sys.exit("找不到 Python：%s" % py)
        info = read_patient_info(sdir, py)
        log("序列：%s（%d 层）" % (sdir, n))
        if info:
            log("DICOM 患者：%s / 检查号 %s / %s" % (
                info.get("patient_name") or "?", info.get("patient_id") or "?",
                info.get("study_date") or "?"))
        out_root = work / ("out_" + time.strftime("%Y%m%d_%H%M%S"))
        code, out_root = run_reconstruct(py, Path(a.dicom), out_root)
        case_dir = newest_case_dir(out_root)
        if case_dir is None:
            sys.exit("重建没有产出病例目录，看日志：%s" % out_root)

    # 显示名
    src_name = (info.get("patient_name") or "").strip()
    folder_name = Path(a.dicom or case_dir).name
    if a.name == "real":
        display = src_name or folder_name
    elif a.name == "folder":
        display = folder_name
    elif a.name == "mask":
        pid = re.sub(r"\D", "", info.get("patient_id") or "")
        surname = (src_name or folder_name)[0] if (src_name or folder_name) else "某"
        display = "%s**%s" % (surname, pid[-4:])
    else:
        display = a.name.strip()
    display = display.strip() or "未命名病例"
    stem = safe_name(display)

    # 归档
    arch = work / "archive" / stem
    arch.mkdir(parents=True, exist_ok=True)
    full = case_dir / "combined.nii.gz"
    if full.exists():
        shutil.copy2(str(full), arch / (stem + ".nii.gz"))

    # 上传包
    pack = find_pack(case_dir)
    if pack is None:
        sys.exit("没找到上传包：%s\\upload\\lung3d_upload.zip\n重建时要带 --upload-pack。" % case_dir)
    with zipfile.ZipFile(str(pack)) as z:
        inner = z.namelist()
    log("上传包：%s（%s）内含 %s" % (pack.name, human(pack.stat().st_size), ", ".join(inner)))
    if "combined.nii.gz" not in inner:
        sys.exit("上传包里没有 combined.nii.gz，终止")

    log("")
    log("病例：%s" % case_dir.name)
    log("显示名：%s" % display)
    log("目标：%s" % base)

    if a.dry_run:
        log("--dry-run：到此为止，未上传。")
        return 0

    log("上传中 ...")
    t0 = time.time()
    try:
        res = http_post_file(base + "/api/process", pack, {"name": display})
    except urllib.error.HTTPError as e:
        sys.exit("上传失败 HTTP %s：%s" % (e.code, e.read().decode("utf-8", "ignore")[:300]))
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

    qr_path = arch / ("胸廓二维码_%s_%s.png" % (stem, case_id))
    link, err = fetch_qrcode(base, case_id, qr_path)
    if err:
        log("网页版二维码失败：%s" % err.get("error", err))
        return 1
    log("")
    log("二维码：%s" % qr_path)
    log("扫码打开：%s" % link)
    log("完成。手机微信扫一扫即可查看三维。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
