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
def log(msg):
    print(time.strftime("[%H:%M:%S] ") + str(msg), flush=True)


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


_PROBE_CODE = r'''
import json, sys
from pathlib import Path
try:
    import pydicom
except ImportError:
    print(json.dumps({})); sys.exit(0)
d = Path(sys.argv[1])
def isd(p):
    try:
        with open(p, "rb") as f:
            h = f.read(132)
        return len(h) >= 132 and h[128:132] == b"DICM"
    except OSError:
        return False
files = sorted(p for p in d.iterdir() if p.is_file() and isd(p))
for f in files[:5]:
    try:
        ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
    except Exception:
        continue
    n = str(ds.get("PatientName", "") or "").strip()
    i = str(ds.get("PatientID", "") or "").strip()
    s = str(ds.get("StudyDate", "") or "").strip()
    if n or i:
        print(json.dumps({"patient_name": n, "patient_id": i, "study_date": s},
                         ensure_ascii=False))
        sys.exit(0)
print(json.dumps({}))
'''


def read_patient_info(sdir, py=None):
    """读 DICOM 的 PatientName / PatientID。

    当前解释器没装 pydicom 时（跑发布脚本用的是系统 Python，而 pydicom 装在
    Lung3D 的 .venv 里），退回到用 .venv 的解释器子进程读一次。
    """
    try:
        import pydicom
    except ImportError:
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

    files = sorted(f for f in Path(sdir).iterdir() if f.is_file() and is_dicom_file(f))
    for f in files[:5]:
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        name = str(ds.get("PatientName", "") or "").strip()
        pid = str(ds.get("PatientID", "") or "").strip()
        date = str(ds.get("StudyDate", "") or "").strip()
        if name or pid:
            return {"patient_name": name, "patient_id": pid, "study_date": date}
    return {}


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
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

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
def http_post_file(url, zip_path, fields, timeout=180, token=""):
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
    data = body.getvalue()

    headers = {
        "Content-Type": "multipart/form-data; boundary=" + boundary,
        "Content-Length": str(len(data)),
    }
    if token:
        headers["X-API-Token"] = token
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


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

        out_root = work / ("out_" + time.strftime("%Y%m%d_%H%M%S"))
        code, out_root = run_reconstruct(py, a.lung3d, Path(a.dicom), out_root,
                                         refine=not a.no_refine,
                                         lobes=not a.no_lobes)
        case_dir = newest_case_dir(out_root)
        if case_dir is None:
            sys.exit("重建没有产出病例目录，看日志：%s" % out_root)
        if code != 0:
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
        "qr": str(qr_path) if qr_path else None,
        "web_link": web_link,
        "uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "expire_hint": "服务器保留 %d 天后自动清理（CASE_EXPIRE_DAYS）"
                       % case_expire_days(base),
    }
    (arch / "发布记录.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    log("")
    log("=== 完成 ===")
    log("小程序打开方式：打开 Lung3D 小程序首页 → 列表里点「%s」" % display)
    log("小程序直达：pages/viewer/viewer?c=%s" % case_id)
    if web_link:
        log("网页版直达（可发微信/短信）：%s" % web_link)
    if qr_path:
        log("二维码文件（可打印/发给医生扫）：%s" % qr_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
