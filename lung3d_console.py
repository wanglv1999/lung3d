#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lung3D 重建控制台（Web 版，替代 Qt 的 lung3d_gui.py）

启动：
    python lung3d_console.py            # 自动挑端口并打开浏览器
    python lung3d_console.py --port 8766 --no-open

只监听 127.0.0.1：不对外提供任何端口，患者数据不出本机。
重建本身仍在子进程里跑 lung3d_console_worker.py，控制台只负责参数、
日志流和停止信号，不参与任何计算。
"""
import argparse
import json
import os
import socket
import string
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import (FileResponse, JSONResponse, StreamingResponse)

HERE = Path(__file__).resolve().parent
UPDIR = HERE / "localui"
def _state_base():
    """运行日志/临时配置根：Windows %LOCALAPPDATA%，Linux XDG state。"""
    if os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"])
    if sys.platform.startswith("linux"):
        return Path(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"))
    return Path.home()


WORK_DIR = _state_base() / "Lung3D" / "console"

import re

_URL_RE = re.compile(r"@@URL\s+(http://\S+)")

app = FastAPI(title="Lung3D 控制台")

# ---------------------------------------------------------------------------
# 运行状态（单实例：一次只跑一个重建任务，避免两个进程抢显存）
# ---------------------------------------------------------------------------
LOG = deque(maxlen=6000)
SEQ = 0
LOCK = threading.Lock()
STATE = {
    "running": False,
    "proc": None,
    "started_at": 0.0,
    "ended_at": 0.0,
    "progress": [0, 0],
    "result": None,      # {"ok": n, "failed": n}
    "input": "",
    "output": "",
    "stop_file": "",
}


def next_seq():
    global SEQ
    with LOCK:
        SEQ += 1
        return SEQ


def push(line):
    """追加一行日志（带序号，SSE 断线可续）。"""
    item = {"n": next_seq(), "t": time.time(), "s": line.rstrip("\n")}
    with LOCK:
        LOG.append(item)
    return item


def _reader(pipe, is_err=False):
    """读子进程输出：一边存日志，一边解析 @@ 标记更新进度。

    stdout / stderr 各一条线程分开读（不用 stderr=STDOUT 合并），
    实测合并后在 Windows 上偶发子进程刚起就被结束（返回码 5），分开读稳定。

    按字节块读、同时把 \\r 当分隔符：TotalSegmentator / tqdm 的进度条是
    「\\r + 一行」反复覆盖，若只按 \\n 切行，进度条永远等不到换行，
    64KB 管道塞满后子进程会卡死在 write() 上（实测跑到 17 分钟不动）。
    \\r 段落做节流，1.2 秒最多留一条，避免刷屏。
    """
    import re

    buf = b""
    last_prog = 0.0

    def emit_seg(raw, from_cr=False):
        nonlocal last_prog
        line = raw.decode("utf-8", "replace").rstrip()
        if not line:
            return
        if line.startswith("@@PROGRESS "):
            try:
                _, i, total = line.split()
                STATE["progress"] = [int(i), int(total)]
            except Exception:
                pass
            return
        if line.startswith("@@DONE "):
            try:
                _, ok, failed = line.split()
                STATE["result"] = {"ok": int(ok), "failed": int(failed)}
            except Exception:
                STATE["result"] = {"ok": 0, "failed": 0}
            return
        if line.startswith("@@CASE "):
            try:
                _, i, total, *rest = line.split(" ")
                push(">>> 病例 %s/%s：%s" % (i, total, " ".join(rest)))
            except Exception:
                push(line)
            return
        if from_cr:
            now = time.time()
            if now - last_prog < 1.2:
                return
            last_prog = now
        push(("[stderr] " + line) if is_err else line)

    try:
        while True:
            try:
                chunk = pipe.read1(65536)
            except (ValueError, OSError):
                break
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for seg in parts:
                emit_seg(seg, False)
            if len(buf) > 8192:      # 超长无分隔符，先吐出去别憋着
                emit_seg(buf, True)
                buf = b""
        if buf:
            emit_seg(buf, False)
    except Exception as e:  # pragma: no cover
        push("[控制台] 读取子进程输出失败: %s" % e)


def _wait_and_finalize(proc):
    try:
        proc.wait()
    except Exception:
        pass
    STATE["running"] = False
    STATE["ended_at"] = time.time()
    if STATE["result"] is None:
        push("[控制台] 进程已退出（返回码 %s）" % proc.returncode)
        STATE["result"] = {"ok": 0, "failed": 0, "crashed": True}


def _spawn(cfg):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cfg_path = WORK_DIR / ("run_%s.json" % stamp)
    stop_path = WORK_DIR / ("stop_%s" % stamp)
    if stop_path.exists():
        stop_path.unlink()
    cfg["stop_file"] = str(stop_path)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd = [sys.executable, "-u", str(HERE / "lung3d_console_worker.py"), str(cfg_path)]
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        bufsize=-1, cwd=str(HERE), env=env, creationflags=flags)

    STATE.update({
        "running": True, "proc": proc, "started_at": time.time(), "ended_at": 0.0,
        "progress": [0, 0], "result": None, "input": cfg["input"],
        "output": cfg["output"], "stop_file": str(stop_path),
    })
    threading.Thread(target=_reader, args=(proc.stdout, False), daemon=True).start()
    threading.Thread(target=_reader, args=(proc.stderr, True), daemon=True).start()
    threading.Thread(target=_wait_and_finalize, args=(proc,), daemon=True).start()
    return proc


# ---------------------------------------------------------------------------
# 前端
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    f = UPDIR / "console.html"
    if not f.exists():
        return JSONResponse({"error": "缺少 localui/console.html"}, status_code=500)
    return FileResponse(str(f))


@app.get("/localui/{name}")
def static(name: str):
    if "/" in name or "\\" in name or ".." in name:
        return JSONResponse({"error": "bad name"}, status_code=400)
    f = UPDIR / name
    if not f.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(str(f))


# ---------------------------------------------------------------------------
# 环境与路径
# ---------------------------------------------------------------------------
def _drives():
    if os.name != "nt":
        return ["/"]
    out = []
    for ch in string.ascii_uppercase:
        root = "%s:\\" % ch
        if os.path.exists(root):
            out.append(root)
    return out


@app.get("/api/env")
def api_env():
    return {
        "python": sys.executable,
        "root": str(HERE),
        "platform": sys.platform,
        "drives": _drives(),
        "home": os.path.expanduser("~"),
        "default_output_suffix": "lung3d_output",
    }


@app.get("/api/browse")
def api_browse(path: str = ""):
    """给浏览器用的目录选择器：浏览器拿不到真实绝对路径，只能由本机列。"""
    raw = (path or "").strip()
    if not raw:
        return {"path": "", "parent": None, "dirs": [{"name": d, "path": d} for d in _drives()],
                "files": []}
    p = Path(raw).expanduser()
    if not p.is_dir():
        return JSONResponse({"error": "不是目录：%s" % raw}, status_code=400)
    dirs, files = [], []
    try:
        for child in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            try:
                if child.name.startswith("$") or child.name in ("System Volume Information",):
                    continue
                if child.is_dir():
                    dirs.append({"name": child.name, "path": str(child)})
                elif child.suffix.lower() in (".nii", ".gz") or child.name.lower().endswith(".nii.gz"):
                    files.append({"name": child.name, "path": str(child)})
            except OSError:
                continue
    except PermissionError:
        return JSONResponse({"error": "没有权限读取：%s" % raw}, status_code=403)
    parent = str(p.parent) if p.parent != p else ""
    return {"path": str(p), "parent": parent, "dirs": dirs, "files": files}


# ---------------------------------------------------------------------------
# 运行控制
# ---------------------------------------------------------------------------
def _has_csrf_header(request: Request):
    """自定义头跨源请求需预检，而本服务不开 CORS，等于一道 CSRF 防护。"""
    return request.headers.get("x-lung3d") == "1"


@app.get("/api/state")
def api_state():
    proc = STATE["proc"]
    alive = bool(proc and proc.poll() is None)
    return {
        "running": STATE["running"] and alive,
        "progress": STATE["progress"],
        "result": STATE["result"],
        "input": STATE["input"],
        "output": STATE["output"],
        "started_at": STATE["started_at"],
        "ended_at": STATE["ended_at"],
        "seq": SEQ,
    }


@app.post("/api/start")
async def api_start(request: Request):
    if not _has_csrf_header(request):
        return JSONResponse({"error": "missing header"}, status_code=403)
    if STATE["running"] and STATE["proc"] and STATE["proc"].poll() is None:
        return JSONResponse({"error": "已有任务在跑，先停止或等它结束"}, status_code=409)

    cfg = await request.json()
    inp = (cfg.get("input") or "").strip()
    if not inp:
        return JSONResponse({"error": "请填写输入路径"}, status_code=400)
    p = Path(inp).expanduser()
    if not p.exists():
        return JSONResponse({"error": "输入路径不存在：%s" % inp}, status_code=400)

    out = (cfg.get("output") or "").strip()
    if not out:
        out = str((p.parent if p.is_file() else p) / "lung3d_output")

    payload = {
        "input": str(p),
        "output": out,
        "device": cfg.get("device") or "cuda",
        "fast": bool(cfg.get("fast")),
        "no_nodules": bool(cfg.get("no_nodules")),
        "nodule_score": float(cfg.get("nodule_score") or 0.3),
        "nodule_model": (cfg.get("nodule_model") or "").strip() or str(HERE / "monai_nodule"),
        "lobes": bool(cfg.get("lobes")),
        "lobes_fast": bool(cfg.get("lobes_fast", True)),
        "vessel_refine": bool(cfg.get("vessel_refine")),
        "vessel_min_d": float(cfg.get("vessel_min_d") or 3.0),
        "upload_pack": bool(cfg.get("upload_pack")),
        "ggo_faint": bool(cfg.get("ggo_faint", True)),
        "lesion_min_mm": float(cfg.get("lesion_min_mm") or 4.0),
        "lesion_min_mm_faint": float(cfg.get("lesion_min_mm_faint") or 6.0),
    }
    with LOCK:
        LOG.clear()                 # 新任务从干净的日志开始，别把上一轮的翻出来
        base = SEQ
    push("========== 开始处理 ==========")
    push("输入: %s" % payload["input"])
    push("输出: %s" % payload["output"])
    _spawn(payload)
    return {"ok": True, "output": out, "from": base}


@app.post("/api/stop")
async def api_stop(request: Request):
    if not _has_csrf_header(request):
        return JSONResponse({"error": "missing header"}, status_code=403)
    proc = STATE["proc"]
    if not (STATE["running"] and proc and proc.poll() is None):
        return {"ok": True, "already": True}
    sf = STATE.get("stop_file")
    if sf:
        try:
            Path(sf).write_text("stop", encoding="utf-8")
        except Exception:
            pass
    push("[控制台] 已请求停止：当前病例跑完后不再继续。")
    # 给 8 秒收尾；调用方可以再点一次强制结束
    return {"ok": True, "soft": True}


@app.post("/api/force-stop")
async def api_force_stop(request: Request):
    if not _has_csrf_header(request):
        return JSONResponse({"error": "missing header"}, status_code=403)
    proc = STATE["proc"]
    if proc and proc.poll() is None:
        proc.terminate()
        push("[控制台] 已强制结束进程。")
        return {"ok": True}
    return {"ok": True, "already": True}


@app.get("/api/stream")
async def api_stream(from_: int = Query(0, alias="from")):
    """SSE：先补发 from 之后的旧行，再持续推送新行。"""
    import asyncio

    async def gen():
        idx = int(from_)
        idle = 0
        while True:
            with LOCK:
                pending = [it for it in LOG if it["n"] > idx]
            if pending:
                idle = 0
                for it in pending:
                    idx = it["n"]
                    data = json.dumps(it, ensure_ascii=False)
                    yield "data: %s\n\n" % data
            else:
                idle += 1
                if not (STATE["running"] and STATE["proc"] and STATE["proc"].poll() is None):
                    # 进程结束后再多等两轮，把尾部日志发完就收
                    if idle > 3:
                        yield "event: end\ndata: {}\n\n"
                        return
                await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/open-folder")
async def api_open_folder(request: Request):
    if not _has_csrf_header(request):
        return JSONResponse({"error": "missing header"}, status_code=403)
    body = await request.json()
    p = Path((body.get("path") or "").strip())
    if not p.exists():
        return JSONResponse({"error": "目录不存在：%s" % p}, status_code=400)
    try:
        if os.name == "nt":
            os.startfile(str(p))          # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
        return {"ok": True}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/view")
async def api_view(request: Request):
    """用网页查看器打开某个病例目录：拉起 lung3d_local_view.py 并等它就绪。"""
    if not _has_csrf_header(request):
        return JSONResponse({"error": "missing header"}, status_code=403)
    import asyncio

    body = await request.json()
    raw = (body.get("path") or "").strip()
    if not raw:
        return JSONResponse({"error": "缺少病例路径"}, status_code=400)
    p = Path(raw)
    if not p.exists():
        return JSONResponse({"error": "路径不存在：%s" % raw}, status_code=400)
    # 允许直接给输出根目录：自动取里面第一个 case_* 子目录
    if p.is_dir() and not (p / "combined.nii.gz").exists():
        subs = sorted([d for d in p.iterdir() if d.is_dir() and d.name.startswith("case_")])
        if subs:
            p = subs[0]

    port = _free_port()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    # 子进程日志留档：DEVNULL 会把「为什么没起来」一起吞掉，排查时无从下手
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    vlog = open(WORK_DIR / ("view_%d.log" % port), "wb")
    try:
        subprocess.Popen([sys.executable, str(HERE / "lung3d_local_view.py"), str(p),
                          "--port", str(port), "--no-open"],
                         cwd=str(HERE), creationflags=flags,
                         stdout=vlog, stderr=subprocess.STDOUT)
    finally:
        vlog.close()
    url = "http://127.0.0.1:%d/" % port
    deadline = time.time() + 240
    while time.time() < deadline:
        # 优先用查看器自己打印的带 case 参数地址；端口通了但还没打印时先用裸地址兜底
        try:
            logtxt = Path(WORK_DIR / ("view_%d.log" % port)).read_text(
                encoding="utf-8", errors="replace")
            m = _URL_RE.search(logtxt)
            if m:
                return {"ok": True, "url": m.group(1)}
        except Exception:
            pass
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                url = "http://127.0.0.1:%d/" % port
        except OSError:
            pass
        await asyncio.sleep(0.5)
    return JSONResponse({"error": "查看器启动超时（首次打开需要生成缓存，可稍后重试）"},
                        status_code=504)


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description="Lung3D 重建控制台（Web 版）")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    port = args.port or _free_port()
    url = "http://127.0.0.1:%d/" % port

    print("")
    print("  Lung3D 重建控制台：%s" % url)
    print("  只监听 127.0.0.1；关闭本窗口即停止。")
    print("")
    if not args.no_open and not os.environ.get("LUNG3D_NO_BROWSER"):
        threading.Thread(target=lambda: (time.sleep(1.2), webbrowser.open(url)),
                         daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
