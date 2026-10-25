# -*- coding: utf-8 -*-
"""自检：验证 /api/cases 的 VIEW_KEY 门禁

  1. 不设 VIEW_KEY  -> 行为必须与旧版一致（照常返回列表）
  2. 设 VIEW_KEY    -> 不带 key / 错 key 返回 []，对 key 返回列表
另外确认锁定列表不影响 /api/case/{id}（小程序码直达仍可用）。
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PY = r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D\.venv\Scripts\python.exe"
API = r"C:\Users\USERNAME\AppData\Local\Programs\Lung3D\lung3d_api.py"
ROOT = Path(r"E:\lung3d_publish\_selftest\cases")
CASE = "20260101_000000_selftest"
PORT = 8977
BASE = "http://127.0.0.1:%d" % PORT

CASE_DIR = ROOT / CASE
(CASE_DIR / "meshes").mkdir(parents=True, exist_ok=True)
(CASE_DIR / "report.json").write_text(json.dumps({
    "case_id": CASE,
    "name": "自检病例-张三",
    "structures": [{"key": "lung_nodules", "name": "肺结节",
                    "mesh": "/api/mesh/%s/lung_nodules.glb" % CASE,
                    "volume_cm3": 0.2}],
    "ct_mesh": None,
}, ensure_ascii=False, indent=2), encoding="utf-8")

# 一个极小的合法 glb，供 mesh 路由用（只要文件存在且后缀对）
(CASE_DIR / "meshes" / "lung_nodules.glb").write_bytes(b"glTF" + b"\x00" * 12)


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=10) as r:
            body = r.read()
            return r.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return -1, str(e).encode()


def start(view_key):
    env = dict(os.environ, CASE_ROOT=str(ROOT), PYTHONIOENCODING="utf-8")
    if view_key is None:
        env.pop("VIEW_KEY", None)
    else:
        env["VIEW_KEY"] = view_key
    p = subprocess.Popen([PY, API, "--host", "127.0.0.1", "--port", str(PORT)],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        time.sleep(0.5)
        s, _b = get("/api/health")
        if s == 200:
            return p
    p.kill()
    raise RuntimeError("服务没起来")


def stop(p):
    try:
        p.terminate()
        p.wait(timeout=10)
    except Exception:
        p.kill()
    time.sleep(0.8)


def jget(path):
    s, b = get(path)
    try:
        return s, json.loads(b.decode("utf-8"))
    except Exception:
        return s, b[:120]


print("=" * 62)
print("场景 1：未设置 VIEW_KEY（必须与旧行为一致）")
p = start(None)
try:
    s, d = jget("/api/cases")
    print("  GET /api/cases            ->", s, d)
    ok1 = s == 200 and isinstance(d, list) and len(d) == 1
finally:
    stop(p)

print()
print("=" * 62)
print("场景 2：VIEW_KEY = selftest-key-2026")
p = start("selftest-key-2026")
try:
    s, d = jget("/api/cases")
    print("  GET /api/cases            ->", s, d)
    ok2a = s == 200 and d == []
    s, d = jget("/api/cases?key=wrong")
    print("  GET /api/cases?key=wrong  ->", s, d)
    ok2b = s == 200 and d == []
    s, d = jget("/api/cases?key=selftest-key-2026")
    print("  GET /api/cases?key=<对>   ->", s, len(d) if isinstance(d, list) else d)
    ok2c = s == 200 and isinstance(d, list) and len(d) == 1
    s, d = jget("/api/case/" + CASE)
    print("  GET /api/case/{id}        ->", s, d if s != 200 else
          {"name": d.get("name"), "n": len(d.get("structures") or [])})
    ok2d = s == 200
    s, b = get("/api/mesh/%s/lung_nodules.glb" % CASE)
    print("  GET /api/mesh/...         ->", s, len(b), "bytes")
    ok2e = s == 200
finally:
    stop(p)

print()
print("=" * 62)
checks = [
    ("不设 key 时照常返回列表", ok1),
    ("设 key 后无 key 返回 []", ok2a),
    ("设 key 后错 key 返回 []", ok2b),
    ("设 key 后对 key 返回列表", ok2c),
    ("/api/case/{id} 不受影响（深链/扫码仍直达）", ok2d),
    ("/api/mesh 不受影响", ok2e),
]
for label, ok in checks:
    print(("  PASS  " if ok else "  FAIL  ") + label)
sys.exit(0 if all(o for _l, o in checks) else 1)
