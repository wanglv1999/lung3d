#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lung3D 三维重建结果邮件通知。

发布成功后读取 <工作区>/archive/<患者>\\发布记录.json，把网页二维码 PNG 作为附件，
正文带上三维结果链接与病例信息，发给配置的收件邮箱（默认发给本人）。

配置：~/.lung3d/mail.json（Windows 下为 C:\\Users\\<用户名>\\.lung3d\\mail.json）
{
  "to": "you@example.com",
  "smtp_host": "smtp.example.com",
  "smtp_port": 465,
  "username": "you@example.com",
  "password": "邮箱 SMTP 授权码",
  "from": "you@example.com"
}

说明：
  * 授权码只放本机 ~/.lung3d/mail.json（权限 600），不要写进仓库或脚本。
  * 未配置邮箱或发送失败不会影响已经完成的发布：邮件信息会存到
    <工作区>/outbox/pending/，之后可用 --send-pending 补发。

也可以单独运行：
    python lung3d_mail_notify.py --record "E:\\lung3d_publish\\archive\\XX\\发布记录.json"
    python lung3d_mail_notify.py --send-pending
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import smtplib
import ssl
import sys
import time
from email.message import EmailMessage
from pathlib import Path

DEFAULT_TO = os.environ.get("LUNG3D_MAIL_TO", "")
MAIL_CONFIG = Path(os.environ.get("LUNG3D_MAIL_CONFIG", str(Path.home() / ".lung3d" / "mail.json")))


def _default_work() -> Path:
    """工作区目录（存放 outbox/待发队列）：环境变量 > 仓库布局 > 平台常见位置。"""
    env = (os.environ.get("LUNG3D_WORK") or "").strip()
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    if here.parent.name == "publish":
        cand = here.parent.parent.parent / "lung3d_publish"
        if cand.is_dir():
            return cand
    if os.name == "nt":
        cand = Path("E:/lung3d_publish")
        if cand.is_dir():
            return cand
    return Path.home() / "lung3d_publish"


DEFAULT_WORK = _default_work()


def _log_default(msg: str) -> None:
    print(msg, flush=True)


def load_record(record_path: Path, qr_override: str | None = None, link_override: str | None = None) -> dict:
    rec = json.loads(Path(record_path).read_text(encoding="utf-8"))
    qr = qr_override or rec.get("qr") or ""
    qp = Path(qr) if qr else None
    if qp is None or not qp.is_file():
        cands = sorted(Path(record_path).parent.glob("网页二维码_*.png"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        qr = str(cands[0]) if cands else ""
    link = link_override or rec.get("web_link") or ""
    structs = rec.get("structures") or []
    total = 0
    nodules = 0
    if isinstance(structs, list):
        total = len(structs)
        nodules = sum(1 for s in structs if isinstance(s, dict) and str(s.get("name", "")).startswith("结节"))
    return {
        "name": rec.get("name") or Path(record_path).parent.name,
        "case_id": rec.get("case_id") or "",
        "web_link": link,
        "qr": qr,
        "uploaded_at": rec.get("uploaded_at") or "",
        "expire_hint": rec.get("expire_hint") or "",
        "total": total,
        "nodules": nodules,
    }


def build_email(info: dict) -> tuple[str, str, Path | None]:
    name = info["name"]
    ts = info["uploaded_at"] or time.strftime("%Y-%m-%d %H:%M:%S")
    subject = "【Lung3D 三维重建】%s - %s" % (name, ts[:16])
    lines = [
        "三维重建已完成并发布，二维码见附件。",
        "",
        "病例姓名：%s" % name,
        "病例编号：%s" % info["case_id"],
        "三维结果链接：%s" % info["web_link"],
        "生成时间：%s" % ts,
    ]
    if info["total"]:
        lines.append("重建结果：%d 个结构（含 %d 个肺结节）" % (info["total"], info["nodules"]))
    lines += [
        "",
        "手机查看：直接点击上面的链接即可打开三维结果；如需扫码，可将附件二维码图片保存到相册后，用微信「扫一扫 → 相册」识别。",
    ]
    if info.get("expire_hint"):
        lines += ["", "提示：%s" % info["expire_hint"]]
    body = "\n".join(lines)
    qr = Path(info["qr"]) if info.get("qr") else None
    if qr is not None and not qr.is_file():
        qr = None
    return subject, body, qr


def load_smtp_cfg() -> dict | None:
    if not MAIL_CONFIG.is_file():
        return None
    cfg = json.loads(MAIL_CONFIG.read_text(encoding="utf-8"))
    missing = [k for k in ("smtp_host", "username", "password") if not cfg.get(k)]
    if missing:
        raise RuntimeError("mail.json 缺少字段：%s" % ", ".join(missing))
    if not cfg.get("to"):
        if not DEFAULT_TO:
            raise RuntimeError("mail.json 缺少收件人字段 to")
        cfg["to"] = DEFAULT_TO
    return cfg


def send_smtp(cfg: dict, subject: str, body: str, qr: Path | None) -> None:
    host = cfg["smtp_host"]
    port = int(cfg.get("smtp_port", 465))
    username = cfg["username"]
    password = cfg["password"]
    from_addr = cfg.get("from") or username
    to_addr = cfg["to"]

    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.set_content(body)
    if qr is not None:
        ctype = mimetypes.guess_type(qr.name)[0] or "image/png"
        maintype, subtype = ctype.split("/", 1)
        msg.add_attachment(qr.read_bytes(), maintype=maintype, subtype=subtype, filename=qr.name)

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=40, context=ssl.create_default_context()) as s:
            s.login(username, password)
            s.send_message(msg, from_addr=from_addr, to_addrs=[to_addr])
    else:
        with smtplib.SMTP(host, port, timeout=40) as s:
            s.ehlo()
            try:
                s.starttls(context=ssl.create_default_context())
                s.ehlo()
            except smtplib.SMTPNotSupportedError:
                pass
            if password:
                s.login(username, password)
            s.send_message(msg, from_addr=from_addr, to_addrs=[to_addr])


def _record_work_dir(record_path: Path) -> Path:
    """从 <工作区>/archive/<患者>/发布记录.json 反推工作区目录。"""
    try:
        return Path(record_path).resolve().parents[2]
    except IndexError:
        return _default_work()


def queue_pending(info: dict, to_addr: str, work_dir: Path | None = None) -> Path:
    work = Path(work_dir) if work_dir else _default_work()
    outbox = work / "outbox" / "pending"
    outbox.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    item = dict(info)
    item["to"] = to_addr
    item["queued_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    dst = outbox / ("mail_%s_%s.json" % (info.get("case_id") or ts, ts))
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(dst)
    return dst


def notify_record(record_path, log=None) -> tuple[bool, str]:
    """供 lung3d_publish.py 调用：发邮件，失败则入待发队列。返回 (成功?, 信息)。"""
    log = log or _log_default
    record_path = Path(record_path)
    info = load_record(record_path)
    subject, body, qr = build_email(info)
    to_addr = DEFAULT_TO
    work_dir = _record_work_dir(record_path)
    try:
        cfg = load_smtp_cfg()
        if cfg is None:
            raise RuntimeError("未找到邮箱配置：%s" % MAIL_CONFIG)
        to_addr = cfg.get("to", DEFAULT_TO)
        send_smtp(cfg, subject, body, qr)
        msg = "邮件已发送 -> %s（SMTP %s，附件：%s）" % (
            to_addr, cfg["smtp_host"], qr.name if qr else "无")
        log(msg)
        return True, msg
    except Exception as e:
        detail = "%s: %s" % (type(e).__name__, e)
        try:
            q = queue_pending(info, to_addr, work_dir)
            msg = "邮件未发出（%s），已存入待发队列：%s" % (detail, q)
        except Exception as e2:
            msg = "邮件未发出（%s），保存待发队列也失败：%s" % (detail, e2)
        log(msg)
        return False, msg


def send_pending(work_dir: Path | None = None) -> int:
    work = Path(work_dir) if work_dir else _default_work()
    pending_dir = work / "outbox" / "pending"
    if not pending_dir.is_dir():
        print("没有待发邮件")
        return 0
    files = sorted(pending_dir.glob("*.json"))
    if not files:
        print("没有待发邮件")
        return 0
    sent_dir = work / "outbox" / "sent"
    sent_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for f in files:
        try:
            info = json.loads(f.read_text(encoding="utf-8"))
            subject, body, qr = build_email(info)
            cfg = load_smtp_cfg()
            if cfg is None:
                print("未找到邮箱配置：%s" % MAIL_CONFIG)
                return 1
            send_smtp(cfg, subject, body, qr)
            print("已发送：%s -> %s" % (f.name, cfg.get("to", DEFAULT_TO)))
            f.replace(sent_dir / f.name)
        except Exception as e:
            failed += 1
            print("发送失败：%s（%s: %s）" % (f.name, type(e).__name__, e))
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", help="发布记录.json 路径")
    ap.add_argument("--send-pending", action="store_true", help="重试待发队列")
    ap.add_argument("--work", help="工作区目录（存放 outbox 待发队列）")
    args = ap.parse_args()
    if args.send_pending:
        return send_pending(Path(args.work) if args.work else None)
    if not args.record:
        ap.error("需要 --record 或 --send-pending")
    try:
        ok, msg = notify_record(Path(args.record))
    except Exception as e:
        print("邮件通知失败：%s: %s" % (type(e).__name__, e))
        return 1
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
