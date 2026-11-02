#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""加载 lungsegment_v1 权重，自检模型可用。

不依赖训练机的 E:/lung3d_train 目录，只依赖本仓库结构：

    <repo>/models/lungsegment_v1/load_model.py   <- 本文件
    <repo>/train/code/                            <- 模型定义(configs/models)

用法：
    python load_model.py            # 加载并打印参数量（CPU）
    python load_model.py --cuda     # 有 GPU 时放到显存
    python load_model.py --check    # 只校验权重 MD5，不建模型
    python load_model.py --rebuild  # 先把分卷拼成 weights.pth 再加载

退出码 0 表示权重可用，非 0 表示有问题（缺失/损坏/结构不匹配）。
"""
import argparse
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CODE_DIR = os.path.join(REPO, "train", "code")
MANIFEST = os.path.join(HERE, "weights.parts.json")
WHOLE = os.path.join(HERE, "weights.pth")


def md5_of(path, chunk=8 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_manifest():
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def weights_bytes(info):
    """返回完整权重的字节流。

    优先用拼好的 weights.pth；没有就在内存里把分卷接起来，不落盘，
    省一次 308MB 的临时文件。返回 (bytes, 来源说明)。
    """
    if os.path.exists(WHOLE):
        with open(WHOLE, "rb") as f:
            return f.read(), "weights.pth"

    parts = info["parts"]
    missing = [p["file"] for p in parts if not os.path.exists(os.path.join(HERE, p["file"]))]
    if missing:
        sys.exit("缺少分卷，也没有 weights.pth：\n  " + "\n  ".join(missing))

    buf = io.BytesIO()
    for p in parts:
        with open(os.path.join(HERE, p["file"]), "rb") as f:
            buf.write(f.read())
    return buf.getvalue(), "分卷内存拼接（%d 卷）" % len(parts)


def build_model():
    """按 lbav 配置搭出 TIm 结构，与训练时一致。"""
    if not os.path.isdir(os.path.join(CODE_DIR, "models")):
        sys.exit("找不到模型定义目录：%s\n请确认仓库里 train/code/ 完整。" % CODE_DIR)
    if CODE_DIR not in sys.path:
        sys.path.insert(0, CODE_DIR)

    import torch                                              # noqa: F401
    from configs import lbav_config as cfg
    from models.tim import ImPulSe, ImPulSeDecoder, TIm, TemplateGenerator
    from models.resnet18 import ResNet3d18Backbone

    enc = ResNet3d18Backbone(**cfg.enc_cfgs)
    dec = ImPulSeDecoder(**cfg.dec_cfgs)
    cor = ImPulSeDecoder(**cfg.cor_cfgs)
    tg = TemplateGenerator(**cfg.gen_cfgs)
    return TIm(ImPulSe(enc, dec, cor), tg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验 MD5")
    ap.add_argument("--rebuild", action="store_true", help="先合并分卷写出 weights.pth")
    ap.add_argument("--cuda", action="store_true", help="把模型放到 GPU")
    a = ap.parse_args()

    if a.rebuild:
        import subprocess
        sys.exit(subprocess.call([sys.executable, os.path.join(HERE, "merge_weights.py")]))

    if not os.path.exists(MANIFEST):
        sys.exit("找不到 weights.parts.json")
    info = read_manifest()
    want = info["md5"]

    if a.check:
        if not os.path.exists(WHOLE):
            sys.exit("没有 weights.pth，先跑 merge_weights.py 或去掉 --check")
        got = md5_of(WHOLE)
        print("大小 %d 字节（清单 %d）" % (os.path.getsize(WHOLE), info["total_bytes"]))
        print("MD5  %s" % got)
        print("期望 %s" % want)
        sys.exit(0 if got == want and os.path.getsize(WHOLE) == info["total_bytes"] else 1)

    blob, src = weights_bytes(info)
    print("权重来源：%s，%d 字节" % (src, len(blob)))
    got = hashlib.md5(blob).hexdigest()
    if got != want:
        sys.exit("MD5 不一致：%s != %s\n某个分卷可能损坏，重新拉一次。" % (got, want))
    print("MD5 校验通过：%s" % got)

    import torch
    net = build_model()
    n_param = sum(p.numel() for p in net.parameters())
    print("模型结构：TIm(ImPulSe + TemplateGenerator)，参数 %.2f M" % (n_param / 1e6))

    w = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    state = w.get("model", w) if isinstance(w, dict) else w
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("结构不完全匹配：缺 %d 项、多 %d 项" % (len(missing), len(unexpected)))
        for k in list(missing)[:5]:
            print("  缺 %s" % k)
        for k in list(unexpected)[:5]:
            print("  多 %s" % k)
        sys.exit(2)

    net.eval()
    if a.cuda:
        if not torch.cuda.is_available():
            sys.exit("没有可用 GPU")
        net.to("cuda")
        print("已放到 GPU：%s" % torch.cuda.get_device_name(0))

    print("加载成功：%d 个张量全部对上，模型可直接推理。" % len(state))
    print("输入约定：9 通道 = (airway, artery, vein) + 6 类肺叶 one-hot，"
          "数组轴序 (z, y, x)，最近邻重采样到 128^3；输出 19 类。")


if __name__ == "__main__":
    main()
