# Lung3D 微信云托管镜像
# 构建：docker build -t <镜像名> .
# 运行（本地验证）：docker run --rm -p 8000:8000 <镜像名>
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
# 使用腾讯云 PyPI 镜像源，避免国内云构建拉包超时
# 2026-11-24 去掉 PIP_TRUSTED_HOST：镜像源是 https，配 trusted-host 等于让 pip
# 跳过证书校验，供应链上多开一个口子。确实要 http 源时再单独加。
ENV PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple

# 只装 Web 所需轻量依赖（不含 torch/TotalSegmentator）
COPY requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

# 后端 + 网页前端
# 中心线与隐式曲面读取模块必须一起进镜像，否则 /api/centerlines、
# /api/implicit 会退回旧网格路径（代码审查 F10）
#
# 2026-11-24 补齐 6 个 py：线上 compose 用只读 bind mount 逐个覆盖，镜像里缺
# 一个也能跑；但只要挂载漏一行，容器就会因为缺模块静默降级。镜像自包含之后，
# 挂载只作为「不重建镜像也能改代码」的便利，不再是运行前提。
COPY lung3d_api.py lung3d_vessels.py lung3d_mesh_vtk.py \
     lung3d_mask_repair.py lung3d_check_centerlines.py lung3d_rebuild_implicit.py ./
COPY web ./web

# 病例输出目录（临时盘；如需持久化再挂载 CFS/COS）
RUN mkdir -p /app/web_output/cases

EXPOSE 8000

# 让编排层能区分「进程活着但接口不响应」和「进程已经死了」。
# 用镜像自带的 python 发请求，不额外装 curl。
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["python", "lung3d_api.py", "--host", "0.0.0.0", "--port", "8000", "--web", "/app/web"]
