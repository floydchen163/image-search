# syntax=docker/dockerfile:1
# 以图搜图（Go）：YOLO(ONNX) + DINOv3(ONNX) + zvec(Go SDK) + net/http Web
#
# 只在本地编译、镜像只做组装（容器内不跑 go build / ONNX 建库）。
# 构建：make image            （= 本机编译打包 dist/ + docker build）；或 make dist 后 docker build .
# 运行：docker run -d -p 8787:8787 imgsrch-go:0.1.0
#       挂载自有数据：-v $PWD/dist/data:/app/data（需事先用 ./bin/imgsrch build 生成）

FROM docker.m.daocloud.io/library/ubuntu:24.04

# 本机打包的二进制需要 glibc；ubuntu 24.04 自带 glibc 2.39 + libstdc++/libgcc（ONNX Runtime 需要）。
WORKDIR /app
RUN mkdir -p /app/bin /app/lib/ort/lib /app/web /app/data \
             /app/models /app/third_party/zvec-go/lib/linux_amd64

# 本地编译产物与运行依赖（见 Makefile: make dist）
COPY dist/bin/ /app/bin/
COPY dist/models/ /app/models/
COPY dist/web/ /app/web/
COPY dist/lib/ort/lib/ /app/lib/ort/lib/
COPY dist/third_party/zvec-go/lib/linux_amd64/ /app/third_party/zvec-go/lib/linux_amd64/
COPY dist/data/ /app/data/

ENV ORT_LIB=/app/lib/ort/lib/libonnxruntime.so \
    IMGSRCH_GO_ROOT=/app \
    IMGSRCH_WEB_HOST=0.0.0.0 \
    IMGSRCH_WEB_PORT=8787 \
    LD_LIBRARY_PATH=/app/lib/ort/lib:/app/third_party/zvec-go/lib/linux_amd64
EXPOSE 8787

# imgsrch info 在库被其他进程占用时也会成功（图片数来自 manifest）。
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD /app/bin/imgsrch info >/dev/null || exit 1

ENTRYPOINT ["/app/bin/imgsrch-web"]
