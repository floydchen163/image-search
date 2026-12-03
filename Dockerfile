# syntax=docker/dockerfile:1
# 以图搜图（Go）：YOLO(ONNX) + DINOv3(ONNX) + zvec(Go SDK) + net/http Web
# 构建：docker build -t imgsrch-go:0.1.0 .
# 运行：docker run -d -p 8787:8787 imgsrch-go:0.1.0   （镜像内置样例库，可直接搜）
#       挂载自有数据：-v $PWD/data:/app/data（需先在本机 ./bin/imgsrch build）

# ---- 构建阶段：golang（cgo，需要 gcc）----
FROM docker.m.daocloud.io/library/golang:1.26 AS build
WORKDIR /src
ENV GOPROXY=https://goproxy.cn,https://proxy.golang.org,direct \
    CGO_ENABLED=1 \
    CGO_CFLAGS=-O2 CGO_LDFLAGS=-O2 \
    GOTOOLCHAIN=local
COPY go.mod go.sum ./
COPY third_party ./third_party
RUN go mod download
COPY . .
RUN go build -trimpath -ldflags="-s -w" -o /out/imgsrch ./cmd/imgsrch \
 && go build -trimpath -ldflags="-s -w" -o /out/imgsrch-web ./cmd/imgsrch-web

# ---- 阶段二：在构建器里把样例库预先建好（build 时才会把 manifest 的 src_path 写成 /src/...）----
FROM build AS builddb
ENV ORT_LIB=/src/lib/ort/lib/libonnxruntime.so IMGSRCH_GO_ROOT=/src IMGSRCH_GO_MODELS=/src/models
COPY .docker_data/samples ./data/samples
RUN /out/imgsrch build /src/data/samples/native >/dev/null

# ---- 运行阶段：ubuntu（glibc + libstdc++/libgcc，ONNX Runtime 需要）----
FROM docker.m.daocloud.io/library/ubuntu:24.04
WORKDIR /app
RUN mkdir -p /app/bin /app/lib/ort/lib /app/web /app/data \
             /app/models /app/third_party/zvec-go/lib/linux_amd64
COPY --from=build /out/imgsrch /app/bin/imgsrch
COPY --from=build /out/imgsrch-web /app/bin/imgsrch-web
# ONNX Runtime + zvec C API（只需 .so.1 实体 + 链接名；zvec 通过 rpath 从 /app/third_party 解析）
COPY lib/ort/lib/libonnxruntime.so.1.32.0 /app/lib/ort/lib/libonnxruntime.so.1.32.0
COPY third_party/zvec-go/lib/linux_amd64/libzvec_c_api.so /app/third_party/zvec-go/lib/linux_amd64/
RUN ln -s libonnxruntime.so.1.32.0 /app/lib/ort/lib/libonnxruntime.so.1 \
 && ln -s libonnxruntime.so.1 /app/lib/ort/lib/libonnxruntime.so
COPY models/ /app/models/
COPY web/ /app/web/
COPY .docker_data/samples /app/data/samples
COPY --from=builddb /src/data/build /app/data/build
ENV ORT_LIB=/app/lib/ort/lib/libonnxruntime.so \
    IMGSRCH_GO_ROOT=/app \
    IMGSRCH_WEB_HOST=0.0.0.0 \
    IMGSRCH_WEB_PORT=8787 \
    LD_LIBRARY_PATH=/app/lib/ort/lib:/app/third_party/zvec-go/lib/linux_amd64
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD /app/bin/imgsrch info >/dev/null || exit 1
ENTRYPOINT ["/app/bin/imgsrch-web"]
