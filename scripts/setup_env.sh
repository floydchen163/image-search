#!/usr/bin/env bash
# 环境准备：检查/下载 Go 依赖、zvec-go 预编译库、ONNX Runtime、ONNX 模型（国内镜像）。
set -euo pipefail
cd "$(dirname "$0")/.."

GO=${GO:-go}
export GOPROXY=${GOPROXY:-https://goproxy.cn,https://proxy.golang.org,direct}
ZVEC_VER=${ZVEC_VER:-v0.8.0}
ORT_VER=${ORT_VER:-1.32.0}
GHPROXY=${GHPROXY:-https://ghfast.top/}
PY=${PY:-/home/cxf/image-search/.venv/bin/python}

echo "[1/4] Go 模块"
$GO mod download

echo "[2/4] zvec-go + 预编译 C 库（$ZVEC_VER）"
if [ ! -f third_party/zvec-go/lib/linux_amd64/libzvec_c_api.so ]; then
  MOD=$($GO env GOMODCACHE)/github.com/zvec-ai/zvec-go@$ZVEC_VER
  $GO mod download github.com/zvec-ai/zvec-go 2>/dev/null || true
  mkdir -p third_party
  rm -rf third_party/zvec-go
  cp -r "$MOD" third_party/zvec-go
  chmod -R u+w third_party/zvec-go
  $GO mod edit -replace github.com/zvec-ai/zvec-go=./third_party/zvec-go
  $GO mod edit -require github.com/zvec-ai/zvec-go@$ZVEC_VER
fi
if [ ! -f third_party/zvec-go/lib/linux_amd64/libzvec_c_api.so ]; then
  echo "  ! 缺少 libzvec_c_api.so，从 GitHub Release 下载（经 $GHPROXY）"
  TMP=$(mktemp -d)
  curl -fL --retry 3 -o "$TMP/libs.tgz" \
    "${GHPROXY}https://github.com/zvec-ai/zvec-go/releases/download/$ZVEC_VER/zvec-libs-linux-x64.tar.gz"
  tar xzf "$TMP/libs.tgz" -C "$TMP"
  mkdir -p third_party/zvec-go/lib/{include,linux_amd64}
  cp -r "$TMP"/include/zvec third_party/zvec-go/lib/include/
  cp "$TMP"/linux_amd64/libzvec_c_api.so third_party/zvec-go/lib/linux_amd64/
  rm -rf "$TMP"
fi
echo "  已就绪: third_party/zvec-go/lib/linux_amd64/libzvec_c_api.so"

echo "[3/4] ONNX Runtime（$ORT_VER，npmmirror 镜像）"
if [ ! -f lib/ort/lib/libonnxruntime.so ]; then
  TMP=$(mktemp -d)
  curl -fL --retry 3 -o "$TMP/ort.tgz" \
    "https://registry.npmmirror.com/-/binary/onnxruntime/v$ORT_VER/onnxruntime-linux-x64-$ORT_VER.tgz"
  tar xzf "$TMP/ort.tgz" -C "$TMP"
  mkdir -p lib/ort
  cp -r "$TMP/onnxruntime-linux-x64-$ORT_VER"/{include,lib} lib/ort/
  rm -rf "$TMP"
fi
echo "  已就绪: lib/ort/lib/libonnxruntime.so"

echo "[4/4] ONNX 模型"
if [ ! -f models/dinov3-vits16.onnx ] || [ ! -f models/yolo11n.onnx ]; then
  if [ ! -x "$PY" ]; then
    echo "  ! 需要 Python 环境导出 ONNX（默认 $PY），请在 image-search 项目里先装好 torch/ultralytics/onnx："
    echo "    /home/cxf/image-search/scripts/setup_env.sh"
    echo "    /home/cxf/image-search/.venv/bin/python -m pip install onnx"
    exit 1
  fi
  "$PY" scripts/export_onnx.py
fi
echo "  已就绪: models/dinov3-vits16.onnx, models/yolo11n.onnx"

echo
echo "完成。构建并运行："
echo "  go build -o bin/imgsrch ./cmd/imgsrch && ./bin/imgsrch build && ./bin/imgsrch search data/samples/query.jpg"
