# 本地打包 + 组装镜像（容器内不编译）。
#
#   make             # = make dist：本机编译 imgsrch/imgsrch-web 并把运行依赖摊到 dist/
#   make image       # dist + docker build（IMG=imgsrch-go:0.1.0 可改）
#   make db          # (重新)生成 dist/data 里的样例向量库；REBUILD=1 强制重建
#   make clean       # 删除 dist/
#
# 要求：本机 glibc 与运行镜像兼容（ubuntu 24.04 自带 glibc 2.39）；
# 镜像只 COPY dist/，所以构建上下文不需要源码（见 .dockerignore）。

SHELL := /bin/bash
ROOT  := $(CURDIR)
DIST  := $(ROOT)/dist
IMG   ?= imgsrch-go:0.1.0

SAMPLES  := $(ROOT)/.docker_data/samples
ORT_LIB  := $(ROOT)/lib/ort/lib/libonnxruntime.so
ZVEC_LIB := $(ROOT)/third_party/zvec-go/lib/linux_amd64/libzvec_c_api.so

export CGO_ENABLED := 1
# $ORIGIN：二进制即使在未设置 LD_LIBRARY_PATH 时也能找到 zvec 的 C 库。
RPATH := -Wl,-rpath,$$ORIGIN/../third_party/zvec-go/lib/linux_amd64
GO_BUILD := go build -trimpath -ldflags="-s -w -extldflags $(RPATH)"

.PHONY: all help bins assets dist db image clean

all: dist
	@true

help:
	@grep -E '^#( |$$)' $(MAKEFILE_LIST) | sed 's/^# \{0,1\}//'

# ---------- 1. 本机编译 ----------
bins:
	@mkdir -p $(DIST)/bin
	@echo "==> 编译（本机 glibc `ldd --version | head -1 | awk '{print $$NF}'`）"
	$(GO_BUILD) -o $(DIST)/bin/imgsrch ./cmd/imgsrch
	$(GO_BUILD) -o $(DIST)/bin/imgsrch-web ./cmd/imgsrch-web

# ---------- 2. 收集运行依赖 ----------
assets:
	@echo "==> 收集运行依赖"
	[ -f $(ORT_LIB) ] || { echo "缺少 $(ORT_LIB)" >&2; exit 1; }
	[ -f $(ZVEC_LIB) ] || { echo "缺少 $(ZVEC_LIB)" >&2; exit 1; }
	mkdir -p $(DIST)/models $(DIST)/web $(DIST)/lib/ort/lib \
	         $(DIST)/third_party/zvec-go/lib/linux_amd64 $(DIST)/data
	cp -a $(ROOT)/models/. $(DIST)/models/
	cp -a $(ROOT)/web/. $(DIST)/web/
	cp -a $(ZVEC_LIB) $(DIST)/third_party/zvec-go/lib/linux_amd64/
	cp -a `readlink -f $(ORT_LIB)` $(DIST)/lib/ort/lib/
	ln -sf `basename \`readlink -f $(ORT_LIB)\`` $(DIST)/lib/ort/lib/libonnxruntime.so.1
	ln -sf libonnxruntime.so.1 $(DIST)/lib/ort/lib/libonnxruntime.so

dist: bins assets db
	@echo "==> dist/ 就绪（`du -sh $(DIST) | cut -f1`）：docker build -t $(IMG) ."

# ---------- 3. 样例向量库（镜像内置，可直接搜/上传追加） ----------
db:
	@mkdir -p $(DIST)/data
	@if [ -f "$(DIST)/data/build/manifest.json" ] && [ "$(REBUILD)" != "1" ]; then \
		echo "==> 样例库：沿用 dist/data/build（REBUILD=1 可强制重建）"; \
	else \
		echo "==> 样例库：用样例图重新生成（约 30-60s）"; \
		rm -rf "$(DIST)/data/build" "$(DIST)/data/samples"; \
		mkdir -p "$(DIST)/data/samples"; \
		cp -a "$(SAMPLES)/." "$(DIST)/data/samples/"; \
		ORT_LIB="$(ORT_LIB)" IMGSRCH_GO_DATA="$(DIST)/data" IMGSRCH_GO_ROOT="$(ROOT)" \
			"$(DIST)/bin/imgsrch" build "$(SAMPLES)/native"; \
	fi
	@if [ -d "$(SAMPLES)/native" ] && [ ! -d "$(DIST)/data/samples/native" ]; then \
		mkdir -p "$(DIST)/data/samples"; cp -a "$(SAMPLES)/." "$(DIST)/data/samples/"; \
	fi

# ---------- 4. 组装镜像 ----------
image: dist
	docker build -t $(IMG) .

clean:
	rm -rf $(DIST)
