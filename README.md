# 以图搜图（Go 版）：YOLO + DINOv3 + zvec

Python 版 `../image-search` 的 **Go 重写**，技术栈完全在 Go 内完成：

```
YOLO11n (ONNX, onnxruntime) ──► 检测裁图
DINOv3 ViT-S/16 (ONNX)     ──► 384 维 CLS 特征
zvec (zvec-go, CGO)        ──► HNSW 向量检索
net/http                   ──► Web demo
```

## 快速开始

```bash
cd /home/cxf/image-search-go

go build -o bin/imgsrch     ./cmd/imgsrch      # CLI
go build -o bin/imgsrch-web ./cmd/imgsrch-web  # Web

./bin/imgsrch build                    # 建库（默认 ../image-search/data/samples/native）
./bin/imgsrch upload a.jpg b.jpg       # 上传/新增图片追加入库（image_id 基于内容哈希）
./bin/imgsrch info
./bin/imgsrch search <图片> [--topk 12] [--json]
./bin/imgsrch search --ids <image_id>  # 库内图片搜相似（排除自身）
./bin/imgsrch eval                     # 检索自检

./bin/imgsrch-web                      # Web: http://127.0.0.1:8787 （IMGSRCH_WEB_PORT 可改端口）
```

> 注意：ONNX 会话不能跨进程共享，`imgsrch-web` 与 `imgsrch` 命令行不要同时高频跑建库。

## Docker

```bash
docker build -t imgsrch-go:0.1.0 .          # 两阶段：golang 编译 → ubuntu 运行
docker run -d -p 8787:8787 --name imgsrch imgsrch-go:0.1.0
# 浏览器打开 http://127.0.0.1:8787 （镜像内置 132 张样例图的向量库，可直接搜/上传追加）
```

- 运行时依赖：ubuntu 24.04 自带的 glibc + libstdc++/libgcc（ONNX Runtime 需要）；
  `libonnxruntime.so` 与 `libzvec_c_api.so` 均打包进镜像，`ENTRYPOINT` 直接自包含运行。
- 镜像内容：Go 二进制（cgo，-trimpath）、两个 ONNX 模型、样例图片与预建库、前端页面。
- 镜像大小约 **471MB**（其中模型 93MB、zvec 40MB、ORT 34MB、ubuntu 基础 ~88MB）。
- 换数据：`-v /path/to/data:/app/data`。该目录需是本机 `./bin/imgsrch build` 生成的（zvec 目录不能跨版本混用）。
- 健康检查：容器内执行 `/app/bin/imgsrch info`，失败即 unhealthy。
- 国内拉基础镜像：内部 Harbor（`192.168.10.31/x86/alpine` 等）或 Docker Hub 代理
  `docker.m.daocloud.io`（Dockerfile 里已用代理前缀）。

## 组成

| 层 | 实现 | 说明 |
|---|---|---|
| 图像解码/缩放 | `internal/vision` | 复刻 PIL(双线性) 与 OpenCV `INTER_LINEAR`；YOLO 输入用 BGR（ultralytics 语义） |
| 推理 | `internal/infer` | `onnxruntime_go` 动态 batch 会话；YOLO 解码 + 按类 NMS |
| 向量库 | `internal/store` | `github.com/zvec-ai/zvec-go`（cgo），HNSW + cosine，标量字段过滤；检索端只读打开 |
| 检索 | `internal/engine` | 目标级建库 + 多目标融合 + 图片聚合，按 `best_sim` 排序（保证 topk=1 即全量排序第一名） |
| 建库 | `internal/buildpipe` | 检测→裁图→特征→写入 + manifest/缩略图 |
| Web | `cmd/imgsrch-web` | 查询检索 / **上传图片入库** / 按 ID 检索 / 库列表 / 网页建库进度 |

### 网页「上传图片入库」

左栏「建库」里的 **上传图片入库** 按钮：可多选图片，前端 `POST /api/upload`（multipart `files`），
服务端把文件落到 `data/uploads/`（文件名加内容短哈希，避免同名覆盖），再对每张图做
YOLO 检测 + DINOv3 特征，**追加**写入 zvec 库和 manifest。库为空时自动初始化。
上传的图片立刻出现在「库内图片」里、也能被"按 ID 找相似"命中。
上传结果与 `imgsrch upload <图片...>` 命令一致。

### 同一图片不重复提取/存储

建库和上传都会对图片内容算指纹（原始字节 SHA-256，记录在 manifest 的 `digest` 字段），
**同一张图无论文件名、路径、来源，特征只提取一次、只存一份**：

- 同一批（目录 / 多选上传）里内容重复的图片只处理第一份；被跳过的数量与文件名在结果
  `skipped` / `skipped_names` 里（CLI 会打印，网页建库完成后也会提示）。
- 与库内已有图片内容相同的图片直接跳过，不再重复推理、不再写重复向量。
  因此 `imgsrch build --append` 重跑同一目录会秒级完成（全部命中跳过）。

## 模型与依赖（已就绪）

- `models/yolo11n.onnx`、`models/dinov3-vits16.onnx` —— 由 `scripts/export_onnx.py` 从
  `../image-search` 的权重导出（复用 Python 环境，见下）。
- `lib/ort/lib/libonnxruntime.so`（1.32.0）、`lib/ort/include` —— ONNX Runtime C API。
- `third_party/zvec-go` —— zvec-go 源码 + 平台预编译库（`third_party/zvec-go/lib/linux_amd64/libzvec_c_api.so`），
  通过 `go.mod` 的 `replace` 引入；**无需**单独安装 zvec。

### 重新导出 ONNX

```bash
/home/cxf/image-search/.venv/bin/python scripts/export_onnx.py
```

### 依赖国内下载（脚本内已固定镜像）

- zvec-go 预编译库：GitHub Release → `ghfast.top` 代理
- ONNX Runtime：`registry.npmmirror.com/-/binary/onnxruntime`
- Go 模块：`GOPROXY=https://goproxy.cn`

## 实测（本机 8 核 CPU，无 GPU）

| 项 | Go 版 | Python 版对照 |
|---|---|---|
| 建库 132 图 | 558 向量 / ~33s | 588 向量 / ~40s |
| 尺寸变体查询 Top-1 | **7/7** | 7/7 |
| 目标裁图 → 母图 Top-3 | **15/15** | 14/14 |
| 单张检索 | ~0.35s | ~0.35s |
| Web 端口 | 8787 | 8686 |

> 向量数 558 vs 588：Go 版做了按类 NMS（Ultralytics py 对低置信度重复框更宽松），检出目标略少；检索效果不受影响。

## 与 Python 版的对齐情况

- **特征**：同一 ONNX + 不同 JPEG 解码器（Go stdlib vs OpenCV），整图 CLS 余弦 ≈ 0.92-0.97；
  检索排序与召回完全一致。
- **检测**：bus/zidane 两类场景框级误差 ≤ 32px、类别完全一致；airport/boats 的离群检测（clock 大框 / 远景）属 0.25 阈值附近抖动。
- **预处理**：YOLO 输入严格 BGR + cv2 式双线性；DINOv3 输入 PIL 式双线性 + ImageNet 均值方差。
- **score 语义**：zvec 返回余弦距离，内部统一换算成相似度 `sim = 1 - distance`。
- **排序**：结果按 `best_sim`（任一查询向量与图片的最高相似度）降序排列；`score` 为多目标融合加权总分，
  仅供展示。每个查询向量的候选池至少 512 条（不超过库规模），避免 topk 很小时漏掉近邻，
  因此 `topk=1` 返回的就是大 topk 排序后的第一名。

## 目录

```
cmd/imgsrch/           CLI
cmd/imgsrch-web/       Web 服务
internal/config/       路径与超参（IMGSRCH_* 环境变量）
internal/vision/       解码、缩放（PIL/OpenCV 语义）、letterbox、归一化、裁图、存图
internal/infer/        ONNX 会话、YOLO 解码/NMS、DINOv3 CLS 特征、COCO 类名
internal/store/        zvec 写/读封装、ResolveMedia
internal/engine/       多目标融合检索、按 ID 检索
internal/buildpipe/    建库流程与 manifest
models/                ONNX 模型
lib/ort/               onnxruntime 头文件与 .so
third_party/zvec-go/   zvec-go（含预编译 C 库）
web/index.html         前端（与 Python 版一致）
data/                  建库产物（build/zvec、缩略图、裁图、manifest.json）
scripts/export_onnx.py ONNX 导出脚本（用 Python 环境跑）
scripts/setup_env.sh   环境准备与下载说明
```
