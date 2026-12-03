"""对照 Python 版与 Go 版：YOLO 检测类别 + DINOv3 CLS 特征相似度（整图 + 各目标）。
用法：
  go run ./cmd/parity            # 生成 data/parity_go.json
  /home/cxf/image-search/.venv/bin/python scripts/check_parity.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
PY_PROJ = HERE.parent / "image-search"
sys.path.insert(0, str(PY_PROJ))

from PIL import Image  # noqa: E402
from imgsrch.config import SearchConfig  # noqa: E402
from imgsrch.detection import detect  # noqa: E402
from imgsrch.models import load_embedder  # noqa: E402

cfg = SearchConfig()
emb = load_embedder(cfg)
go = json.loads((HERE / "data" / "parity_go.json").read_text())
samples = PY_PROJ / "data" / "samples" / "native"

print(f"{'图片':<12}{'检测数 py/go':<14}{'类别一致':<8}{'最大框误差(px)':<15}{'整图cos':<10}")
for name, g in go.items():
    img = Image.open(samples / name).convert("RGB")
    objs = detect(img, cfg)
    go_objs = g["objs"] or []
    py_cls = [o.class_name for o in objs][:4]
    go_cls = [o["cls"] for o in go_objs][:4]
    box_err = 0.0
    for po, xo in zip(objs[:4], go_objs):
        box_err = max(box_err, max(abs(a - b) for a, b in zip(po.box, xo["box"])))
    py_full = emb.embed_pils([img])[0]
    go_full = np.array(g["embs"][0]["vec"])
    cos_full = float(py_full @ go_full)
    print(f"{name:<12}{len(objs)}/{len(go_objs):<12}"
          f"{'✓' if py_cls == go_cls else '✗':<8}{box_err:<15.1f}{cos_full:<10.4f}")
    print(f"  py:{py_cls}\n  go:{go_cls}")
