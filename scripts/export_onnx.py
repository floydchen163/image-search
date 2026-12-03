"""导出 ONNX 模型（用 image-search 的 Python 环境运行）：
- DINOv3 ViT-S/16 -> dinov3-vits16.onnx   输入 pixel_values [N,3,224,224] (RGB, mean/std 归一化)，输出 CLS 特征 [N,384]
- YOLO11n         -> yolo11n.onnx         输入 images [N,3,640,640] (RGB, /255)，输出 [N,84,8400]
用法：/home/cxf/image-search/.venv/bin/python scripts/export_onnx.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent
PY_SRC = HERE.parent / "image-search" / "data" / "models"  # 复用 Python 版已下载的权重
OUT = HERE / "models"
OUT.mkdir(parents=True, exist_ok=True)


def export_dinov3() -> None:
    sys.path.insert(0, str(PY_SRC.parent.parent.parent / "image-search"))
    from transformers import AutoModel

    model = AutoModel.from_pretrained(str(PY_SRC / "dinov3-vits16"), attn_implementation="sdpa")
    model.eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            out = self.m(pixel_values=pixel_values)
            return torch.nn.functional.normalize(out.last_hidden_state[:, 0, :], p=2, dim=-1)

    dummy = torch.zeros(1, 3, 224, 224)
    dst = OUT / "dinov3-vits16.onnx"
    torch.onnx.export(
        Wrapper(model), (dummy,), str(dst),
        input_names=["pixel_values"], output_names=["cls_emb"],
        dynamic_axes={"pixel_values": {0: "batch"}, "cls_emb": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    print(f"DINOv3 -> {dst} ({dst.stat().st_size/1e6:.1f}MB)")


def export_yolo() -> None:
    from ultralytics import YOLO

    m = YOLO(str(PY_SRC / "yolo11n.pt"))
    path = m.export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False)
    dst = OUT / "yolo11n.onnx"
    shutil.move(path, dst)
    print(f"YOLO11n -> {dst} ({dst.stat().st_size/1e6:.1f}MB)")


if __name__ == "__main__":
    export_dinov3()
    export_yolo()
