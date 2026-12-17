"""Export a checkpoint to ONNX, check it against PyTorch, and benchmark CPU latency.

    python -m detector.export --ckpt runs/finetune/best.pt --threshold-from runs/finetune/best.pt

Writes
* models/figure_detector.onnx  – the full detector: normalisation, backbone, FCOS head and NMS in
  one graph; input `image` float32 [3, H, W] in 0–1, outputs `boxes` [N, 4] (pixels), `scores`
  [N], `labels` [N];
* models/figure_detector.json  – what the app needs to run it (input size, operating threshold
  chosen on validation data, training data, checkpoint hash) plus the parity and latency results.

The RAG app loads only these two files, through onnxruntime: no PyTorch in the serving image,
the same split as a Triton / ONNX Runtime deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from detector.data import ROOT, read_manifest
from detector.model import ModelConfig, build_model, count_parameters

MODELS = ROOT / "models"


def load_checkpoint(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**{**ckpt["config"], "returned_stages": tuple(ckpt["config"]["returned_stages"])})
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg, ckpt


def page_tensor(row: dict) -> torch.Tensor:
    from PIL import Image

    img = Image.open(ROOT / row["image"]).convert("RGB")
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


def export(model, out: Path, sample: torch.Tensor) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        ([sample],),
        str(out),
        input_names=["image"],
        output_names=["boxes", "scores", "labels"],
        dynamic_axes={"image": {1: "height", 2: "width"}, "boxes": {0: "n"}, "scores": {0: "n"}, "labels": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )


def parity(model, session, rows: list[dict], threshold: float) -> dict:
    """PyTorch vs ONNX Runtime on the same pages: each kept PyTorch box is paired with the ONNX box
    of highest IoU (NMS order can differ when scores tie), then coordinates and scores are compared."""
    from eval.figure_eval import iou

    max_box, max_score, n_boxes, mismatched = 0.0, 0.0, 0, 0
    for row in rows:
        x = page_tensor(row)
        with torch.no_grad():
            ref = model([x])[0]
        boxes, scores, _ = session.run(None, {"image": x.numpy()})
        t_boxes = ref["boxes"].numpy()[(ref["scores"] >= threshold).numpy()]
        t_scores = ref["scores"].numpy()[(ref["scores"] >= threshold).numpy()]
        o_boxes, o_scores = boxes[scores >= threshold], scores[scores >= threshold]
        if len(t_boxes) != len(o_boxes):
            mismatched += 1
        for tb, ts in zip(t_boxes, t_scores, strict=True):
            if not len(o_boxes):
                break
            j = max(range(len(o_boxes)), key=lambda k: iou(list(tb), list(o_boxes[k])))
            max_box = max(max_box, float(np.abs(tb - o_boxes[j]).max()))
            max_score = max(max_score, float(abs(ts - o_scores[j])))
            n_boxes += 1
    return {"pages": len(rows), "boxes": n_boxes, "pages_with_different_box_count": mismatched,
            "max_box_diff_px": round(max_box, 4), "max_score_diff": round(max_score, 6)}  # fmt: skip


def latency(fn, x, runs: int = 30, warmup: int = 3) -> dict:
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return {"median_ms": round(statistics.median(times), 1), "p90_ms": round(times[int(0.9 * len(times)) - 1], 1)}


def main() -> None:
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description="Export the detector to ONNX, check parity, benchmark latency.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="operating score threshold (default: from the checkpoint's validation)",
    )
    parser.add_argument("--select", default="real-val", help="validation set whose best-F1 threshold is used")
    parser.add_argument("--out", type=Path, default=MODELS / "figure_detector.onnx")
    args = parser.parse_args()

    model, cfg, ckpt = load_checkpoint(args.ckpt)
    threshold = args.threshold if args.threshold is not None else ckpt["val"][args.select]["threshold"]
    val_rows = read_manifest(ROOT / "data" / "real_val.jsonl")
    export(model, args.out, page_tensor(val_rows[0]))

    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    par = parity(model, session, val_rows, threshold)

    x = page_tensor(val_rows[0])
    torch.set_num_threads(1)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s1 = ort.InferenceSession(str(args.out), so, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        lat = {
            "input": list(x.shape),
            "pytorch_1_thread": latency(lambda t: model([t]), x),
            "onnxruntime_1_thread": latency(lambda t: s1.run(None, {"image": t.numpy()}), x),
        }

    meta = {
        "model": "FCOS + MobileNetV3-Large FPN (128 ch)",
        "parameters": count_parameters(model),
        "onnx_bytes": args.out.stat().st_size,
        "onnx_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()[:16],
        "config": cfg.to_dict(),
        "threshold": threshold,
        "threshold_source": f"best F1 at IoU 0.5 on {args.select} (pseudo-labelled validation pages)",
        "checkpoint": str(args.ckpt),
        "epoch": ckpt["epoch"],
        "val": ckpt["val"],
        "parity_vs_pytorch": par,
        "latency_cpu": lat,
    }
    meta_path = args.out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: meta[k] for k in ("parameters", "onnx_bytes", "threshold", "parity_vs_pytorch", "latency_cpu")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
