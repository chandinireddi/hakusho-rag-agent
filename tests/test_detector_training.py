"""Training side of the detector: synthetic data, augmentation, a short training run, ONNX export.

Skipped unless PyTorch and matplotlib are installed (requirements-train.txt); CI runs them in the
`detector` job with CPU-only PyTorch.
"""

import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from PIL import Image  # noqa: E402

from detector.data import augment, random_crop, read_manifest, write_manifest  # noqa: E402
from detector.synth import generate  # noqa: E402


@pytest.fixture(scope="module")
def synth_rows(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    return generate(4, seed=123, out_dir=out, workers=1)


def test_synthetic_pages_have_boxes_inside_the_image(synth_rows):
    assert sum(len(r["boxes"]) for r in synth_rows) >= 2
    for r in synth_rows:
        w, h = Image.open(r["image"]).size
        assert max(w, h) == 640
        for x0, t, x1, b in r["boxes"]:
            assert 0 <= x0 < x1 <= w and 0 <= t < b <= h


def test_synthetic_generation_is_deterministic(synth_rows, tmp_path):
    again = generate(1, seed=123, out_dir=tmp_path, workers=1)
    assert again[0]["boxes"] == synth_rows[0]["boxes"]


def test_crop_keeps_boxes_consistent():
    img = Image.new("RGB", (640, 452), "white")
    boxes = [[100, 100, 300, 300]]
    for seed in range(20):
        crop, kept = random_crop(img, boxes, random.Random(seed))
        for x0, t, x1, b in kept:
            assert 0 <= x0 < x1 <= crop.size[0] and 0 <= t < b <= crop.size[1]
    out, kept = augment(img, boxes, random.Random(3))
    assert out.size[0] <= 640 and all(len(b) == 4 for b in kept)


def test_short_training_run_and_onnx_export(synth_rows, tmp_path):
    pytest.importorskip("onnxruntime")
    from detector.export import export, load_checkpoint
    from detector.train import main as train_main

    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, synth_rows)
    out = tmp_path / "run"
    train_main(["--train", str(manifest), "--val", str(manifest), "--epochs", "1", "--max-iters-per-epoch", "2",
                "--batch-size", "2", "--workers", "0", "--out", str(out)])  # fmt: skip
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert log[0]["epoch"] == 1 and "loss_classification" in log[0]
    model, _, _ = load_checkpoint(out / "best.pt")

    import numpy as np
    import onnxruntime as ort

    x = torch.rand(3, 452, 640)
    export(model, tmp_path / "m.onnx", x)
    boxes, scores, labels = ort.InferenceSession(str(tmp_path / "m.onnx")).run(None, {"image": x.numpy()})
    assert boxes.shape[1] == 4 and len(scores) == len(labels)
    assert np.isfinite(boxes).all()
    assert read_manifest(manifest)[0]["image"] == synth_rows[0]["image"]
