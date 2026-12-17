"""Learned figure detector: synthetic pretraining → fine-tuning on real pages → held-out evaluation.

Training code (needs PyTorch, see requirements-train.txt). The RAG app itself never imports this
package: it runs the exported ONNX model through `app/figure_detector.py` with onnxruntime.

    python -m detector.data real        # render the 113 real pages, teacher pseudo-labels, splits
    python -m detector.synth --n 2000   # synthetic pages with exact boxes
    python -m detector.train ...        # see docs/detector.md for the full recipe
    python -m detector.export           # ONNX export, parity check, latency benchmark
    python -m eval.detector_eval        # geometry vs learned vs ensemble on the 25 hand-labelled pages
"""
