"""FCOS (anchor-free one-stage detector) on a MobileNetV3-Large + FPN backbone.

Why this architecture
* One class ("figure") and large objects: a light one-stage detector is enough, and FCOS has no
  anchor boxes to tune for the very wide and very tall figures of these pages.
* MobileNetV3 + a 128-channel FPN keeps the model at ~6 M parameters: ~0.1 s per page on a laptop
  CPU, the deployment target of the RAG app (and the same family used on edge devices).
* `pretrained_backbone=True` starts from ImageNet weights (downloaded by torchvision). The results
  in docs/detector.md were trained from scratch: the training machine had no access to the weight
  download, so the synthetic pages are the only pretraining. Re-running with ImageNet weights is a
  one-flag experiment (`--imagenet`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

from detector.pages import LONG_SIDE


@dataclass
class ModelConfig:
    image_size: int = LONG_SIDE  # longer side in pixels; pages are rendered to this size
    fpn_channels: int = 128
    returned_stages: tuple[int, ...] = (3, 4, 5)  # MobileNetV3 stages with stride 8, 16, 32
    pretrained_backbone: bool = False
    score_thresh: float = 0.05  # low on purpose: the operating threshold is chosen on validation data
    nms_thresh: float = 0.5
    detections_per_img: int = 30

    def to_dict(self) -> dict:
        return asdict(self) | {"returned_stages": list(self.returned_stages)}


def mobilenet_fpn(cfg: ModelConfig) -> BackboneWithFPN:
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if cfg.pretrained_backbone else None
    # Regular (trainable) BatchNorm: torchvision's detection helpers freeze BN, which only makes
    # sense with pretrained statistics.
    features = mobilenet_v3_large(weights=weights, norm_layer=nn.BatchNorm2d).features
    stage_indices = [0] + [i for i, b in enumerate(features) if getattr(b, "_is_cn", False)] + [len(features) - 1]
    return_layers = {str(stage_indices[k]): str(v) for v, k in enumerate(cfg.returned_stages)}
    in_channels = [features[stage_indices[k]].out_channels for k in cfg.returned_stages]
    return BackboneWithFPN(features, return_layers, in_channels, cfg.fpn_channels, extra_blocks=LastLevelMaxPool())


def build_model(cfg: ModelConfig | None = None) -> FCOS:
    cfg = cfg or ModelConfig()
    backbone = mobilenet_fpn(cfg)
    with torch.no_grad():
        levels = backbone(torch.zeros(1, 3, 64, 64))
    strides = [64 // f.shape[-1] for f in levels.values()]  # 8, 16, 32, 64
    # FCOS uses one "anchor" point per location; its size sets the regression range of each level
    anchors = AnchorGenerator(tuple((s,) for s in strides), ((1.0,),) * len(strides))
    return FCOS(
        backbone,
        num_classes=2,  # background + figure
        min_size=cfg.image_size,
        max_size=cfg.image_size,  # pages arrive at image_size, so the internal resize is a no-op
        anchor_generator=anchors,
        score_thresh=cfg.score_thresh,
        nms_thresh=cfg.nms_thresh,
        detections_per_img=cfg.detections_per_img,
        topk_candidates=200,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
