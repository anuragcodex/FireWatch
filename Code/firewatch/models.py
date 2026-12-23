"""Stage-1 detector: a pretrained CNN that outputs a smoke-score MAP, trained with frame labels only.

Most FIgLib fires have only a frame-level label (smoke / no smoke). We use multiple-instance learning:
the backbone gives a coarse grid of locations, a 1x1 conv scores each location, and the frame score is
a soft maximum over locations. The location map is then used for the heat-map, the candidate box and
the persistence check, without needing box labels.

Extra input channels (previous frames, memory reference, difference images) are handled by timm's
`in_chans`, which adapts the pretrained first-layer weights.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmokeMapNet(nn.Module):
    def __init__(self, backbone: str = "resnet34", in_chans: int = 3, pretrained: bool = True, pool_temp: float = 4.0):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=in_chans,
                                          features_only=True, out_indices=(-1,))
        ch = self.backbone.feature_info.channels()[-1]
        self.head = nn.Sequential(nn.Conv2d(ch, 256, 1), nn.ReLU(inplace=True), nn.Dropout2d(0.1), nn.Conv2d(256, 1, 1))
        self.pool_temp = pool_temp

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (x - 0.45) / 0.225  # roughly ImageNet statistics, applied to every stacked view
        feat = self.backbone(x)[-1]
        logit_map = self.head(feat)[:, 0]                       # B x h x w
        flat = logit_map.flatten(1)
        # log-sum-exp pooling: between mean (temp->0) and max (temp->inf)
        r = self.pool_temp
        frame_logit = (torch.logsumexp(r * flat, dim=1) - torch.log(torch.tensor(flat.shape[1], dtype=flat.dtype,
                                                                                   device=flat.device))) / r
        return frame_logit, logit_map


def map_to_box(prob_map: torch.Tensor | "np.ndarray", image_wh: tuple[int, int], thr: float = 0.5):
    """Bounding box (x0, y0, x1, y1) in image pixels around map cells above thr (or the max cell)."""
    import numpy as np
    m = prob_map.detach().cpu().numpy() if isinstance(prob_map, torch.Tensor) else np.asarray(prob_map)
    h, w = m.shape
    ys, xs = np.where(m >= thr)
    if len(xs) == 0:
        y, x = np.unravel_index(int(m.argmax()), m.shape)
        ys, xs = np.array([y]), np.array([x])
    sx, sy = image_wh[0] / w, image_wh[1] / h
    return int(xs.min() * sx), int(ys.min() * sy), int((xs.max() + 1) * sx), int((ys.max() + 1) * sy)


def upsample_map(logit_map: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(logit_map[:, None], size=size_hw, mode="bilinear", align_corners=False)[:, 0]
