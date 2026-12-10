"""Gate G3 Automated Full-FOV Lightweight 3D & 2.5D Early-Only Lesion Segmenters (V4).

Implements matched segmentation comparator matrix (V4 Section 5.3):
  - S0b: Whole-FOV pre+early PE threshold + automatic morphological foreground + largest component
  - S1:  Lightweight 2.5D U-Net (3-slice axial stack [z-1, z, z+1] -> full 3D volume)
  - S2:  Standard z-score normalized 3D Residual U-Net (parameter-matched)
  - S3:  Common-gain-invariant 3D Residual U-Net (exact same architecture & budget as S2)
  - S4:  Coherent multi-seed + MC-dropout probabilistic 3D ensemble (K coherent masks)
  - S6:  Separately authorized full-phase 6-channel 3D Residual U-Net comparator

ZERO oracle ROI, ZERO ground-truth component selection, ZERO delayed channels in S0b..S4!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_opening, label as cc_label

from onco_adapt.models.invariant_representation_v4 import (
    build_gain_invariant_early_channels,
    compute_image_derived_breast_foreground,
)


def whole_fov_pe_threshold_baseline(
    pre: np.ndarray,
    early: np.ndarray,
    spacing_dhw_mm: Tuple[float, float, float],
    pe_thresh: float = 0.70,
    min_vol_cc: float = 0.20,
) -> Dict[str, object]:
    """Fair whole-FOV S0b baseline: strictly pre+early, zero oracle ROI, automatic largest-component rule."""
    ch, anch = build_gain_invariant_early_channels(pre, early, eta=0.05)
    if not anch.valid:
        empty = np.zeros_like(pre, dtype=np.uint8)
        return {"mask": empty, "prob": empty.astype(np.float32), "valid": False, "reason": anch.reason}

    fg = compute_image_derived_breast_foreground(pre, anch.anchor, rel_thresh=0.12)
    pe = ch[3]
    # Soft probability proxy from PE around pe_thresh
    prob = 1.0 / (1.0 + np.exp(-np.clip(3.0 * (pe - pe_thresh), -15.0, 15.0)))
    prob = (prob * fg).astype(np.float32)

    raw_bin = (pe >= pe_thresh) & (fg > 0)
    # Remove 1-voxel salt-and-pepper noise via 3D morphological opening
    opened = binary_opening(raw_bin, iterations=1)
    if not opened.any():
        opened = raw_bin
    labeled, n_cc = cc_label(opened)
    if n_cc == 0:
        return {"mask": np.zeros_like(pre, dtype=np.uint8), "prob": prob, "valid": True, "reason": "empty_detection"}

    voxel_cc = float(np.prod(spacing_dhw_mm)) / 1000.0
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    best_id = int(np.argmax(sizes))
    if sizes[best_id] * voxel_cc < min_vol_cc:
        return {"mask": np.zeros_like(pre, dtype=np.uint8), "prob": prob, "valid": True, "reason": "below_min_vol"}
    mask = (labeled == best_id).astype(np.uint8)
    return {"mask": mask, "prob": prob, "valid": True, "reason": "ok"}


class ResConv3DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.10):
        super().__init__()
        g1 = math.gcd(4, out_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g1, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g1, out_ch)
        self.drop = nn.Dropout3d(p=dropout_p) if dropout_p > 0 else nn.Identity()
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class MultiScaleBottleneck3D(nn.Module):
    """Multi-scale dilated 3D bottleneck giving full-FOV receptive field for heart/chest-wall suppression."""

    def __init__(self, ch: int, dropout_p: float = 0.10):
        super().__init__()
        half = ch // 2
        g = min(4, half)
        self.b1 = nn.Sequential(
            nn.Conv3d(ch, half, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.GroupNorm(g, half),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv3d(ch, ch - half, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(min(4, ch - half), ch - half),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Dropout3d(p=dropout_p) if dropout_p > 0 else nn.Identity(),
            nn.Conv3d(ch, ch, kernel_size=1, bias=False),
            nn.GroupNorm(min(4, ch), ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x)], dim=1)
        return F.silu(x + self.fuse(h))


class Lightweight3DUNetV4(nn.Module):
    """Lightweight 3-level Residual 3D U-Net + Multi-Scale Dilated Full-FOV Bottleneck (~590K params)."""

    def __init__(self, in_channels: int = 4, base_ch: int = 12, dropout_p: float = 0.10):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.enc1 = ResConv3DBlock(in_channels, c1, dropout_p=0.0)
        self.enc2 = ResConv3DBlock(c1, c2, dropout_p=dropout_p * 0.5)
        self.enc3 = ResConv3DBlock(c2, c3, dropout_p=dropout_p)
        self.bot = nn.Sequential(
            ResConv3DBlock(c3, c4, dropout_p=dropout_p),
            MultiScaleBottleneck3D(c4, dropout_p=dropout_p),
        )

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResConv3DBlock(c3 * 2, c3, dropout_p=dropout_p)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResConv3DBlock(c2 * 2, c2, dropout_p=dropout_p * 0.5)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResConv3DBlock(c1 * 2, c1, dropout_p=0.0)

        self.head = nn.Conv3d(c1, 1, kernel_size=1)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bot(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class ResConv2DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.10):
        super().__init__()
        g = math.gcd(4, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.drop = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class Lightweight25DUNetV4(nn.Module):
    """Strong matched S1 2.5D U-Net comparator: 3-slice stack [z-1, z, z+1] across C channels -> center slice."""

    def __init__(self, in_channels: int = 4, base_ch: int = 20, dropout_p: float = 0.10):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.enc1 = ResConv2DBlock(in_channels * 3, c1, dropout_p=0.0)
        self.enc2 = ResConv2DBlock(c1, c2, dropout_p=dropout_p * 0.5)
        self.enc3 = ResConv2DBlock(c2, c3, dropout_p=dropout_p)
        self.bot = ResConv2DBlock(c3, c4, dropout_p=dropout_p)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResConv2DBlock(c3 * 2, c3, dropout_p=dropout_p)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResConv2DBlock(c2 * 2, c2, dropout_p=dropout_p * 0.5)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResConv2DBlock(c1 * 2, c1, dropout_p=0.0)
        self.head = nn.Conv2d(c1, 1, kernel_size=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x_3d: torch.Tensor) -> torch.Tensor:
        # x_3d: [B, C, D, H, W] -> build 3-slice context for every z in 0..D-1
        bsz, ch, d, h, w = x_3d.shape
        x_pad = F.pad(x_3d, (0, 0, 0, 0, 1, 1), mode="replicate")
        s_prev = x_pad[:, :, 0:d]
        s_curr = x_pad[:, :, 1:d + 1]
        s_next = x_pad[:, :, 2:d + 2]
        x25 = torch.cat([s_prev, s_curr, s_next], dim=1)  # [B, 3C, D, H, W]
        x25 = x25.permute(0, 2, 1, 3, 4).reshape(bsz * d, ch * 3, h, w)

        e1 = self.enc1(x25)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bot(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.head(d1)  # [B*D, 1, H, W]
        return out.reshape(bsz, d, 1, h, w).permute(0, 2, 1, 3, 4)


class DiceBCELossV4(nn.Module):
    """Balanced soft Dice + positive-weighted BCE loss robust to small breast lesions."""

    def __init__(self, pos_weight: float = 4.0, smooth: float = 1.0):
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3, 4)
        inter = (probs * target).sum(dim=dims)
        denom = probs.sum(dim=dims) + target.sum(dim=dims)
        dice_loss = 1.0 - ((2.0 * inter + self.smooth) / (denom + self.smooth)).mean()
        return 0.65 * dice_loss + 0.35 * bce


def postprocess_predicted_mask(
    prob: np.ndarray,
    spacing_dhw_mm: Tuple[float, float, float],
    threshold: float = 0.50,
    min_component_cc: float = 0.08,
) -> np.ndarray:
    """Automatic, reference-free postprocessing (filters sub-0.08 cc noise specks; NEVER uses ground truth!)."""
    raw = (prob >= float(threshold))
    if not raw.any():
        return np.zeros_like(prob, dtype=np.uint8)
    labeled, n_cc = cc_label(raw)
    if n_cc == 0:
        return np.zeros_like(prob, dtype=np.uint8)
    voxel_cc = float(np.prod(spacing_dhw_mm)) / 1000.0
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    keep = np.where(sizes * voxel_cc >= min_component_cc)[0]
    if len(keep) == 0:
        # Retain single largest component if its peak probability is strong (>= threshold + 0.15)
        best = int(np.argmax(sizes))
        if float(prob[labeled == best].max()) >= min(0.95, float(threshold) + 0.15):
            return (labeled == best).astype(np.uint8)
        return np.zeros_like(prob, dtype=np.uint8)
    return np.isin(labeled, keep).astype(np.uint8)


def _enable_mc_dropout(model: nn.Module) -> None:
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


@torch.no_grad()
def predict_coherent_mask_samples(
    models: Sequence[nn.Module],
    x_4ch: np.ndarray,
    spacing_dhw_mm: Tuple[float, float, float],
    device: torch.device,
    mc_per_model: int = 3,
    threshold: float = 0.50,
    base_seed: int = 2026,
    net_grid_dhw: Optional[Tuple[int, int, int]] = (32, 96, 96),
) -> Dict[str, object]:
    """Generate K = len(models) * mc_per_model coherent 3D probability & binary mask samples.

    If `net_grid_dhw` is set and smaller than input spatial shape, runs the network at `net_grid_dhw`
    and trilinearly upsamples predicted probabilities back onto the exact input canonical grid.
    """
    orig_dhw = tuple(int(s) for s in x_4ch.shape[1:])
    xt_full = torch.from_numpy(x_4ch[None].astype(np.float32)).to(device)
    need_resize = (
        net_grid_dhw is not None
        and orig_dhw != tuple(net_grid_dhw)
        and all(o >= n for o, n in zip(orig_dhw, net_grid_dhw))
    )
    xt = F.interpolate(xt_full, size=net_grid_dhw, mode="trilinear", align_corners=False) if need_resize else xt_full

    def _run_prob(net_m: nn.Module) -> np.ndarray:
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            lg = net_m(xt)
            pr = torch.sigmoid(lg)
            if need_resize:
                pr = F.interpolate(pr, size=orig_dhw, mode="trilinear", align_corners=False)
        return pr[0, 0].float().cpu().numpy()

    prob_samples: List[np.ndarray] = []
    mask_samples: List[np.ndarray] = []

    for m_idx, net in enumerate(models):
        # Pass 0: deterministic eval pass for this ensemble member
        net.eval()
        p0 = _run_prob(net)
        prob_samples.append(p0)
        mask_samples.append(postprocess_predicted_mask(p0, spacing_dhw_mm, threshold=threshold))

        # Additional coherent MC-dropout passes (if mc_per_model > 1)
        if mc_per_model > 1:
            _enable_mc_dropout(net)
            for k in range(1, mc_per_model):
                torch.manual_seed(base_seed + 100 * m_idx + k)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(base_seed + 100 * m_idx + k)
                pk = _run_prob(net)
                prob_samples.append(pk)
                mask_samples.append(postprocess_predicted_mask(pk, spacing_dhw_mm, threshold=threshold))
            net.eval()

    probs_arr = np.stack(prob_samples, axis=0)   # [K, D, H, W]
    masks_arr = np.stack(mask_samples, axis=0)   # [K, D, H, W] uint8
    mean_prob = probs_arr.mean(axis=0).astype(np.float32)
    consensus_mask = postprocess_predicted_mask(mean_prob, spacing_dhw_mm, threshold=threshold)
    return {
        "mean_prob": mean_prob,
        "consensus_mask": consensus_mask,
        "prob_samples": probs_arr,
        "mask_samples": masks_arr,
    }
