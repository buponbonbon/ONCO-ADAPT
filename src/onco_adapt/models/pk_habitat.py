"""Pillar 1: BPE-Anchored Pharmacokinetic-Habitat 3D Decomposition & Encoder.

Solves cross-trial scanner/intensity domain shift (I-SPY2 -> I-SPY1) by transforming
raw multi-phase 4D DCE-MRI into mathematically scale-invariant pharmacokinetic maps
(PE_early, PE_late, SER) anchored to each patient's own Background Parenchymal
Enhancement (BPE), and tokenizing three biological tumor habitats:
  1. Intratumoral Core
  2. Peritumoral Vascular Rim (0-5 mm shell)
  3. Background Parenchymal Enhancement (BPE)
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn_groups(num_channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, num_channels), 0, -1):
        if num_channels % g == 0:
            return g
    return 1


def extract_habitat_masks(
    tumor_mask: torch.Tensor,
    rim_radius_voxels: int = 2,
    bpe_outer_radius_voxels: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose a binary 3D tumor mask into 3 disjoint anatomical habitats.

    Args:
        tumor_mask: Binary float tensor of shape [B, 1, D, H, W].
        rim_radius_voxels: Morphological dilation radius for peritumoral rim (~5mm).
        bpe_outer_radius_voxels: Outer shell radius defining local BPE region.

    Returns:
        core_mask, rim_mask, bpe_mask — each [B, 1, D, H, W] in {0, 1}.
    """
    core = (tumor_mask > 0.5).float()
    k_rim = 2 * rim_radius_voxels + 1
    dilated_rim = F.max_pool3d(core, kernel_size=k_rim, stride=1, padding=rim_radius_voxels)
    rim = torch.clamp(dilated_rim - core, min=0.0, max=1.0)

    k_bpe = 2 * bpe_outer_radius_voxels + 1
    dilated_outer = F.max_pool3d(core, kernel_size=k_bpe, stride=1, padding=bpe_outer_radius_voxels)
    bpe = torch.clamp(dilated_outer - dilated_rim, min=0.0, max=1.0)

    # Fallback if tumor covers entire crop so bpe has zero voxels
    bpe_empty = (bpe.sum(dim=(2, 3, 4), keepdim=True) < 1.0).float()
    bpe = bpe * (1.0 - bpe_empty) + (1.0 - core) * bpe_empty
    return core, rim, bpe


def compute_bpe_anchored_pk_maps(
    dce_phases: torch.Tensor,
    tumor_mask: torch.Tensor,
    phase_mode: str = "full",
    eps_ratio: float = 1e-3,
    clip_val: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute scanner-gain-invariant Pharmacokinetic (PK) maps and biophysical tokens.

    For any positive multiplicative scanner gain gamma > 0:
        S'(v, tau) = gamma * S(v, tau)
    using a scale-proportional epsilon (eps = eps_ratio * mean_bpe_pre) guarantees
    EXACT mathematical invariance:
        PE'(v, tau) == PE(v, tau)   and   SER'(v) == SER(v).

    Args:
        dce_phases: Tensor [B, P, D, H, W] where:
            P >= 2: index 0 = pre-contrast, index 1 = early post-contrast,
            index 2 (optional for abbreviated mode) = delayed post-contrast.
        tumor_mask: Binary tensor [B, 1, D, H, W].
        phase_mode: 'abbreviated' (uses only pre + early) or 'full' (pre + early + delayed).

    Returns:
        pk_maps: Tensor [B, 4, D, H, W] containing:
            ch0: BPE-anchored PE_early
            ch1: BPE-anchored PE_late (0 if abbreviated)
            ch2: Signal Enhancement Ratio SER (0 if abbreviated)
            ch3: Delayed-phase availability indicator map (0 if abbreviated, 1 if full)
        habitat_summary: Tensor [B, 12] biophysical kinetic statistics across
            (core, rim, bpe) x (mean PE_early, std PE_early, mean SER, volume fraction).
    """
    if dce_phases.ndim != 5 or dce_phases.shape[1] < 2:
        raise ValueError(f"Expected dce_phases [B, P>=2, D, H, W], got {tuple(dce_phases.shape)}")

    core, rim, bpe = extract_habitat_masks(tumor_mask)

    s_pre = torch.clamp(dce_phases[:, 0:1], min=0.0)
    s_early = torch.clamp(dce_phases[:, 1:2], min=0.0)

    # Scale-proportional denominator anchor based on patient's own BPE pre-contrast signal
    bpe_denom = bpe.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
    bpe_pre_mean = (s_pre * bpe).sum(dim=(2, 3, 4), keepdim=True) / bpe_denom
    # Fallback to global mean if BPE is near zero
    global_pre_mean = s_pre.mean(dim=(2, 3, 4), keepdim=True).clamp(min=1e-8)
    anchor_scale = torch.where(bpe_pre_mean > 1e-8, bpe_pre_mean, global_pre_mean)
    eps = eps_ratio * anchor_scale

    # Relative percentage enhancement (early)
    pe_early_raw = (s_early - s_pre) / (s_pre + eps)
    # Anchor against patient's own BPE early enhancement (zero-shot domain invariance)
    bpe_pe_early = (pe_early_raw * bpe).sum(dim=(2, 3, 4), keepdim=True) / bpe_denom
    pe_early = torch.clamp(pe_early_raw - bpe_pe_early, min=-clip_val, max=clip_val)

    if phase_mode == "full" and dce_phases.shape[1] >= 3:
        s_late = torch.clamp(dce_phases[:, 2:3], min=0.0)
        pe_late_raw = (s_late - s_pre) / (s_pre + eps)
        bpe_pe_late = (pe_late_raw * bpe).sum(dim=(2, 3, 4), keepdim=True) / bpe_denom
        pe_late = torch.clamp(pe_late_raw - bpe_pe_late, min=-clip_val, max=clip_val)

        # Wash-in / Wash-out Signal Enhancement Ratio (SER)
        num = s_early - s_pre
        den = s_late - s_pre
        # Signed smooth denominator avoiding division near zero while preserving scale invariance
        ser_eps = 0.05 * anchor_scale
        ser_raw = num / (torch.sign(den + 1e-12) * torch.clamp(den.abs(), min=0.0) + torch.sign(den + 1e-12) * ser_eps)
        ser = torch.clamp(ser_raw, min=-clip_val, max=clip_val)
        delayed_flag = torch.ones_like(pe_early)
    else:
        pe_late = torch.zeros_like(pe_early)
        ser = torch.zeros_like(pe_early)
        delayed_flag = torch.zeros_like(pe_early)

    pk_maps = torch.cat([pe_early, pe_late, ser, delayed_flag], dim=1)

    # Compute 12-D biophysical summary vector across the 3 anatomical habitats
    total_voxels = float(pe_early.shape[2] * pe_early.shape[3] * pe_early.shape[4])
    stats = []
    for mask in (core, rim, bpe):
        m_sum = mask.sum(dim=(2, 3, 4)).clamp(min=1.0)
        mean_pe = (pe_early * mask).sum(dim=(2, 3, 4)) / m_sum
        var_pe = (((pe_early - mean_pe[:, :, None, None, None]) ** 2) * mask).sum(dim=(2, 3, 4)) / m_sum
        std_pe = torch.sqrt(var_pe.clamp(min=1e-6))
        mean_ser = (ser * mask).sum(dim=(2, 3, 4)) / m_sum
        vol_frac = mask.sum(dim=(2, 3, 4)) / total_voxels
        stats.extend([mean_pe, std_pe, mean_ser, vol_frac])

    habitat_summary = torch.cat(stats, dim=1)  # [B, 12]
    return pk_maps, habitat_summary


class ResBlock3DLite(nn.Module):
    """Memory-efficient 3D Residual block suitable for 4GB VRAM with AMP FP16."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(num_groups=_gn_groups(out_ch), num_channels=out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(num_groups=_gn_groups(out_ch), num_channels=out_ch)
        self.act = nn.SiLU(inplace=True)
        self.shortcut = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(num_groups=_gn_groups(out_ch), num_channels=out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class PKHabitat3DEncoder(nn.Module):
    """Dual-Stream Scanner-Invariant 3D Pharmacokinetic-Habitat Encoder.

    Stream A: Lightweight 3D ResNet over BPE-anchored PK maps + Habitat-pooled spatial tokens
              (separately pooling Intratumoral Core, Peritumoral Rim, and BPE features).
    Stream B: MLP over explicit 12-D Biophysical Kinetic Habitat summary statistics.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        base_channels: int = 16,
        use_pk_maps: bool = True,
        use_habitat_pooling: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_pk_maps = use_pk_maps
        self.use_habitat_pooling = use_habitat_pooling

        in_ch = 4  # [PE_early, PE_late, SER, delayed_flag] (or raw 3 phases + flag in ablation)
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, base_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=_gn_groups(base_channels), num_channels=base_channels),
            nn.SiLU(inplace=True),
        )
        self.stage1 = ResBlock3DLite(base_channels, base_channels * 2, stride=2)
        self.stage2 = ResBlock3DLite(base_channels * 2, base_channels * 4, stride=2)
        feat_dim = base_channels * 4

        # Cross-habitat attention pooling over [core_feat, rim_feat, bpe_feat]
        self.habitat_attn = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=4, batch_first=True)
        self.habitat_norm = nn.LayerNorm(feat_dim)

        self.bio_mlp = nn.Sequential(
            nn.Linear(12, 32),
            nn.LayerNorm(32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 32),
            nn.SiLU(inplace=True),
        )

        self.proj = nn.Sequential(
            nn.Linear(feat_dim + 32, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

    @staticmethod
    def _masked_pool(feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        resized_mask = F.interpolate(mask, size=feat.shape[2:], mode="area")
        denom = resized_mask.sum(dim=(2, 3, 4)).clamp(min=1e-4)
        return (feat * resized_mask).sum(dim=(2, 3, 4)) / denom

    def forward(
        self,
        dce_phases: torch.Tensor,
        tumor_mask: torch.Tensor,
        phase_mode: str = "full",
    ) -> Dict[str, torch.Tensor]:
        """Encode one 4D DCE-MRI visit into a scanner-invariant embedding token."""
        pk_maps, habitat_summary = compute_bpe_anchored_pk_maps(
            dce_phases=dce_phases, tumor_mask=tumor_mask, phase_mode=phase_mode
        )
        core, rim, bpe = extract_habitat_masks(tumor_mask)

        if self.use_pk_maps:
            x = pk_maps
        else:
            # Ablation comparator: raw unnormalized phases + delayed indicator
            p0 = dce_phases[:, 0:1]
            p1 = dce_phases[:, 1:2]
            if phase_mode == "full" and dce_phases.shape[1] >= 3:
                p2 = dce_phases[:, 2:3]
                dflag = torch.ones_like(p0)
            else:
                p2 = torch.zeros_like(p0)
                dflag = torch.zeros_like(p0)
            x = torch.cat([p0, p1, p2, dflag], dim=1)

        fmap = self.stage2(self.stage1(self.stem(x)))  # [B, C, D', H', W']

        if self.use_habitat_pooling:
            tok_core = self._masked_pool(fmap, core)
            tok_rim = self._masked_pool(fmap, rim)
            tok_bpe = self._masked_pool(fmap, bpe)
            tokens = torch.stack([tok_core, tok_rim, tok_bpe], dim=1)  # [B, 3, C]
            attn_out, _ = self.habitat_attn(tokens, tokens, tokens)
            spatial_feat = self.habitat_norm(tokens + attn_out).mean(dim=1)  # [B, C]
        else:
            spatial_feat = fmap.mean(dim=(2, 3, 4))

        bio_feat = self.bio_mlp(habitat_summary)
        embedding = self.proj(torch.cat([spatial_feat, bio_feat], dim=-1))

        return {
            "embedding": embedding,
            "habitat_summary": habitat_summary,
            "pk_maps": pk_maps,
        }
