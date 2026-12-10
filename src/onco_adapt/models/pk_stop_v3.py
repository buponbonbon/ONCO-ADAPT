"""V3 Remediated Unified PK-STOP Architecture & Fair Same-Input Matched Comparators.

Closes Scientific Audit Findings:
- SCI-01: Uses real 6-D mechanistic drug classes + explicit 1-D observed mask (7-D) from
  official IDC v25 clinical tables (NEVER molecular subtype proxy).
- SCI-02: Propagates real per-patient normalized visit_times [0.0, dt_norm] and obs_mask
  end-to-end through SDE/ODE/GRU; enforces strict T0 causality (T1 never enters T0 logits).
- SCI-11: Computes raw-unit longitudinal FTV/kinetic deltas BEFORE train-only scaling, and
  provides parameter-matched same-input comparators (Delta-MLP, Time-Aware GRU, Neural ODE
  sigma=0, Neural SDE) sharing the exact same inputs and residual priors.
- SCI-14: Supports all 4 acquisition states (T0_abbreviated, T0_full, T1_abbreviated,
  T1_full) within a single model for unified end-to-end bi-level conformal stopping.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from onco_adapt.models.mechanistic_sde import MechanisticNeuralSDE

CLINICAL_COLS_V3 = ["age", "menopause", "HR", "HER2", "TripleNeg", "HER2pos", "HRposHER2neg"]

DRUG_CLASS_COLS_V3 = [
    "drug_taxane",
    "drug_anthracycline",
    "drug_platinum",
    "drug_anti_her2",
    "drug_immunotherapy",
    "drug_targeted_other",
    "regimen_known_at_t0",
]

VISIT_T0_COLS_V3 = [
    "T0_ftv_log", "T0_longest_mm", "T0_elongation", "T0_compactness",
    "T0_pe_early", "T0_pe_peak", "T0_tau_peak_min", "T0_pe_late",
    "T0_washin_rate", "T0_washout_rate", "T0_ser", "T0_auc_pe",
]
VISIT_T1_COLS_V3 = [c.replace("T0_", "T1_") for c in VISIT_T0_COLS_V3]

# Strictly abbreviated-available indices within VISIT_T*_COLS_V3 (excludes delayed pe_late=7, washout_rate=9, ser=10, auc_pe=11)
VISIT_ABBREV_IDX = [0, 1, 2, 3, 4, 5, 6, 8]
VISIT_DELAYED_IDX = [7, 9, 10, 11]

HABITAT_3D_ABBREV_COLS_V3 = [
    "ftv_cc_log", "longest_diam_mm", "surf_to_vol_ratio", "bpe_pe_early_med",
    "core_pe_early_mean", "core_pe_early_std", "core_pe_early_p90",
    "rim_pe_early_mean", "rim_pe_early_std", "rim_pe_early_p90",
    "bpe_pe_early_mean", "core_high_enh_frac", "rim_high_enh_frac",
    "rim_to_core_pe_early",
]
HABITAT_3D_DELAYED_COLS_V3 = [
    "core_pe_late_mean", "rim_pe_late_mean",
    "core_ser_mean", "core_ser_p90", "rim_ser_mean", "rim_ser_p90",
    "core_washout_frac", "rim_washout_frac", "rim_to_core_ser", "core_washout_slope",
]
HABITAT_3D_COLS_V3 = HABITAT_3D_ABBREV_COLS_V3 + HABITAT_3D_DELAYED_COLS_V3

RAW_DELTA_COLS_V3 = [
    "raw_ftv_log_delta",
    "raw_ftv_pct_change",
    "raw_longest_mm_delta",
    "raw_pe_early_delta",
    "raw_ser_delta",
    "raw_auc_pe_delta",
]
RAW_DELTA_ABBREV_IDX = [0, 1, 2, 3]  # Excludes delayed ser_delta=4, auc_pe_delta=5


def add_raw_longitudinal_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical/raw-unit longitudinal changes BEFORE any train-only scaling (SCI-11 fix)."""
    out = df.copy()
    v0_ftv = np.expm1(np.clip(out["T0_ftv_log"].to_numpy(dtype=np.float64), 0.0, 12.0))
    v1_ftv = np.expm1(np.clip(out["T1_ftv_log"].to_numpy(dtype=np.float64), 0.0, 12.0))
    out["raw_ftv_log_delta"] = out["T1_ftv_log"] - out["T0_ftv_log"]
    out["raw_ftv_pct_change"] = np.clip((v1_ftv - v0_ftv) / np.maximum(v0_ftv, 0.1), -1.0, 3.0)
    out["raw_longest_mm_delta"] = out["T1_longest_mm"] - out["T0_longest_mm"]
    out["raw_pe_early_delta"] = out["T1_pe_early"] - out["T0_pe_early"]
    out["raw_ser_delta"] = out["T1_ser"] - out["T0_ser"]
    out["raw_auc_pe_delta"] = out["T1_auc_pe"] - out["T0_auc_pe"]
    return out


def mask_delayed_visit_features(v: torch.Tensor) -> torch.Tensor:
    """Zero delayed-phase entries in visit feature tensor [B, 12] for abbreviated mode."""
    out = v.clone()
    out[:, VISIT_DELAYED_IDX] = 0.0
    return out


def mask_delayed_habitat_features(h: torch.Tensor) -> torch.Tensor:
    """Zero delayed-phase entries in 24-D habitat tensor [B, 24] for abbreviated mode."""
    out = h.clone()
    out[:, len(HABITAT_3D_ABBREV_COLS_V3) :] = 0.0
    return out


def mask_delayed_delta_features(d: torch.Tensor) -> torch.Tensor:
    """Zero delayed-phase entries in raw delta tensor [B, 6] for abbreviated mode."""
    out = d.clone()
    out[:, [4, 5]] = 0.0
    return out


class UnifiedPKStopV3(nn.Module):
    """V3 Unified Multimodal Framework supporting:
    - Real 6-D drug classes + 1-D observed mask (7-D)
    - Real patient-specific normalized visit_times [0.0, dt_norm] and obs_mask [B, 2]
    - Strictly causal T0 prediction (T1 inputs/masks/dt NEVER leak into T0 output)
    - Parameter-matched Neural ODE ablation via `zero_diffusion=True`
    - Optional residual prior ablation via `use_residual_prior=False`
    - All 4 bi-level acquisition states: T0_abbreviated, T0_full, T1_abbreviated, T1_full.
    """

    def __init__(
        self,
        clin_in: int = len(CLINICAL_COLS_V3),
        hab3d_in: int = len(HABITAT_3D_COLS_V3),
        visit_in: int = len(VISIT_T0_COLS_V3),
        delta_in: int = len(RAW_DELTA_COLS_V3),
        drug_dim: int = len(DRUG_CLASS_COLS_V3),
        latent_dim: int = 32,
        clin_dim: int = 24,
        zero_diffusion: bool = False,
        use_residual_prior: bool = True,
    ):
        super().__init__()
        self.use_residual_prior = use_residual_prior
        self.zero_diffusion = zero_diffusion

        self.clin_enc = nn.Sequential(
            nn.Linear(clin_in * 2, clin_dim),
            nn.LayerNorm(clin_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.hab3d_enc = nn.Sequential(
            nn.Linear(hab3d_in + 1, latent_dim),  # +1 phase_mode flag (0=abbrev, 1=full)
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.visit_enc = nn.Sequential(
            nn.Linear(visit_in + 1, latent_dim),  # +1 phase_mode flag
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.delta_enc = nn.Sequential(
            nn.Linear(delta_in + 1, latent_dim),  # +1 phase_mode flag
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )

        self.sde = MechanisticNeuralSDE(
            latent_dim=latent_dim,
            obs_dim=latent_dim,
            clinical_dim=clin_dim,
            drug_mech_dim=drug_dim,
            steps_per_interval=4,
            min_diffusion=0.02,
            max_diffusion=0.25,
            zero_diffusion=zero_diffusion,
        )

        self.head_t0 = nn.Sequential(
            nn.Linear(latent_dim * 2 + clin_dim, 32),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1),
        )
        self.head_t1 = nn.Sequential(
            nn.Linear(latent_dim * 3 + clin_dim, 32),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1),
        )
        self.scale_t0 = nn.Parameter(torch.tensor(0.30))
        self.scale_t1 = nn.Parameter(torch.tensor(0.45))

        # VoI heads for intra-exam upgrade & inter-visit deferral (strictly causal!)
        self.voi_phase_head = nn.Sequential(
            nn.Linear(latent_dim + clin_dim + 2, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
            nn.Softplus(),
        )
        self.voi_visit_head = nn.Sequential(
            nn.Linear(latent_dim + clin_dim + 2, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
            nn.Softplus(),
        )

    def _run_mode(
        self,
        v0: torch.Tensor,
        v1: torch.Tensor,
        hab3d: torch.Tensor,
        raw_deltas: torch.Tensor,
        clin_vals: torch.Tensor,
        clin_mask: torch.Tensor,
        drug_ctx: torch.Tensor,
        visit_times: torch.Tensor,
        obs_mask: torch.Tensor,
        prior_t0: torch.Tensor,
        prior_t1: torch.Tensor,
        abbreviated: bool,
        mc_samples: int,
    ) -> Dict[str, torch.Tensor]:
        bsz = v0.shape[0]
        device = v0.device
        pflag = torch.zeros((bsz, 1), device=device, dtype=v0.dtype) if abbreviated else torch.ones((bsz, 1), device=device, dtype=v0.dtype)

        v0_in = mask_delayed_visit_features(v0) if abbreviated else v0
        v1_in = mask_delayed_visit_features(v1) if abbreviated else v1
        h_in = mask_delayed_habitat_features(hab3d) if abbreviated else hab3d
        d_in = mask_delayed_delta_features(raw_deltas) if abbreviated else raw_deltas

        c_mol = self.clin_enc(torch.cat([clin_vals * clin_mask, clin_mask], dim=-1))
        h3d = self.hab3d_enc(torch.cat([h_in, pflag], dim=-1))
        o0 = self.visit_enc(torch.cat([v0_in, pflag], dim=-1)) + 0.5 * h3d
        o1 = self.visit_enc(torch.cat([v1_in, pflag], dim=-1))
        # Zero delta embedding if T1 is unobserved so missing T1 cannot leak fake deltas!
        m1 = obs_mask[:, 1:2].to(v0.dtype)
        d01 = self.delta_enc(torch.cat([d_in * m1, pflag], dim=-1)) * m1

        obs_seq = torch.stack([o0, o1], dim=1)
        u_seq = drug_ctx.unsqueeze(1).expand(-1, 2, -1)

        eff_mc = 1 if self.zero_diffusion else mc_samples
        sde_out = self.sde(obs_seq, obs_mask, visit_times, c_mol, u_seq, mc_samples=eff_mc)
        zs = sde_out["z_samples"]  # [S, B, 2, D]
        n_s = zs.shape[0]

        c_exp = c_mol.unsqueeze(0).expand(n_s, -1, -1)
        h_exp = h3d.unsqueeze(0).expand(n_s, -1, -1)
        d_exp = d01.unsqueeze(0).expand(n_s, -1, -1)

        r0 = self.head_t0(torch.cat([zs[:, :, 0], h_exp, c_exp], dim=-1)).squeeze(-1)
        r1 = self.head_t1(torch.cat([zs[:, :, 1], d_exp, h_exp, c_exp], dim=-1)).squeeze(-1)

        if self.use_residual_prior:
            # If T1 is missing (m1 == 0), fall back to T0 prior rather than leaking T1 FTV-delta prior!
            eff_prior_t1 = m1.squeeze(-1) * prior_t1 + (1.0 - m1.squeeze(-1)) * prior_t0
            l0_s = prior_t0.unsqueeze(0) + self.scale_t0 * r0
            l1_s = eff_prior_t1.unsqueeze(0) + self.scale_t1 * r1
        else:
            l0_s = r0
            l1_s = r1

        p0_s = torch.sigmoid(l0_s)
        p1_s = torch.sigmoid(l1_s)

        logit_t0 = l0_s.mean(dim=0)
        logit_t1 = l1_s.mean(dim=0)
        prob_t0 = p0_s.mean(dim=0)
        prob_t1 = p1_s.mean(dim=0)

        var_t0 = sde_out["z_traj_var"][:, 0].mean(dim=-1)
        var_t1 = sde_out["z_traj_var"][:, 1].mean(dim=-1)
        if self.zero_diffusion:
            unc_t0 = 1.0 - torch.abs(2.0 * prob_t0 - 1.0)
            unc_t1 = 1.0 - torch.abs(2.0 * prob_t1 - 1.0)
        else:
            unc_t0 = p0_s.std(dim=0, unbiased=False) + 0.05 * torch.sqrt(var_t0.clamp(min=1e-6))
            unc_t1 = p1_s.std(dim=0, unbiased=False) + 0.05 * torch.sqrt(var_t1.clamp(min=1e-6))

        voi_phase = self.voi_phase_head(
            torch.cat([sde_out["z_traj_mean"][:, 0], c_mol, prob_t0.unsqueeze(-1), unc_t0.unsqueeze(-1)], dim=-1)
        ).squeeze(-1)
        voi_visit = self.voi_visit_head(
            torch.cat([sde_out["z_traj_mean"][:, 0], c_mol, prob_t0.unsqueeze(-1), unc_t0.unsqueeze(-1)], dim=-1)
        ).squeeze(-1)

        return {
            "logit_t0": logit_t0,
            "logit_t1": logit_t1,
            "prob_t0": prob_t0,
            "prob_t1": prob_t1,
            "unc_t0": unc_t0,
            "unc_t1": unc_t1,
            "latent_var_t0": var_t0,
            "latent_var_t1": var_t1,
            "voi_phase": voi_phase,
            "voi_visit": voi_visit,
        }

    def forward(
        self,
        v0: torch.Tensor,
        v1: torch.Tensor,
        hab3d: torch.Tensor,
        raw_deltas: torch.Tensor,
        clin_vals: torch.Tensor,
        clin_mask: torch.Tensor,
        drug_ctx: torch.Tensor,
        visit_times: torch.Tensor,
        obs_mask: torch.Tensor,
        prior_t0: torch.Tensor,
        prior_t1: torch.Tensor,
        mc_samples: int = 8,
        return_bilevel_4stage: bool = False,
    ) -> Dict[str, torch.Tensor]:
        full = self._run_mode(
            v0, v1, hab3d, raw_deltas, clin_vals, clin_mask, drug_ctx,
            visit_times, obs_mask, prior_t0, prior_t1,
            abbreviated=False, mc_samples=mc_samples,
        )
        if not return_bilevel_4stage:
            return full

        abbr = self._run_mode(
            v0, v1, hab3d, raw_deltas, clin_vals, clin_mask, drug_ctx,
            visit_times, obs_mask, prior_t0, prior_t1,
            abbreviated=True, mc_samples=mc_samples,
        )
        return {
            **full,
            "logit_t0_ab": abbr["logit_t0"],
            "prob_t0_ab": abbr["prob_t0"],
            "unc_t0_ab": abbr["unc_t0"],
            "logit_t1_ab": abbr["logit_t1"],
            "prob_t1_ab": abbr["prob_t1"],
            "unc_t1_ab": abbr["unc_t1"],
            "voi_t0_ab_to_full": abbr["voi_phase"],
            "voi_t0_to_t1": full["voi_visit"],
        }


class MatchedResidualTimeGRU(nn.Module):
    """Fair same-input, same-prior, time-aware discrete GRU comparator (SCI-11)."""

    def __init__(
        self,
        clin_in: int = len(CLINICAL_COLS_V3),
        hab3d_in: int = len(HABITAT_3D_COLS_V3),
        visit_in: int = len(VISIT_T0_COLS_V3),
        delta_in: int = len(RAW_DELTA_COLS_V3),
        drug_dim: int = len(DRUG_CLASS_COLS_V3),
        latent_dim: int = 32,
        clin_dim: int = 24,
    ):
        super().__init__()
        self.clin_enc = nn.Sequential(
            nn.Linear(clin_in * 2, clin_dim),
            nn.LayerNorm(clin_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.hab3d_enc = nn.Sequential(
            nn.Linear(hab3d_in, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.step_enc = nn.Sequential(
            nn.Linear(visit_in + drug_dim + 2, latent_dim),  # + dt + obs_mask
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.delta_enc = nn.Sequential(
            nn.Linear(delta_in, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.gru = nn.GRU(latent_dim, latent_dim, batch_first=True)
        self.head_t0 = nn.Sequential(nn.Linear(latent_dim * 2 + clin_dim, 32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, 1))
        self.head_t1 = nn.Sequential(nn.Linear(latent_dim * 3 + clin_dim, 32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, 1))
        self.scale_t0 = nn.Parameter(torch.tensor(0.30))
        self.scale_t1 = nn.Parameter(torch.tensor(0.45))

    def forward(
        self,
        v0: torch.Tensor,
        v1: torch.Tensor,
        hab3d: torch.Tensor,
        raw_deltas: torch.Tensor,
        clin_vals: torch.Tensor,
        clin_mask: torch.Tensor,
        drug_ctx: torch.Tensor,
        visit_times: torch.Tensor,
        obs_mask: torch.Tensor,
        prior_t0: torch.Tensor,
        prior_t1: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        c_mol = self.clin_enc(torch.cat([clin_vals * clin_mask, clin_mask], dim=-1))
        h3d = self.hab3d_enc(hab3d)
        dt0 = torch.zeros((v0.shape[0], 1), device=v0.device, dtype=v0.dtype)
        dt1 = (visit_times[:, 1:2] - visit_times[:, 0:1]).clamp(min=0.0, max=4.0)
        m0, m1 = obs_mask[:, 0:1], obs_mask[:, 1:2]

        x0 = self.step_enc(torch.cat([v0 * m0, drug_ctx, dt0, m0], dim=-1)) + 0.5 * h3d
        x1 = self.step_enc(torch.cat([v1 * m1, drug_ctx, dt1, m1], dim=-1))
        out_seq, _ = self.gru(torch.stack([x0, x1], dim=1))
        d01 = self.delta_enc(raw_deltas * m1) * m1

        r0 = self.head_t0(torch.cat([out_seq[:, 0], h3d, c_mol], dim=-1)).squeeze(-1)
        r1 = self.head_t1(torch.cat([out_seq[:, 1], d01, h3d, c_mol], dim=-1)).squeeze(-1)
        eff_prior_t1 = m1.squeeze(-1) * prior_t1 + (1.0 - m1.squeeze(-1)) * prior_t0
        l0 = prior_t0 + self.scale_t0 * r0
        l1 = eff_prior_t1 + self.scale_t1 * r1
        p0, p1 = torch.sigmoid(l0), torch.sigmoid(l1)
        return {
            "logit_t0": l0,
            "logit_t1": l1,
            "prob_t0": p0,
            "prob_t1": p1,
            "unc_t0": 1.0 - torch.abs(2.0 * p0 - 1.0),
            "unc_t1": 1.0 - torch.abs(2.0 * p1 - 1.0),
        }


class MatchedResidualDeltaMLP(nn.Module):
    """Fair same-input, same-prior static Delta-MLP comparator (SCI-11)."""

    def __init__(
        self,
        clin_in: int = len(CLINICAL_COLS_V3),
        hab3d_in: int = len(HABITAT_3D_COLS_V3),
        visit_in: int = len(VISIT_T0_COLS_V3),
        delta_in: int = len(RAW_DELTA_COLS_V3),
        drug_dim: int = len(DRUG_CLASS_COLS_V3),
    ):
        super().__init__()
        in_t0 = clin_in * 2 + hab3d_in + visit_in + drug_dim
        in_t1 = in_t0 + visit_in + delta_in + 2  # + dt + obs_mask_t1
        self.mlp_t0 = nn.Sequential(
            nn.Linear(in_t0, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        self.mlp_t1 = nn.Sequential(
            nn.Linear(in_t1, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        self.scale_t0 = nn.Parameter(torch.tensor(0.30))
        self.scale_t1 = nn.Parameter(torch.tensor(0.45))

    def forward(
        self,
        v0: torch.Tensor,
        v1: torch.Tensor,
        hab3d: torch.Tensor,
        raw_deltas: torch.Tensor,
        clin_vals: torch.Tensor,
        clin_mask: torch.Tensor,
        drug_ctx: torch.Tensor,
        visit_times: torch.Tensor,
        obs_mask: torch.Tensor,
        prior_t0: torch.Tensor,
        prior_t1: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        dt1 = (visit_times[:, 1:2] - visit_times[:, 0:1]).clamp(min=0.0, max=4.0)
        m1 = obs_mask[:, 1:2]
        f0 = torch.cat([clin_vals * clin_mask, clin_mask, hab3d, v0, drug_ctx], dim=-1)
        f1 = torch.cat([f0, v1 * m1, raw_deltas * m1, dt1, m1], dim=-1)
        l0 = prior_t0 + self.scale_t0 * self.mlp_t0(f0).squeeze(-1)
        eff_prior_t1 = m1.squeeze(-1) * prior_t1 + (1.0 - m1.squeeze(-1)) * prior_t0
        l1 = eff_prior_t1 + self.scale_t1 * self.mlp_t1(f1).squeeze(-1)
        p0, p1 = torch.sigmoid(l0), torch.sigmoid(l1)
        return {
            "logit_t0": l0,
            "logit_t1": l1,
            "prob_t0": p0,
            "prob_t1": p1,
            "unc_t0": 1.0 - torch.abs(2.0 * p0 - 1.0),
            "unc_t1": 1.0 - torch.abs(2.0 * p1 - 1.0),
        }
