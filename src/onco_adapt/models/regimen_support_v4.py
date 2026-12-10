"""Gate G5 (Conditional Secondary Track) Support-Aware Regimen Conditioning & Adaptive ODE-SDE (V4).

Implements V4 Section 7 & tests V4-T20, V4-T21, V4-T22:
- Explicit training-support guard (`RegimenSupportGuard`) that distinguishes `missing` (NaN)
  from `absent` (0.0) and sets `g_support = 0` for any unseen drug class (e.g. anthracycline
  when `n_train_exposed == 0`) so untrained weights NEVER hallucinate drug effects!
- Landmark-safe time gating (`T0` never sees unknown future `dt_T0_T1`; `T1` uses actual elapsed `dt`).
- Observation-validity gating for missing/corrupted `T1` visits (25%-50% missing-visit stress test).
- Matched PyTorch latent dynamics architecture supporting deterministic ODE (`D5`), standard SDE (`D6`),
  support-masked ODE (`D10`), and dev-gated adaptive ODE-SDE (`D11`) under identical inputs & priors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


REGIMEN_CLASS_COLS: Tuple[str, ...] = (
    "taxane",
    "platinum",
    "immunotherapy",
    "anti_her2",
    "anthracycline",
    "parp_inhibitor",
    "targeted_other",
)


@dataclass
class RegimenSupportReport:
    n_train_exposed: Dict[str, int]
    supported_classes: Tuple[str, ...]
    unsupported_classes: Tuple[str, ...]
    min_train_support: int


class RegimenSupportGuard:
    """Deterministic training-support mask for assigned-regimen conditioning (ZERO test-label peeking)."""

    def __init__(self, class_cols: Sequence[str] = REGIMEN_CLASS_COLS, min_train_support: int = 10):
        self.class_cols = tuple(class_cols)
        self.min_train_support = int(min_train_support)
        self.n_train_exposed: Dict[str, int] = {}
        self.supported_mask: Optional[np.ndarray] = None

    def fit(self, train_regimen: np.ndarray) -> RegimenSupportReport:
        arr = np.asarray(train_regimen, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.class_cols):
            raise ValueError(f"Expected [N, {len(self.class_cols)}], got {arr.shape}")
        counts: Dict[str, int] = {}
        sup = np.zeros(len(self.class_cols), dtype=np.float32)
        for j, col in enumerate(self.class_cols):
            finite = np.isfinite(arr[:, j])
            cnt = int(np.sum((arr[finite, j] > 0.5)))
            counts[col] = cnt
            sup[j] = 1.0 if cnt >= self.min_train_support else 0.0
        self.n_train_exposed = counts
        self.supported_mask = sup
        return RegimenSupportReport(
            n_train_exposed=counts,
            supported_classes=tuple(c for c, m in zip(self.class_cols, sup) if m > 0.5),
            unsupported_classes=tuple(c for c, m in zip(self.class_cols, sup) if m <= 0.5),
            min_train_support=self.min_train_support,
        )

    def transform(self, regimen: np.ndarray) -> Dict[str, np.ndarray]:
        """Return masked regimen indicators, missing flag, unsupported flag, and bounded g_support in [0,1]."""
        if self.supported_mask is None:
            raise RuntimeError("RegimenSupportGuard must be fitted on train data before transform().")
        raw = np.asarray(regimen, dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None, :]
        n, k = raw.shape
        if k != len(self.class_cols):
            raise ValueError(f"Expected {len(self.class_cols)} regimen cols, got {k}")

        # Explicitly separate MISSING (NaN/inf) from ABSENT (0.0)
        is_nan_cell = ~np.isfinite(raw)
        missing_any = np.any(is_nan_cell, axis=1).astype(np.float32)
        missing_all = np.all(is_nan_cell, axis=1).astype(np.float32)
        clean = np.where(is_nan_cell, 0.0, np.clip(raw, 0.0, 1.0)).astype(np.float32)

        sup_vec = self.supported_mask[None, :]  # [1, K]
        unsup_vec = 1.0 - sup_vec

        masked_regimen = clean * sup_vec
        has_unsupported_active = (np.sum(clean * unsup_vec, axis=1) > 0.5).astype(np.float32)

        n_active = np.sum(clean, axis=1)
        n_supported_active = np.sum(masked_regimen, axis=1)

        # g_support in [0, 1]:
        # - 0.0 when regimen is completely missing OR any active class is unsupported (strict safety gating!)
        # - 1.0 when regimen is known and all active classes are supported
        g_support = np.where(
            (missing_all > 0.5) | (has_unsupported_active > 0.5),
            0.0,
            np.where(n_active > 0.5, n_supported_active / np.maximum(n_active, 1.0), 1.0 - missing_any),
        ).astype(np.float32)

        return {
            "masked_regimen": masked_regimen,
            "missing_regimen_any": missing_any,
            "missing_regimen_all": missing_all,
            "unsupported_drug_flag": has_unsupported_active,
            "g_support": np.clip(g_support, 0.0, 1.0),
        }


class SupportAwareAdaptiveODESDE(nn.Module):
    """Landmark-safe, support-masked Neural ODE / SDE / Adaptive Gated ODE-SDE (V4 Section 7.2).

    Strict invariants:
    - At T0 (use_t1=False): NEVER reads `x_t1` or `dt_norm`!
    - For unsupported/missing regimens (`g_support == 0`): `g_support * f_reg(...) == 0` identically,
      so random/untrained weights for unseen drug classes CANNOT perturb predictions!
    - For missing/corrupted T1 (`obs_mask_t1 == 0`): skips T1 observation update cleanly without NaN.
    """

    def __init__(
        self,
        in_dim_t0: int,
        in_dim_t1: int,
        regimen_dim: int = len(REGIMEN_CLASS_COLS),
        latent_dim: int = 24,
        mode: str = "adaptive_ode_sde",  # "ode" (D5), "sde" (D6), "support_ode" (D10), "adaptive_ode_sde" (D11)
        n_steps: int = 4,
    ):
        super().__init__()
        self.mode = str(mode)
        self.latent_dim = int(latent_dim)
        self.n_steps = int(n_steps)

        self.enc_t0 = nn.Sequential(
            nn.Linear(in_dim_t0, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.f_base = nn.Sequential(
            nn.Linear(latent_dim + 1, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.f_reg = nn.Sequential(
            nn.Linear(latent_dim + regimen_dim + 1, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.sigma_net = nn.Sequential(
            nn.Linear(latent_dim + 1, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.Softplus(),
        )
        # Dev-trained diffusion gate depending ONLY on support, observation mask, and elapsed time
        self.diff_gate = nn.Sequential(
            nn.Linear(3, 12),
            nn.SiLU(),
            nn.Linear(12, 1),
            nn.Sigmoid(),
        )
        self.obs_update_t1 = nn.GRUCell(in_dim_t1, latent_dim)
        self.head = nn.Linear(latent_dim, 1)

    def forward(
        self,
        x_t0: torch.Tensor,
        regimen_masked: torch.Tensor,
        g_support: torch.Tensor,
        x_t1: Optional[torch.Tensor] = None,
        dt_norm: Optional[torch.Tensor] = None,
        obs_mask_t1: Optional[torch.Tensor] = None,
        prior_logit: Optional[torch.Tensor] = None,
        use_t1: bool = False,
        mc_trajectories: int = 1,
        seed: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = x_t0.shape[0]
        device = x_t0.device
        z0 = self.enc_t0(x_t0)

        # Strict landmark T0 invariance: ignore x_t1 and dt_norm completely when use_t1=False
        if not use_t1:
            logits = self.head(z0).squeeze(-1)
            if prior_logit is not None:
                logits = logits + prior_logit
            probs = torch.sigmoid(logits)
            return {
                "logits": logits,
                "probs": probs,
                "process_var": torch.zeros_like(probs),
                "g_diff": torch.zeros_like(probs),
            }

        # Landmark T1: integrate over actual elapsed dt_norm >= 0
        dt_clean = torch.clamp(torch.nan_to_num(dt_norm, nan=1.0), min=0.0, max=6.0).reshape(bsz, 1)
        obs_m = (
            torch.clamp(torch.nan_to_num(obs_mask_t1, nan=0.0), min=0.0, max=1.0).reshape(bsz, 1)
            if obs_mask_t1 is not None
            else torch.ones((bsz, 1), device=device)
        )
        # Sanitize corrupted x_t1 wherever obs_m == 0 (V4-T22)
        if x_t1 is None:
            x_t1_safe = torch.zeros((bsz, self.obs_update_t1.input_size), device=device)
            obs_m = torch.zeros((bsz, 1), device=device)
        else:
            bad_rows = (~torch.isfinite(x_t1)).any(dim=1, keepdim=True).float()
            obs_m = obs_m * (1.0 - bad_rows)
            x_t1_safe = torch.where(obs_m > 0.5, torch.nan_to_num(x_t1, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x_t1))

        g_sup_col = g_support.reshape(bsz, 1)
        use_support_gate = self.mode in ("support_ode", "adaptive_ode_sde")
        eff_sup = g_sup_col if use_support_gate else torch.ones_like(g_sup_col)

        # Diffusion gate g_diff(x, t)
        if self.mode in ("ode", "support_ode"):
            g_diff = torch.zeros((bsz, 1), device=device)
            n_traj = 1
        elif self.mode == "sde":
            g_diff = torch.full((bsz, 1), 0.15, device=device)
            n_traj = max(1, int(mc_trajectories))
        else:
            # Adaptive ODE-SDE: learned gate from (g_support, obs_mask_t1, dt_norm)
            gate_in = torch.cat([g_sup_col, obs_m, dt_clean / 3.0], dim=1)
            g_diff = 0.25 * self.diff_gate(gate_in)
            n_traj = max(1, int(mc_trajectories))

        gen = None
        if seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))

        traj_logits: List[torch.Tensor] = []
        h_step = dt_clean / float(self.n_steps)
        sqrt_h = torch.sqrt(torch.clamp(h_step, min=1e-6))

        for _ in range(n_traj):
            z = z0
            for step in range(self.n_steps):
                t_val = dt_clean * (float(step) / float(self.n_steps))
                drift_base = self.f_base(torch.cat([z, t_val], dim=1))
                drift_reg = self.f_reg(torch.cat([z, regimen_masked, t_val], dim=1))
                drift = drift_base + eff_sup * drift_reg

                if n_traj > 1 or self.mode in ("sde", "adaptive_ode_sde"):
                    if gen is not None:
                        dw = torch.randn(z.shape, generator=gen, device=device, dtype=z.dtype) * sqrt_h
                    else:
                        dw = torch.randn_like(z) * sqrt_h
                    diff = g_diff * (0.15 * self.sigma_net(torch.cat([z, t_val], dim=1))) * dw
                else:
                    diff = 0.0
                z = z + h_step * drift + diff

            # Apply T1 observation update strictly where obs_m > 0.5
            z_upd = self.obs_update_t1(x_t1_safe, z)
            z_final = obs_m * z_upd + (1.0 - obs_m) * z
            lg = self.head(z_final).squeeze(-1)
            if prior_logit is not None:
                lg = lg + prior_logit
            traj_logits.append(lg)

        stacked_logits = torch.stack(traj_logits, dim=0)  # [M, B]
        stacked_probs = torch.sigmoid(stacked_logits)
        mean_probs = stacked_probs.mean(dim=0)
        mean_logits = stacked_logits.mean(dim=0)
        proc_var = stacked_probs.var(dim=0, unbiased=False) if n_traj > 1 else torch.zeros_like(mean_probs)
        return {
            "logits": mean_logits,
            "probs": mean_probs,
            "process_var": proc_var,
            "g_diff": g_diff.squeeze(-1),
        }
