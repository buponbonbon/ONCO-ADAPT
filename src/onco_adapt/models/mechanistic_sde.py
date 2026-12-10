"""Pillar 2: Mechanistically Disentangled Latent Neural SDE.

Models continuous-time breast tumor response trajectories under irregular MRI visits:
    dz(t) = [f_prolif(z(t), c_mol) - phi(u_mech(t), c_mol) * g_kill(z(t))] dt
            + sigma(z(t), dt) dW_t

Features:
- Separates intrinsic molecular proliferation from mechanistic drug-class kill dynamics
  to resist cross-trial regimen shift (I-SPY2 novel agents -> I-SPY1 AC-T).
- Precision-weighted Bayesian/Kalman observation updates handle missing MRI visits
  natively without fake zero-imputation.
- Trajectory diffusion produces calibrated epistemic uncertainty that widens automatically
  over longer inter-visit gaps or absent scans.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MechanisticNeuralSDE(nn.Module):
    """Continuous-time Drift-Kill Latent Neural SDE with Kalman-Gate visit updates."""

    def __init__(
        self,
        latent_dim: int = 64,
        obs_dim: int = 64,
        clinical_dim: int = 32,
        drug_mech_dim: int = 6,
        steps_per_interval: int = 4,
        min_diffusion: float = 0.01,
        max_diffusion: float = 0.50,
        zero_diffusion: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.steps_per_interval = steps_per_interval
        self.min_diffusion = min_diffusion
        self.max_diffusion = max_diffusion
        self.zero_diffusion = zero_diffusion

        # Prior initial latent state z(t=0) from baseline clinical/molecular context
        self.init_mean = nn.Sequential(
            nn.Linear(clinical_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.init_logvar = nn.Linear(clinical_dim, latent_dim)

        # Intrinsic tumor proliferation drift f_prolif(z, c_mol)
        self.f_prolif = nn.Sequential(
            nn.Linear(latent_dim + clinical_dim, latent_dim),
            nn.Tanh(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Mechanistic drug-class sensitivity gate phi(u_mech, c_mol) in (0, 2)
        self.drug_gate = nn.Sequential(
            nn.Linear(drug_mech_dim + clinical_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Susceptible tumor kill vector g_kill(z) >= 0 (softplus-bounded)
        self.g_kill = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Continuous diffusion sigma(z, dt) representing biological & temporal uncertainty
        self.diffusion_net = nn.Sequential(
            nn.Linear(latent_dim + 1, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Precision-weighted Kalman/Bayesian update when an MRI visit is observed
        self.obs_proj = nn.Linear(obs_dim, latent_dim)
        self.obs_precision = nn.Sequential(
            nn.Linear(obs_dim + latent_dim, latent_dim),
            nn.Sigmoid(),
        )
        self.update_norm = nn.LayerNorm(latent_dim)

    def _drift(
        self,
        z: torch.Tensor,
        c_mol: torch.Tensor,
        u_mech: torch.Tensor,
    ) -> torch.Tensor:
        prolif = self.f_prolif(torch.cat([z, c_mol], dim=-1))
        phi = 2.0 * torch.sigmoid(self.drug_gate(torch.cat([u_mech, c_mol], dim=-1)))
        kill = F.softplus(self.g_kill(z))
        # Bounded drift prevents numerical explosion over long intervals
        return torch.tanh(prolif - phi * kill)

    def _diffusion(self, z: torch.Tensor, dt_scalar: torch.Tensor) -> torch.Tensor:
        if self.zero_diffusion:
            return torch.zeros_like(z)
        raw = torch.sigmoid(self.diffusion_net(torch.cat([z, dt_scalar], dim=-1)))
        return self.min_diffusion + (self.max_diffusion - self.min_diffusion) * raw

    def propagate(
        self,
        z: torch.Tensor,
        c_mol: torch.Tensor,
        u_mech: torch.Tensor,
        dt: torch.Tensor,
        stochastic: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Euler-Maruyama integration from t_k to t_{k+1} with per-patient interval dt [B, 1]."""
        dt_clamped = torch.clamp(dt, min=0.0, max=4.0)  # normalized time units (e.g. delta_t / train_median_days)
        step_dt = dt_clamped / float(self.steps_per_interval)
        accum_var = torch.zeros_like(z)

        cur_z = z
        for _ in range(self.steps_per_interval):
            drift = self._drift(cur_z, c_mol, u_mech)
            sigma = self._diffusion(cur_z, step_dt)
            sqrt_dt = torch.sqrt(step_dt.clamp(min=1e-8))
            if stochastic:
                dW = torch.randn_like(cur_z) * sqrt_dt
                cur_z = cur_z + drift * step_dt + sigma * dW
            else:
                cur_z = cur_z + drift * step_dt
            accum_var = accum_var + (sigma ** 2) * step_dt

        return cur_z, accum_var

    def kalman_update(
        self,
        z_prior: torch.Tensor,
        obs_emb: torch.Tensor,
        obs_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Update latent state ONLY where obs_mask == 1 (absent visits stay unmodified)."""
        obs_z = self.obs_proj(obs_emb)
        gain = self.obs_precision(torch.cat([obs_emb, z_prior], dim=-1))
        z_post = self.update_norm(z_prior + gain * (obs_z - z_prior))
        m = obs_mask.view(-1, 1).to(z_prior.dtype)
        return m * z_post + (1.0 - m) * z_prior

    def forward(
        self,
        obs_seq: torch.Tensor,
        obs_mask: torch.Tensor,
        visit_times: torch.Tensor,
        c_mol: torch.Tensor,
        u_mech_seq: torch.Tensor,
        mc_samples: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run continuous-time Neural SDE across T irregular visits.

        Args:
            obs_seq: Imaging visit embeddings [B, T, obs_dim].
            obs_mask: Binary availability mask [B, T] (1 = observed, 0 = missing).
            visit_times: Relative continuous timestamps [B, T] (normalized, non-decreasing).
            c_mol: Molecular/clinical context embedding [B, clinical_dim].
            u_mech_seq: Mechanistic drug-class vector active during each interval [B, T, 6].
            mc_samples: Number of Monte Carlo SDE trajectories (default: 2 train / 8 eval).

        Returns:
            Dict containing:
                z_traj_mean: [B, T, latent_dim] mean latent trajectory at each visit
                z_traj_var:  [B, T, latent_dim] epistemic + diffusion trajectory variance
                z_samples:   [S, B, T, latent_dim] individual stochastic sample trajectories
        """
        bsz, num_visits, _ = obs_seq.shape
        n_samples = mc_samples if mc_samples is not None else (2 if self.training else 8)

        z0_mu = self.init_mean(c_mol)
        if self.zero_diffusion:
            z0_std = torch.zeros_like(z0_mu)
        else:
            z0_std = torch.exp(0.5 * torch.clamp(self.init_logvar(c_mol), min=-6.0, max=1.0))

        # Vectorize all S Monte Carlo trajectories into [S * B, ...] for 10x+ faster CUDA execution
        sb = n_samples * bsz
        z0_mu_rep = z0_mu.unsqueeze(0).expand(n_samples, -1, -1).reshape(sb, self.latent_dim)
        z0_std_rep = z0_std.unsqueeze(0).expand(n_samples, -1, -1).reshape(sb, self.latent_dim)
        c_mol_rep = c_mol.unsqueeze(0).expand(n_samples, -1, -1).reshape(sb, -1)
        obs_rep = obs_seq.unsqueeze(0).expand(n_samples, -1, -1, -1).reshape(sb, num_visits, -1)
        mask_rep = obs_mask.unsqueeze(0).expand(n_samples, -1, -1).reshape(sb, num_visits)
        times_rep = visit_times.unsqueeze(0).expand(n_samples, -1, -1).reshape(sb, num_visits)
        u_rep = u_mech_seq.unsqueeze(0).expand(n_samples, -1, -1, -1).reshape(sb, num_visits, -1)

        eps0 = torch.randn_like(z0_mu_rep) if n_samples > 1 else torch.zeros_like(z0_mu_rep)
        z_cur = z0_mu_rep + z0_std_rep * eps0

        traj_t = []
        var_t = []
        for k in range(num_visits):
            if k > 0:
                dt = (times_rep[:, k] - times_rep[:, k - 1]).unsqueeze(-1)
                z_cur, diff_v = self.propagate(
                    z=z_cur,
                    c_mol=c_mol_rep,
                    u_mech=u_rep[:, k],
                    dt=dt,
                    stochastic=(n_samples > 1),
                )
            else:
                diff_v = z0_std_rep ** 2

            z_cur = self.kalman_update(z_cur, obs_rep[:, k], mask_rep[:, k])
            traj_t.append(z_cur.reshape(n_samples, bsz, self.latent_dim))
            var_t.append(diff_v.reshape(n_samples, bsz, self.latent_dim))

        z_samples = torch.stack(traj_t, dim=2)                 # [S, B, T, D]
        diff_var_mean = torch.stack(var_t, dim=2).mean(dim=0)  # [B, T, D]
        z_mean = z_samples.mean(dim=0)
        epistemic_var = z_samples.var(dim=0, unbiased=False) if n_samples > 1 else torch.zeros_like(z_mean)
        total_var = epistemic_var + diff_var_mean

        return {
            "z_traj_mean": z_mean,
            "z_traj_var": total_var,
            "z_samples": z_samples,
        }
