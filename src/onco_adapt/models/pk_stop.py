"""Unified Multimodal PK-STOP Model for Breast Cancer pCR Prediction.

Integrates three authentic clinical modalities:
  1. 4D Longitudinal DCE-MRI (via BPE-Anchored PK-Habitat 3D Encoder)
  2. Structured Clinical & Molecular Biomarkers (with explicit missingness masks)
  3. Mechanistic Pharmacological Regimen Vectors & Continuous Visit Timestamps
     (via Mechanistically Disentangled Latent Neural SDE)

Outputs per-visit calibrated logits, epistemic trajectory uncertainty, and expected
Value-of-Information (VoI) scores driving Bi-Level Conformal Optimal Stopping.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from onco_adapt.models.mechanistic_sde import MechanisticNeuralSDE
from onco_adapt.models.pk_habitat import PKHabitat3DEncoder


class ClinicalMolecularEncoder(nn.Module):
    """Encodes numeric/binary clinical-molecular biomarkers + explicit missingness mask."""

    def __init__(self, num_features: int, out_dim: int = 32):
        super().__init__()
        # Takes concatenated [scaled_values, observed_mask] so missing != zero
        self.net = nn.Sequential(
            nn.Linear(num_features * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, clin_vals: torch.Tensor, clin_mask: torch.Tensor) -> torch.Tensor:
        masked_vals = clin_vals * clin_mask
        return self.net(torch.cat([masked_vals, clin_mask], dim=-1))


class PKStopModel(nn.Module):
    """End-to-End Multimodal PK-STOP Architecture."""

    def __init__(
        self,
        num_clinical_features: int = 6,
        drug_mech_dim: int = 6,
        latent_dim: int = 64,
        clinical_dim: int = 32,
        base_channels: int = 16,
        sde_steps: int = 4,
        use_pk_maps: bool = True,
        use_habitat_pooling: bool = True,
        use_mechanistic_sde: bool = True,
    ):
        super().__init__()
        self.use_mechanistic_sde = use_mechanistic_sde
        self.latent_dim = latent_dim

        self.image_encoder = PKHabitat3DEncoder(
            embed_dim=latent_dim,
            base_channels=base_channels,
            use_pk_maps=use_pk_maps,
            use_habitat_pooling=use_habitat_pooling,
        )
        self.clinical_encoder = ClinicalMolecularEncoder(
            num_features=num_clinical_features,
            out_dim=clinical_dim,
        )

        if use_mechanistic_sde:
            self.temporal_model = MechanisticNeuralSDE(
                latent_dim=latent_dim,
                obs_dim=latent_dim,
                clinical_dim=clinical_dim,
                drug_mech_dim=drug_mech_dim,
                steps_per_interval=sde_steps,
            )
        else:
            # Clean discrete GRU ablation comparator
            self.temporal_gru = nn.GRU(
                input_size=latent_dim + drug_mech_dim + 1,
                hidden_size=latent_dim,
                batch_first=True,
            )

        # Prediction head from [z(t), c_mol] -> pCR logit
        self.pcr_head = nn.Sequential(
            nn.Linear(latent_dim + clinical_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, 1),
        )

        # Value-of-Information head estimating expected loss reduction of next upgrade/visit
        self.voi_head = nn.Sequential(
            nn.Linear(latent_dim + clinical_dim + 2, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        dce_visits: torch.Tensor,
        tumor_masks: torch.Tensor,
        visit_mask: torch.Tensor,
        visit_times: torch.Tensor,
        clin_vals: torch.Tensor,
        clin_mask: torch.Tensor,
        drug_mech_seq: torch.Tensor,
        phase_mode: str = "full",
        mc_samples: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass across B patients and T longitudinal visits.

        Args:
            dce_visits:    [B, T, P, D, H, W] multi-phase 3D DCE-MRI tensor.
            tumor_masks:   [B, T, 1, D, H, W] binary tumor masks (baseline or visit-specific).
            visit_mask:    [B, T] binary indicator (1 = visit observed, 0 = missing).
            visit_times:   [B, T] continuous elapsed times since T0 (normalized).
            clin_vals:     [B, F_clin] standardized clinical/molecular values.
            clin_mask:     [B, F_clin] clinical availability mask.
            drug_mech_seq: [B, T, 6] mechanistic drug-class vectors.
            phase_mode:    'abbreviated' (pre + early) or 'full' (pre + early + delayed/SER).
        """
        bsz, num_visits, n_phases, d, h, w = dce_visits.shape

        # Encode all visits cleanly via shared PK-Habitat 3D encoder
        flat_dce = dce_visits.reshape(bsz * num_visits, n_phases, d, h, w)
        flat_mask = tumor_masks.reshape(bsz * num_visits, 1, d, h, w)
        img_out = self.image_encoder(flat_dce, flat_mask, phase_mode=phase_mode)
        obs_seq = img_out["embedding"].reshape(bsz, num_visits, self.latent_dim)

        c_mol = self.clinical_encoder(clin_vals, clin_mask)  # [B, clinical_dim]
        c_mol_seq = c_mol.unsqueeze(1).expand(-1, num_visits, -1)

        if self.use_mechanistic_sde:
            sde_out = self.temporal_model(
                obs_seq=obs_seq,
                obs_mask=visit_mask,
                visit_times=visit_times,
                c_mol=c_mol,
                u_mech_seq=drug_mech_seq,
                mc_samples=mc_samples,
            )
            z_samples = sde_out["z_samples"]  # [S, B, T, D]
            n_s = z_samples.shape[0]
            c_exp = c_mol_seq.unsqueeze(0).expand(n_s, -1, -1, -1)
            sample_logits = self.pcr_head(torch.cat([z_samples, c_exp], dim=-1)).squeeze(-1)  # [S, B, T]
            sample_probs = torch.sigmoid(sample_logits)

            logits = sample_logits.mean(dim=0)  # [B, T]
            probs = sample_probs.mean(dim=0)    # [B, T]
            prob_std = sample_probs.std(dim=0, unbiased=False) if n_s > 1 else torch.zeros_like(probs)
            z_mean = sde_out["z_traj_mean"]
            z_var_scalar = sde_out["z_traj_var"].mean(dim=-1)  # [B, T]
            epistemic_unc = prob_std + 0.1 * torch.sqrt(z_var_scalar.clamp(min=1e-6))
        else:
            dt = torch.zeros_like(visit_times)
            dt[:, 1:] = visit_times[:, 1:] - visit_times[:, :-1]
            masked_obs = obs_seq * visit_mask.unsqueeze(-1)
            gru_in = torch.cat([masked_obs, drug_mech_seq, dt.unsqueeze(-1)], dim=-1)
            z_mean, _ = self.temporal_gru(gru_in)
            logits = self.pcr_head(torch.cat([z_mean, c_mol_seq], dim=-1)).squeeze(-1)
            probs = torch.sigmoid(logits)
            epistemic_unc = torch.zeros_like(probs)

        # Estimate Expected Value-of-Information (VoI) for next phase/visit acquisition
        voi_in = torch.cat(
            [z_mean, c_mol_seq, probs.unsqueeze(-1), epistemic_unc.unsqueeze(-1)],
            dim=-1,
        )
        expected_voi = self.voi_head(voi_in).squeeze(-1)  # [B, T]

        return {
            "logits": logits,
            "probs": probs,
            "epistemic_unc": epistemic_unc,
            "expected_voi": expected_voi,
            "z_traj_mean": z_mean,
            "habitat_summary": img_out["habitat_summary"].reshape(bsz, num_visits, -1),
        }


def compute_pk_stop_loss(
    out_ab: Dict[str, torch.Tensor],
    out_full: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    lambda_ab: float = 0.5,
    lambda_voi: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """Multi-landmark + Bi-Level VoI training loss strictly on legal training states.

    - Trains both Abbreviated and Full phase predictions across all legal landmarks.
    - Trains the VoI head against actual observed BCE reduction between Abbreviated -> Full
      (or visit k -> k+1) computed ONLY on training patients (stopgrad targets).
    """
    y = targets.float().unsqueeze(1).expand_as(out_full["logits"])

    bce_full = F.binary_cross_entropy_with_logits(out_full["logits"], y, reduction="none")
    bce_ab = F.binary_cross_entropy_with_logits(out_ab["logits"], y, reduction="none")

    loss_full = bce_full.mean()
    loss_ab = bce_ab.mean()

    # Observed phase-upgrade loss reduction (clamped >= 0, detached target)
    voi_target = torch.clamp((bce_ab - bce_full).detach(), min=0.0)
    loss_voi = F.smooth_l1_loss(out_ab["expected_voi"], voi_target)

    total = loss_full + lambda_ab * loss_ab + lambda_voi * loss_voi
    return {
        "total_loss": total,
        "loss_full": loss_full,
        "loss_ab": loss_ab,
        "loss_voi": loss_voi,
    }
