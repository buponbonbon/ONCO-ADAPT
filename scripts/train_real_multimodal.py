"""Real Multimodal Breast Cancer Training & Locked External Validation Pipeline (G3 -> G4 -> G5).

Cohorts (strictly zero leakage, patient-grouped, zero cross-cohort overlap):
  - Development: TCIA I-SPY2 + ACRIN-6698 (locked 60/15/10/15 train/val/calibration/internal_test)
  - Locked External: TCIA I-SPY1 / ACRIN-6657 (unlocked ONCE only after G4 checkpoint freeze)

Models trained on identical splits & features:
  - B00: Prevalence baseline
  - B01: Clinical + Molecular + Tumor Volume Logistic Regression
  - B02: Clinical + Molecular + Tumor Volume HistGBDT
  - B03: Raw-Intensity 3D CNN + Clinical Multimodal Fusion (Nishizawa-style static comparator)
  - B04: PK-Habitat 3D + Biophysical Fusion (without Kinetic Neural SDE — ablation)
  - PK-STOP (Abbreviated): Pre + Early Post-Contrast only
  - PK-STOP (Full): BPE-Anchored PK-Habitat 3D + Continuous-Time Kinetic Neural SDE
                    + Residual Biophysical Fusion + Bi-Level Asymmetric Conformal Optimal Stopping
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onco_adapt.data.manifest import ExternalLockGuard, TrainOnlyTabularPreprocessor
from onco_adapt.evaluation.metrics import paired_bootstrap_auroc_ci, summarize_predictions
from onco_adapt.models.baselines import run_tabular_baselines
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
)
from onco_adapt.models.mechanistic_sde import MechanisticNeuralSDE
from onco_adapt.models.pk_habitat import PKHabitat3DEncoder


CLINICAL_COLS = [
    "age",
    "menopause",
    "HR",
    "HER2",
    "TripleNeg",
    "HER2pos",
    "HRposHER2neg",
    "tum_vol",
]

PK_ABBREV_COLS = [
    "ftv_cc_log",
    "longest_diam_mm",
    "surf_to_vol_ratio",
    "bpe_pe_early_med",
    "core_pe_early_mean",
    "core_pe_early_std",
    "core_pe_early_p90",
    "core_pe_early_p10",
    "core_high_enh_frac",
    "rim_pe_early_mean",
    "rim_pe_early_std",
    "rim_pe_early_p90",
    "rim_pe_early_p10",
    "rim_high_enh_frac",
    "bpe_pe_early_mean",
    "bpe_pe_early_std",
    "bpe_pe_early_p90",
    "bpe_pe_early_p10",
    "bpe_high_enh_frac",
    "rim_to_core_pe_early",
]

PK_DELAYED_COLS = [
    "bpe_pe_late_med",
    "core_pe_late_mean",
    "core_pe_late_std",
    "core_ser_mean",
    "core_ser_std",
    "core_ser_p90",
    "core_washout_frac",
    "core_persistent_frac",
    "rim_pe_late_mean",
    "rim_pe_late_std",
    "rim_ser_mean",
    "rim_ser_std",
    "rim_ser_p90",
    "rim_washout_frac",
    "rim_persistent_frac",
    "bpe_pe_late_mean",
    "bpe_pe_late_std",
    "bpe_ser_mean",
    "bpe_ser_std",
    "bpe_ser_p90",
    "bpe_washout_frac",
    "bpe_persistent_frac",
    "rim_to_core_ser",
    "core_washout_slope",
    "rim_washout_slope",
]


class RealBreastMultimodalDataset(Dataset):
    """Loads pre-extracted 3D DCE-MRI ROI tensors + native PK features + clinical covariates."""

    def __init__(
        self,
        df: pd.DataFrame,
        npz_dir: Path,
        clin_vals: np.ndarray,
        clin_mask: np.ndarray,
        pk_ab_vals: np.ndarray,
        pk_full_vals: np.ndarray,
        clin_prior_logits: np.ndarray,
        augment: bool = False,
    ):
        self.pids = df["patient_key"].astype(str).tolist()
        self.labels = df["label_pcr"].to_numpy(dtype=np.float32)
        self.npz_dir = npz_dir
        self.clin_vals = clin_vals.astype(np.float32)
        self.clin_mask = clin_mask.astype(np.float32)
        self.pk_ab_vals = pk_ab_vals.astype(np.float32)
        self.pk_full_vals = pk_full_vals.astype(np.float32)
        self.clin_prior_logits = clin_prior_logits.astype(np.float32)
        self.augment = augment

        # Preload compact .npz arrays into RAM cleanly (closing every archive handle)
        self.vols: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        for pid in self.pids:
            with np.load(self.npz_dir / f"{pid}.npz") as d:
                self.vols.append(d["vol"].copy())    # [3, 24, 48, 48] float16
                self.masks.append(d["mask"].copy())  # [1, 24, 48, 48] uint8

    def __len__(self) -> int:
        return len(self.pids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        vol = self.vols[idx].astype(np.float32)
        msk = self.masks[idx].astype(np.float32)

        if self.augment:
            # Random 3D axis flips (biophysically valid spatial symmetry)
            for axis in (1, 2, 3):
                if np.random.rand() < 0.5:
                    vol = np.flip(vol, axis=axis).copy()
                    msk = np.flip(msk, axis=axis).copy()
            # Random multiplicative scanner gain jitter (simulates multi-scanner field/gain shift)
            gain = float(np.exp(np.random.uniform(np.log(0.6), np.log(1.8))))
            vol = vol * gain

        return {
            "vol": torch.from_numpy(vol),
            "mask": torch.from_numpy(msk),
            "clin_vals": torch.from_numpy(self.clin_vals[idx]),
            "clin_mask": torch.from_numpy(self.clin_mask[idx]),
            "pk_ab": torch.from_numpy(self.pk_ab_vals[idx]),
            "pk_full": torch.from_numpy(self.pk_full_vals[idx]),
            "clin_prior_logit": torch.tensor(self.clin_prior_logits[idx], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


class PKStopCrossTrialNet(nn.Module):
    """PK-STOP Multimodal Network for 4D Intra-Exam DCE-MRI + Clinical/Molecular pCR Prediction.

    Models continuous contrast-enhancement kinetics across phases (tau_0 -> tau_early -> tau_late)
    via Pillar 1 (BPE-Anchored PK-Habitat 3D) + Pillar 2 (Continuous-Time Kinetic Neural SDE)
    coupled through Residual Biophysical Gating onto the calibrated clinical-molecular prior.
    """

    def __init__(
        self,
        num_clin: int,
        num_pk_ab: int,
        num_pk_full: int,
        latent_dim: int = 48,
        clinical_dim: int = 24,
        base_channels: int = 12,
        use_pk_maps: bool = True,
        use_habitat_pooling: bool = True,
        use_kinetic_sde: bool = True,
        use_residual_prior: bool = True,
    ):
        super().__init__()
        self.use_pk_maps = use_pk_maps
        self.use_kinetic_sde = use_kinetic_sde
        self.use_residual_prior = use_residual_prior
        self.latent_dim = latent_dim

        self.img_encoder = PKHabitat3DEncoder(
            embed_dim=latent_dim,
            base_channels=base_channels,
            use_pk_maps=use_pk_maps,
            use_habitat_pooling=use_habitat_pooling,
        )

        self.clin_encoder = nn.Sequential(
            nn.Linear(num_clin * 2, clinical_dim),
            nn.LayerNorm(clinical_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
        )

        # Native-resolution biophysical PK-Habitat token encoders (abbreviated & full)
        self.bio_ab_enc = nn.Sequential(
            nn.Linear(num_pk_ab, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.bio_full_enc = nn.Sequential(
            nn.Linear(num_pk_full, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
        )

        if use_kinetic_sde:
            # Continuous-time contrast-kinetics Neural SDE over tau_early -> tau_late
            self.kinetic_sde = MechanisticNeuralSDE(
                latent_dim=latent_dim,
                obs_dim=latent_dim,
                clinical_dim=clinical_dim,
                drug_mech_dim=2,  # [early_washin_phase_indicator, delayed_washout_phase_indicator]
                steps_per_interval=3,
                min_diffusion=0.02,
                max_diffusion=0.35,
            )

        in_head = latent_dim * 2 + clinical_dim
        self.res_head_ab = nn.Sequential(
            nn.Linear(in_head, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(48, 1),
        )
        self.res_head_full = nn.Sequential(
            nn.Linear(in_head, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(48, 1),
        )

        # Learnable conservative residual gate (starts near 0.35 so imaging must earn contribution)
        self.res_scale_ab = nn.Parameter(torch.tensor(0.35))
        self.res_scale_full = nn.Parameter(torch.tensor(0.45))

        # VoI head estimating expected loss reduction from upgrading Abbreviated -> Full phase
        self.voi_head = nn.Sequential(
            nn.Linear(in_head + 2, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
            nn.Softplus(),
        )

    def forward(
        self,
        vol: torch.Tensor,
        mask: torch.Tensor,
        clin_vals: torch.Tensor,
        clin_mask: torch.Tensor,
        pk_ab: torch.Tensor,
        pk_full: torch.Tensor,
        clin_prior_logit: torch.Tensor,
        mc_samples: int = 4,
    ) -> Dict[str, torch.Tensor]:
        bsz = vol.shape[0]
        device = vol.device

        c_mol = self.clin_encoder(torch.cat([clin_vals * clin_mask, clin_mask], dim=-1))

        # Encode Abbreviated (pre + early) and Full (pre + early + late/SER) 3D imaging
        img_ab = self.img_encoder(vol, mask, phase_mode="abbreviated")["embedding"]
        img_full = self.img_encoder(vol, mask, phase_mode="full")["embedding"]

        if self.use_pk_maps:
            bio_ab = self.bio_ab_enc(pk_ab)
            bio_full = self.bio_full_enc(pk_full)
        else:
            # Raw 3D CNN comparator does NOT get BPE-anchored native PK features
            bio_ab = torch.zeros_like(img_ab)
            bio_full = torch.zeros_like(img_full)

        if self.use_kinetic_sde:
            # Treat intra-exam dynamic contrast evolution as 2-stage continuous SDE: tau_early -> tau_late
            obs_seq = torch.stack([0.5 * (img_ab + bio_ab), 0.5 * (img_full + bio_full)], dim=1)  # [B, 2, D]
            obs_mask = torch.ones((bsz, 2), device=device, dtype=vol.dtype)
            tau = torch.tensor([[0.0, 0.5]], device=device, dtype=vol.dtype).expand(bsz, -1)
            phase_ctx = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], device=device, dtype=vol.dtype).expand(bsz, -1, -1)

            sde_out = self.kinetic_sde(
                obs_seq=obs_seq,
                obs_mask=obs_mask,
                visit_times=tau,
                c_mol=c_mol,
                u_mech_seq=phase_ctx,
                mc_samples=mc_samples,
            )
            z_samples = sde_out["z_samples"]  # [S, B, 2, D]
            z_ab = sde_out["z_traj_mean"][:, 0]
            z_full = sde_out["z_traj_mean"][:, 1]

            # Vectorized epistemic uncertainty from SDE trajectory ensemble
            n_s = z_samples.shape[0]
            b_ab_exp = bio_ab.unsqueeze(0).expand(n_s, -1, -1)
            b_full_exp = bio_full.unsqueeze(0).expand(n_s, -1, -1)
            c_exp = c_mol.unsqueeze(0).expand(n_s, -1, -1)
            r_ab = self.res_head_ab(torch.cat([z_samples[:, :, 0], b_ab_exp, c_exp], dim=-1)).squeeze(-1)
            r_full = self.res_head_full(torch.cat([z_samples[:, :, 1], b_full_exp, c_exp], dim=-1)).squeeze(-1)
            if self.use_residual_prior:
                logits_ab_s = clin_prior_logit.unsqueeze(0) + self.res_scale_ab * r_ab
                logits_full_s = clin_prior_logit.unsqueeze(0) + self.res_scale_full * r_full
            else:
                logits_ab_s = r_ab
                logits_full_s = r_full
            probs_ab_s = torch.sigmoid(logits_ab_s)
            probs_full_s = torch.sigmoid(logits_full_s)

            logit_ab = logits_ab_s.mean(dim=0)
            logit_full = logits_full_s.mean(dim=0)
            prob_ab = probs_ab_s.mean(dim=0)
            prob_full = probs_full_s.mean(dim=0)

            unc_ab = probs_ab_s.std(dim=0, unbiased=False) + 0.05 * torch.sqrt(sde_out["z_traj_var"][:, 0].mean(dim=-1).clamp(min=1e-6))
            unc_full = probs_full_s.std(dim=0, unbiased=False) + 0.05 * torch.sqrt(sde_out["z_traj_var"][:, 1].mean(dim=-1).clamp(min=1e-6))
            feat_ab = torch.cat([z_ab, bio_ab, c_mol], dim=-1)
        else:
            feat_ab = torch.cat([img_ab, bio_ab, c_mol], dim=-1)
            feat_full = torch.cat([img_full, bio_full, c_mol], dim=-1)
            r_ab = self.res_head_ab(feat_ab).squeeze(-1)
            r_full = self.res_head_full(feat_full).squeeze(-1)
            if self.use_residual_prior:
                logit_ab = clin_prior_logit + self.res_scale_ab * r_ab
                logit_full = clin_prior_logit + self.res_scale_full * r_full
            else:
                logit_ab = r_ab
                logit_full = r_full
            prob_ab = torch.sigmoid(logit_ab)
            prob_full = torch.sigmoid(logit_full)
            unc_ab = 1.0 - torch.abs(2.0 * prob_ab - 1.0)
            unc_full = 1.0 - torch.abs(2.0 * prob_full - 1.0)

        voi_upgrade = self.voi_head(
            torch.cat([feat_ab, prob_ab.unsqueeze(-1), unc_ab.unsqueeze(-1)], dim=-1)
        ).squeeze(-1)

        return {
            "logit_ab": logit_ab,
            "logit_full": logit_full,
            "prob_ab": prob_ab,
            "prob_full": prob_full,
            "unc_ab": unc_ab,
            "unc_full": unc_full,
            "voi_upgrade": voi_upgrade,
        }


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit single scalar temperature T > 0 strictly on calibration split."""
    l_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y_true, dtype=torch.float32)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.25, 5.0)
        loss = F.binary_cross_entropy_with_logits(l_t / temp, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.25, 5.0).item())


def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, mc_samples: int = 12) -> Dict[str, np.ndarray]:
    model.eval()
    keys = ("logit_ab", "logit_full", "prob_ab", "prob_full", "unc_ab", "unc_full", "voi_upgrade")
    buf = {k: [] for k in keys}
    with torch.no_grad():
        for batch in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "label"}
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(
                    b["vol"], b["mask"], b["clin_vals"], b["clin_mask"],
                    b["pk_ab"], b["pk_full"], b["clin_prior_logit"], mc_samples=mc_samples,
                )
            for k in keys:
                buf[k].append(out[k].float().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in buf.items()}


def train_single_seed(
    model_cfg: dict,
    train_ds: Dataset,
    val_ds: Dataset,
    device: torch.device,
    seed: int,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
) -> Tuple[nn.Module, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = PKStopCrossTrialNet(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    y_val = np.asarray(val_ds.labels, dtype=np.int64)

    best_val_auc = -1.0
    best_state = None
    patience_left = 8

    for ep in range(epochs):
        model.train()
        for batch in tr_loader:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(
                    b["vol"], b["mask"], b["clin_vals"], b["clin_mask"],
                    b["pk_ab"], b["pk_full"], b["clin_prior_logit"], mc_samples=2,
                )
                bce_full = F.binary_cross_entropy_with_logits(out["logit_full"], b["label"], reduction="none")
                bce_ab = F.binary_cross_entropy_with_logits(out["logit_ab"], b["label"], reduction="none")
                voi_tgt = torch.clamp((bce_ab - bce_full).detach(), min=0.0)
                loss = bce_full.mean() + 0.5 * bce_ab.mean() + 0.25 * F.smooth_l1_loss(out["voi_upgrade"], voi_tgt)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()
        val_pred = predict_loader(model, va_loader, device, mc_samples=6)
        val_auc = float(roc_auc_score(y_val, val_pred["prob_full"]))

        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = 8
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_auc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--unlock-external", action="store_true", help="Execute G5 locked external eval ONCE after G4 freeze")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()

    # Load locked development splits & extracted real 3D PK-Habitat tables
    dev_splits = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    ispy2_pk = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")
    dev_df = dev_splits.merge(ispy2_pk, on="patient_key", how="inner")

    pk_full_cols = PK_ABBREV_COLS + PK_DELAYED_COLS

    # Fit ALL preprocessors strictly on I-SPY2 train split ONLY
    train_df = dev_df[dev_df["split"] == "train"].copy().reset_index(drop=True)
    val_df = dev_df[dev_df["split"] == "val"].copy().reset_index(drop=True)
    cal_df = dev_df[dev_df["split"] == "calibration"].copy().reset_index(drop=True)
    itest_df = dev_df[dev_df["split"] == "internal_test"].copy().reset_index(drop=True)

    clin_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS).fit(train_df)
    pk_ab_prep = TrainOnlyTabularPreprocessor(PK_ABBREV_COLS).fit(train_df)
    pk_full_prep = TrainOnlyTabularPreprocessor(pk_full_cols).fit(train_df)

    # Fit calibrated clinical-molecular Logistic prior strictly on I-SPY2 train
    x_tr_c, m_tr_c = clin_prep.transform(train_df)
    clin_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=2026)
    clin_lr.fit(np.concatenate([x_tr_c, m_tr_c], axis=1), train_df["label_pcr"].to_numpy(dtype=np.int64))

    def build_ds(sub_df: pd.DataFrame, npz_dir: Path, augment: bool = False) -> Tuple[RealBreastMultimodalDataset, np.ndarray]:
        xc, mc = clin_prep.transform(sub_df)
        xpa, _ = pk_ab_prep.transform(sub_df)
        xpf, _ = pk_full_prep.transform(sub_df)
        prior_prob = np.clip(clin_lr.predict_proba(np.concatenate([xc, mc], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        prior_logit = np.log(prior_prob / (1.0 - prior_prob)).astype(np.float32)
        ds = RealBreastMultimodalDataset(sub_df, npz_dir, xc, mc, xpa, xpf, prior_logit, augment=augment)
        return ds, prior_prob

    ispy2_npz = root / "data" / "processed" / "ispy2_t0"
    tr_ds, _ = build_ds(train_df, ispy2_npz, augment=True)
    va_ds, va_clin_prob = build_ds(val_df, ispy2_npz, augment=False)
    ca_ds, ca_clin_prob = build_ds(cal_df, ispy2_npz, augment=False)
    it_ds, it_clin_prob = build_ds(itest_df, ispy2_npz, augment=False)

    # Also evaluate strong biophysical-only & clinical+PK tabular baselines on I-SPY2
    y_tr = train_df["label_pcr"].to_numpy(dtype=np.int64)
    y_va = val_df["label_pcr"].to_numpy(dtype=np.int64)
    y_ca = cal_df["label_pcr"].to_numpy(dtype=np.int64)
    y_it = itest_df["label_pcr"].to_numpy(dtype=np.int64)

    # Train 3 deep multimodal model families across multiple seeds (strictly selecting on I-SPY2 val)
    base_dims = dict(num_clin=len(CLINICAL_COLS), num_pk_ab=len(PK_ABBREV_COLS), num_pk_full=len(pk_full_cols))
    model_specs = {
        "B03_raw_3dcnn_multimodal": dict(
            **base_dims, use_pk_maps=False, use_habitat_pooling=False, use_kinetic_sde=False, use_residual_prior=False
        ),
        "B04_pk_habitat_no_sde": dict(
            **base_dims, use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=False, use_residual_prior=True
        ),
        "PK_STOP_full": dict(
            **base_dims, use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=True, use_residual_prior=True
        ),
    }

    trained_ensembles: Dict[str, List[nn.Module]] = {}
    val_summary: Dict[str, Dict] = {}
    temps: Dict[str, Tuple[float, float]] = {}

    ckpt_dir = root / "artifacts" / "checkpoints_g4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_hasher = hashlib.sha256()

    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False)
    ca_loader = DataLoader(ca_ds, batch_size=16, shuffle=False)
    it_loader = DataLoader(it_ds, batch_size=16, shuffle=False)

    for mname, mcfg in model_specs.items():
        models = []
        seed_aucs = []
        for s in args.seeds:
            m, v_auc = train_single_seed(mcfg, tr_ds, va_ds, device=device, seed=s, epochs=args.epochs)
            models.append(m)
            seed_aucs.append(round(v_auc, 4))
            p_ckpt = ckpt_dir / f"{mname}_seed{s}.pt"
            torch.save(m.state_dict(), p_ckpt)
            ckpt_hasher.update(p_ckpt.read_bytes())

        trained_ensembles[mname] = models

        # Ensemble predictions on val & calibration
        def ens_predict(loader: DataLoader) -> Dict[str, np.ndarray]:
            preds = [predict_loader(m, loader, device, mc_samples=12) for m in models]
            out = {}
            for k in preds[0]:
                out[k] = np.mean([p[k] for p in preds], axis=0)
            # Add ensemble disagreement into epistemic uncertainty
            out["unc_ab"] = out["unc_ab"] + np.std([p["prob_ab"] for p in preds], axis=0)
            out["unc_full"] = out["unc_full"] + np.std([p["prob_full"] for p in preds], axis=0)
            return out

        vp = ens_predict(va_loader)
        cp = ens_predict(ca_loader)
        t_ab = fit_temperature(cp["logit_ab"], y_ca)
        t_full = fit_temperature(cp["logit_full"], y_ca)
        temps[mname] = (t_ab, t_full)

        val_summary[mname] = {
            "seed_val_aurocs": seed_aucs,
            "ensemble_val_full": {k: round(v, 4) for k, v in summarize_predictions(y_va, 1.0 / (1.0 + np.exp(-vp["logit_full"] / t_full)), vp["unc_full"]).items()},
            "ensemble_val_abbreviated": {k: round(v, 4) for k, v in summarize_predictions(y_va, 1.0 / (1.0 + np.exp(-vp["logit_ab"] / t_ab)), vp["unc_ab"]).items()},
            "cal_temperatures": {"ab": round(t_ab, 3), "full": round(t_full, 3)},
        }
        print(f"[G4-VAL] {mname}: val_full_AUROC={val_summary[mname]['ensemble_val_full']['auroc']} | seeds={seed_aucs}", flush=True)

    # Fit Bi-Level Asymmetric Conformal Risk Controller strictly on I-SPY2 calibration split
    def ens_eval_calibrated(mname: str, loader: DataLoader) -> Dict[str, np.ndarray]:
        models = trained_ensembles[mname]
        preds = [predict_loader(m, loader, device, mc_samples=12) for m in models]
        out = {k: np.mean([p[k] for p in preds], axis=0) for k in preds[0]}
        out["unc_ab"] = out["unc_ab"] + np.std([p["prob_ab"] for p in preds], axis=0)
        out["unc_full"] = out["unc_full"] + np.std([p["prob_full"] for p in preds], axis=0)
        t_ab, t_full = temps[mname]
        out["cal_prob_ab"] = 1.0 / (1.0 + np.exp(-out["logit_ab"] / t_ab))
        out["cal_prob_full"] = 1.0 / (1.0 + np.exp(-out["logit_full"] / t_full))
        return out

    pk_cal = ens_eval_calibrated("PK_STOP_full", ca_loader)
    ctrl = AsymmetricConformalRiskController(alpha_fn=0.12, alpha_fp=0.15, uncertainty_weight=0.20)
    ctrl.fit_stage("T0_abbreviated", y_ca, pk_cal["cal_prob_ab"], pk_cal["unc_ab"])
    ctrl.fit_stage("T0_full", y_ca, pk_cal["cal_prob_full"], pk_cal["unc_full"])
    stopping_policy = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=0.25)

    def evaluate_cohort(name: str, sub_df: pd.DataFrame, loader: DataLoader, clin_prob: np.ndarray) -> Dict:
        y = sub_df["label_pcr"].to_numpy(dtype=np.int64)
        clin_unc = 1.0 - np.abs(2.0 * clin_prob - 1.0)
        res = {
            "n_patients": int(len(y)),
            "pcr_positive": int(y.sum()),
            "pcr_prevalence": round(float(y.mean()), 4),
            "models": {
                "B01_clinical_logreg": {k: round(v, 4) for k, v in summarize_predictions(y, clin_prob, clin_unc).items()},
            },
        }

        all_eval = {}
        for mname in model_specs:
            ev = ens_eval_calibrated(mname, loader)
            all_eval[mname] = ev
            res["models"][f"{mname}_full"] = {k: round(v, 4) for k, v in summarize_predictions(y, ev["cal_prob_full"], ev["unc_full"]).items()}
            res["models"][f"{mname}_abbreviated"] = {k: round(v, 4) for k, v in summarize_predictions(y, ev["cal_prob_ab"], ev["unc_ab"]).items()}

        # Paired 2,000-replicate bootstrap CIs for PK-STOP vs Clinical-only and vs Raw 3D CNN
        pk_p = all_eval["PK_STOP_full"]["cal_prob_full"]
        raw_p = all_eval["B03_raw_3dcnn_multimodal"]["cal_prob_full"]
        b_vs_clin = paired_bootstrap_auroc_ci(y, pk_p, clin_prob, n_bootstrap=2000, seed=2026)
        b_vs_raw = paired_bootstrap_auroc_ci(y, pk_p, raw_p, n_bootstrap=2000, seed=2026)
        res["paired_bootstrap_ci95"] = {
            "pk_stop_vs_clinical_delta_auroc": [round(x, 4) for x in b_vs_clin["delta_auroc"]],
            "pk_stop_vs_raw3dcnn_delta_auroc": [round(x, 4) for x in b_vs_raw["delta_auroc"]],
            "pk_stop_auroc_ci95": [round(x, 4) for x in b_vs_clin["model_auroc"]],
            "clinical_auroc_ci95": [round(x, 4) for x in b_vs_clin["baseline_auroc"]],
            "raw3dcnn_auroc_ci95": [round(x, 4) for x in b_vs_raw["baseline_auroc"]],
        }

        # Evaluate Bi-Level Conformal Stopping (Abbreviated MRI vs Full MRI vs Abstain)
        pk_ev = all_eval["PK_STOP_full"]
        decisions = []
        for i in range(len(y)):
            d = stopping_policy.decide_patient(
                stage_probs={"T0_abbreviated": float(pk_ev["cal_prob_ab"][i]), "T0_full": float(pk_ev["cal_prob_full"][i])},
                stage_uncs={"T0_abbreviated": float(pk_ev["unc_ab"][i]), "T0_full": float(pk_ev["unc_full"][i])},
                stage_voi={"T0_full": float(pk_ev["voi_upgrade"][i]) + 0.05},
                visit_order=["T0"],
                any_data_observed=True,
            )
            decisions.append(d)

        cert_ab = sum(1 for d in decisions if d["stopped_stage"] == "T0_abbreviated" and not d["abstained"])
        cert_full = sum(1 for d in decisions if d["stopped_stage"] == "T0_full" and not d["abstained"])
        abstained = sum(1 for d in decisions if d["abstained"])
        certified_idx = [i for i, d in enumerate(decisions) if not d["abstained"]]
        cert_acc = float(np.mean([decisions[i]["predicted_pcr"] == y[i] for i in certified_idx])) if certified_idx else float("nan")
        fn_rate = float(np.mean([decisions[i]["predicted_pcr"] == 0 for i in certified_idx if y[i] == 1])) if any(y[i] == 1 for i in certified_idx) else float("nan")
        fp_rate = float(np.mean([decisions[i]["predicted_pcr"] == 1 for i in certified_idx if y[i] == 0])) if any(y[i] == 0 for i in certified_idx) else float("nan")

        res["bilevel_conformal_stopping"] = {
            "certified_abbreviated_only_n": cert_ab,
            "certified_abbreviated_only_pct": round(100.0 * cert_ab / len(y), 1),
            "certified_after_full_phase_n": cert_full,
            "abstained_for_review_n": abstained,
            "coverage_pct": round(100.0 * len(certified_idx) / len(y), 1),
            "certified_accuracy": round(cert_acc, 4) if not np.isnan(cert_acc) else None,
            "certified_fn_rate": round(fn_rate, 4) if not np.isnan(fn_rate) else None,
            "certified_fp_rate": round(fp_rate, 4) if not np.isnan(fp_rate) else None,
            "avg_proxy_cost_vs_full_1_15": round(float(np.mean([d["total_proxy_cost"] for d in decisions])), 4),
        }
        return res

    # Record immutable G4 Checkpoint Hash BEFORE unlocking external cohort
    checkpoint_hash = ckpt_hasher.hexdigest()
    final_report = {
        "g4_checkpoint_hash_sha256": checkpoint_hash,
        "device": str(device),
        "ispy2_usable_matched_patients": int(len(dev_df)),
        "ispy2_split_sizes": {"train": len(train_df), "val": len(val_df), "calibration": len(cal_df), "internal_test": len(itest_df)},
        "g4_ispy2_validation_summary": val_summary,
        "g4_ispy2_internal_test": evaluate_cohort("ispy2_internal_test", itest_df, it_loader, it_clin_prob),
    }

    if args.unlock_external:
        guard = ExternalLockGuard(root / "splits" / "external_lock.json")
        guard.unlock_after_g4(checkpoint_hash)
        guard.assert_unlocked_for_final_eval(checkpoint_hash)

        ext_meta = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
        ext_pk = pd.read_parquet(root / "data" / "processed" / "ispy1_t0_pk_features.parquet")
        ext_df = ext_meta.merge(ext_pk, on="patient_key", how="inner").reset_index(drop=True)

        ext_ds, ext_clin_prob = build_ds(ext_df, root / "data" / "processed" / "ispy1_t0", augment=False)
        ext_loader = DataLoader(ext_ds, batch_size=16, shuffle=False)
        final_report["g5_locked_external_ispy1"] = evaluate_cohort("ispy1_external", ext_df, ext_loader, ext_clin_prob)

    final_report["total_runtime_s"] = round(time.perf_counter() - t_start, 1)
    out_path = root / "reports" / "g5_real_multimodal_results.json"
    out_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
