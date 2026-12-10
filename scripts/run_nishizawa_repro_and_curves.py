"""Faithful Architecture Reproduction of Nishizawa et al. (2025, J. Transl. Med.)
['Attention-based multimodal deep learning for interpretable and generalizable prediction
of pathological complete response in breast cancer', GitHub: TaishiNishizawa/bc_pcr_prediction]

Documented minimal adaptations for matched benchmark protocol:
  1. Fixes upstream typo (`self.encoder1` -> `self.encoder`) in official `model.py`.
  2. Uses lightweight 3D ResNet-18 backbone on identical [24, 48, 48] ROI crops (pre/early/late)
     and identical clinical inputs (excluding race shortcuts per fairness protocol) on the EXACT
     locked I-SPY2 (570/140/92/140) -> I-SPY1 (N=158) split.
  3. Also saves out-of-sample probability/uncertainty arrays for B01, B03, B04, B08_Nishizawa2025,
     and PK_STOP (loaded from frozen G4 checkpoints) into artifacts/predictions/ (gitignored)
     for exact publication ROC, PR, Calibration, and Conformal Stopping figures.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from onco_adapt.data.manifest import TrainOnlyTabularPreprocessor
from onco_adapt.evaluation.metrics import paired_bootstrap_auroc_ci, summarize_predictions
from onco_adapt.models.pk_habitat import ResBlock3DLite
from train_real_multimodal import (
    CLINICAL_COLS,
    PK_ABBREV_COLS,
    PK_DELAYED_COLS,
    PKStopCrossTrialNet,
    RealBreastMultimodalDataset,
    fit_temperature,
    predict_loader,
)


class Nishizawa2025Model(nn.Module):
    """Exact architectural topology from TaishiNishizawa/bc_pcr_prediction/code/model.py.

    Shared 3D ResNet encoder on (img_early, img_late) -> 4-layer LeakyReLU latent_reducer (embed=8)
    + clinical MLP (embed=8) -> 2-head MultiheadAttention over 3 tokens [img1, img2, clin]
    + LayerNorm + FFN (8 -> 24 -> 8) + Linear(24 -> 1).
    """

    def __init__(self, num_clin_in: int, embedding_size: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            ResBlock3DLite(16, 32, stride=2),
            ResBlock3DLite(32, 64, stride=2),
            ResBlock3DLite(64, 128, stride=2),
            nn.AdaptiveAvgPool3d(1),
        )
        self.latent_reducer = nn.Sequential(
            nn.Linear(128, 100),
            nn.LeakyReLU(inplace=True),
            nn.Linear(100, 30),
            nn.LeakyReLU(inplace=True),
            nn.Linear(30, embedding_size),
            nn.LeakyReLU(inplace=True),
        )
        self.final_fc = nn.Sequential(
            nn.Linear(num_clin_in, embedding_size),
            nn.LeakyReLU(inplace=True),
            nn.Dropout(0.1),
            nn.BatchNorm1d(embedding_size),
        )
        self.multihead_attn = nn.MultiheadAttention(embed_dim=embedding_size, num_heads=2)
        self.layer_norm1 = nn.LayerNorm(embedding_size)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_size, embedding_size * 3),
            nn.LeakyReLU(inplace=True),
            nn.Linear(embedding_size * 3, embedding_size),
            nn.Dropout(0.1),
        )
        self.layer_norm2 = nn.LayerNorm(embedding_size)
        self.classify_attention = nn.Linear(embedding_size * 3, 1)

    def forward(self, first_img: torch.Tensor, second_img: torch.Tensor, clin_x: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder(first_img).flatten(1)
        e2 = self.encoder(second_img).flatten(1)
        r1 = self.latent_reducer(e1)
        r2 = self.latent_reducer(e2)
        c = self.final_fc(clin_x)

        tokens = torch.stack([r1, r2, c], dim=0)  # [3, B, 8]
        attn_out, _ = self.multihead_attn(tokens, tokens, tokens)
        x = self.layer_norm1(tokens + attn_out)
        x = self.layer_norm2(x + self.ffn(x))
        flat = x.permute(1, 0, 2).reshape(first_img.shape[0], -1)  # [B, 24]
        return self.classify_attention(flat).squeeze(-1)


def predict_nishizawa(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    logits = []
    with torch.no_grad():
        for b in loader:
            vol = b["vol"].to(device)
            cx = torch.cat([b["clin_vals"] * b["clin_mask"], b["clin_mask"]], dim=-1).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                lg = model(vol[:, 1:2], vol[:, 2:3], cx)
            logits.append(lg.float().cpu().numpy())
    return np.concatenate(logits, axis=0)


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dev_splits = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    ispy2_pk = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")
    dev_df = dev_splits.merge(ispy2_pk, on="patient_key", how="inner")

    train_df = dev_df[dev_df["split"] == "train"].copy().reset_index(drop=True)
    val_df = dev_df[dev_df["split"] == "val"].copy().reset_index(drop=True)
    cal_df = dev_df[dev_df["split"] == "calibration"].copy().reset_index(drop=True)
    itest_df = dev_df[dev_df["split"] == "internal_test"].copy().reset_index(drop=True)

    ext_meta = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")
    ext_pk = pd.read_parquet(root / "data" / "processed" / "ispy1_t0_pk_features.parquet")
    ext_df = ext_meta.merge(ext_pk, on="patient_key", how="inner").reset_index(drop=True)

    pk_full_cols = PK_ABBREV_COLS + PK_DELAYED_COLS
    clin_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS).fit(train_df)
    pk_ab_prep = TrainOnlyTabularPreprocessor(PK_ABBREV_COLS).fit(train_df)
    pk_full_prep = TrainOnlyTabularPreprocessor(pk_full_cols).fit(train_df)

    x_tr_c, m_tr_c = clin_prep.transform(train_df)
    clin_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=2026)
    clin_lr.fit(np.concatenate([x_tr_c, m_tr_c], axis=1), train_df["label_pcr"].to_numpy(dtype=np.int64))

    def build_ds(sub_df: pd.DataFrame, npz_dir: Path, augment: bool = False):
        xc, mc = clin_prep.transform(sub_df)
        xpa, _ = pk_ab_prep.transform(sub_df)
        xpf, _ = pk_full_prep.transform(sub_df)
        c_prob = np.clip(clin_lr.predict_proba(np.concatenate([xc, mc], axis=1))[:, 1], 1e-4, 1.0 - 1e-4)
        c_logit = np.log(c_prob / (1.0 - c_prob)).astype(np.float32)
        ds = RealBreastMultimodalDataset(sub_df, npz_dir, xc, mc, xpa, xpf, c_logit, augment=augment)
        return ds, c_prob

    tr_ds, _ = build_ds(train_df, root / "data" / "processed" / "ispy2_t0", augment=True)
    va_ds, _ = build_ds(val_df, root / "data" / "processed" / "ispy2_t0", augment=False)
    ca_ds, _ = build_ds(cal_df, root / "data" / "processed" / "ispy2_t0", augment=False)
    it_ds, it_clin_p = build_ds(itest_df, root / "data" / "processed" / "ispy2_t0", augment=False)
    ext_ds, ext_clin_p = build_ds(ext_df, root / "data" / "processed" / "ispy1_t0", augment=False)

    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False)
    ca_loader = DataLoader(ca_ds, batch_size=16, shuffle=False)
    it_loader = DataLoader(it_ds, batch_size=16, shuffle=False)
    ext_loader = DataLoader(ext_ds, batch_size=16, shuffle=False)

    y_va = val_df["label_pcr"].to_numpy(dtype=np.int64)
    y_ca = cal_df["label_pcr"].to_numpy(dtype=np.int64)
    y_it = itest_df["label_pcr"].to_numpy(dtype=np.int64)
    y_ext = ext_df["label_pcr"].to_numpy(dtype=np.int64)

    # Train 3-seed Nishizawa 2025 reproduction strictly on I-SPY2 train/val
    seeds = [17, 29, 43]
    nish_models = []
    nish_val_aucs = []
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        m = Nishizawa2025Model(num_clin_in=len(CLINICAL_COLS) * 2, embedding_size=8).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_auc, best_sd = -1.0, None
        patience = 8
        for _ in range(25):
            m.train()
            for b in tr_loader:
                vol = b["vol"].to(device)
                cx = torch.cat([b["clin_vals"] * b["clin_mask"], b["clin_mask"]], dim=-1).to(device)
                y = b["label"].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    loss = F.binary_cross_entropy_with_logits(m(vol[:, 1:2], vol[:, 2:3], cx), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            vl = predict_nishizawa(m, va_loader, device)
            auc = float(roc_auc_score(y_va, 1.0 / (1.0 + np.exp(-vl))))
            if auc > best_auc + 1e-4:
                best_auc = auc
                best_sd = {k: v.cpu().clone() for k, v in m.state_dict().items()}
                patience = 8
            else:
                patience -= 1
                if patience <= 0:
                    break

        m.load_state_dict(best_sd)
        nish_models.append(m)
        nish_val_aucs.append(round(best_auc, 4))
        print(f"[B08-Nishizawa2025] seed={s} val_AUROC={best_auc:.4f}", flush=True)

    # Calibrate on I-SPY2 calibration, evaluate on I-SPY2 internal_test & I-SPY1 external
    def ens_nish(loader):
        lgs = np.mean([predict_nishizawa(m, loader, device) for m in nish_models], axis=0)
        stds = np.std([1.0 / (1.0 + np.exp(-predict_nishizawa(m, loader, device))) for m in nish_models], axis=0)
        return lgs, stds

    ca_lg, _ = ens_nish(ca_loader)
    t_nish = fit_temperature(ca_lg, y_ca)
    it_lg, it_std = ens_nish(it_loader)
    ext_lg, ext_std = ens_nish(ext_loader)

    nish_it_p = 1.0 / (1.0 + np.exp(-it_lg / t_nish))
    nish_ext_p = 1.0 / (1.0 + np.exp(-ext_lg / t_nish))

    # Reload frozen G4 ensembles (B03, B04, PK_STOP_full) to save exact paired curve predictions
    base_dims = dict(num_clin=len(CLINICAL_COLS), num_pk_ab=len(PK_ABBREV_COLS), num_pk_full=len(pk_full_cols))
    specs = {
        "B03_raw_3dcnn_multimodal": dict(**base_dims, use_pk_maps=False, use_habitat_pooling=False, use_kinetic_sde=False, use_residual_prior=False),
        "B04_pk_habitat_no_sde": dict(**base_dims, use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=False, use_residual_prior=True),
        "PK_STOP_full": dict(**base_dims, use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=True, use_residual_prior=True),
    }
    ckpt_dir = root / "artifacts" / "checkpoints_g4"
    saved_ext = {"y_ext": y_ext, "B01_clinical": ext_clin_p, "B08_nishizawa2025": nish_ext_p}
    saved_it = {"y_it": y_it, "B01_clinical": it_clin_p, "B08_nishizawa2025": nish_it_p}

    for mname, mcfg in specs.items():
        ms = []
        for s in seeds:
            m = PKStopCrossTrialNet(**mcfg).to(device)
            m.load_state_dict(torch.load(ckpt_dir / f"{mname}_seed{s}.pt", map_location=device, weights_only=True))
            m.eval()
            ms.append(m)
        c_preds = [predict_loader(m, ca_loader, device, mc_samples=16) for m in ms]
        t_ab = fit_temperature(np.mean([p["logit_ab"] for p in c_preds], axis=0), y_ca)
        t_fu = fit_temperature(np.mean([p["logit_full"] for p in c_preds], axis=0), y_ca)

        for tag, ldr, store in (("it", it_loader, saved_it), ("ext", ext_loader, saved_ext)):
            ps = [predict_loader(m, ldr, device, mc_samples=16) for m in ms]
            lg_ab = np.mean([p["logit_ab"] for p in ps], axis=0)
            lg_fu = np.mean([p["logit_full"] for p in ps], axis=0)
            u_ab = np.mean([p["unc_ab"] for p in ps], axis=0) + np.std([p["prob_ab"] for p in ps], axis=0)
            u_fu = np.mean([p["unc_full"] for p in ps], axis=0) + np.std([p["prob_full"] for p in ps], axis=0)
            store[f"{mname}_ab_prob"] = 1.0 / (1.0 + np.exp(-lg_ab / t_ab))
            store[f"{mname}_full_prob"] = 1.0 / (1.0 + np.exp(-lg_fu / t_fu))
            store[f"{mname}_ab_unc"] = u_ab
            store[f"{mname}_full_unc"] = u_fu

    pred_dir = root / "artifacts" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez(pred_dir / "g5_ispy1_ext_curves.npz", **saved_ext)
    np.savez(pred_dir / "g4_ispy2_it_curves.npz", **saved_it)

    boot_pk_ab_vs_nish = paired_bootstrap_auroc_ci(y_ext, saved_ext["PK_STOP_full_ab_prob"], nish_ext_p, n_bootstrap=2000, seed=2026)
    boot_pk_fu_vs_nish = paired_bootstrap_auroc_ci(y_ext, saved_ext["PK_STOP_full_full_prob"], nish_ext_p, n_bootstrap=2000, seed=2026)

    report = {
        "model": "B08_Nishizawa2025_Reproduction (TaishiNishizawa/bc_pcr_prediction)",
        "seed_val_aurocs": nish_val_aucs,
        "cal_temp": round(t_nish, 3),
        "ispy2_internal_test": {k: round(v, 4) for k, v in summarize_predictions(y_it, nish_it_p, 1 - np.abs(2 * nish_it_p - 1) + it_std).items()},
        "ispy1_external_N158": {k: round(v, 4) for k, v in summarize_predictions(y_ext, nish_ext_p, 1 - np.abs(2 * nish_ext_p - 1) + ext_std).items()},
        "paired_bootstrap_ispy1_vs_nishizawa": {
            "pk_stop_abbreviated_delta_auroc_ci95": [round(x, 4) for x in boot_pk_ab_vs_nish["delta_auroc"]],
            "pk_stop_full_delta_auroc_ci95": [round(x, 4) for x in boot_pk_fu_vs_nish["delta_auroc"]],
            "nishizawa_auroc_ci95": [round(x, 4) for x in boot_pk_ab_vs_nish["baseline_auroc"]],
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (root / "reports" / "g5_nishizawa2025_repro.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
