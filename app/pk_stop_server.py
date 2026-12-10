"""PK-STOP Local-First Clinical Research Prototype Web Server (FastAPI).

DISCLAIMER: Retrospective Research Prototype Only — Not FDA/CE cleared for clinical use.

Serves live frozen PyTorch G4 ensemble inference (PK-STOP vs B03 Raw 3D CNN) on
de-identified retrospective breast DCE-MRI cases (I-SPY1 external / I-SPY2 test),
providing:
  1. Interactive 3D multi-phase & BPE-anchored PK-Habitat (Core / 5mm Rim / BPE) slice viewer
  2. Live scanner-gain perturbation invariance stress test (gamma in [0.5x, 10.0x])
  3. Continuous-time Mechanistic Neural SDE uncertainty trajectory & VoI readout
  4. Bi-level Lan-DeMets Alpha-Spending Asymmetric Conformal Stopping decision card
"""

from __future__ import annotations

import base64
import io
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from onco_adapt.data.manifest import TrainOnlyTabularPreprocessor
from onco_adapt.models.conformal_stopping import (
    AsymmetricConformalRiskController,
    BiLevelStoppingPolicy,
)
from onco_adapt.models.pk_habitat import compute_bpe_anchored_pk_maps, extract_habitat_masks
from train_real_multimodal import (
    CLINICAL_COLS,
    PK_ABBREV_COLS,
    PK_DELAYED_COLS,
    PKStopCrossTrialNet,
    fit_temperature,
)


class PredictRequest(BaseModel):
    patient_key: str
    cohort: str = Field(default="ispy1_external", pattern="^(ispy1_external|ispy2_internal_test)$")
    gain_multiplier: float = Field(default=1.0, ge=0.25, le=10.0)
    alpha_fn: float = Field(default=0.12, ge=0.04, le=0.30)
    alpha_fp: float = Field(default=0.15, ge=0.04, le=0.35)
    slice_idx: Optional[int] = None
    reveal_ground_truth: bool = False


class PKStopEngine:
    """Loads frozen G4 PyTorch checkpoints and strict train-only preprocessors once at startup."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pk_full_cols = PK_ABBREV_COLS + PK_DELAYED_COLS

        # Load immutable I-SPY2 development splits (train + cal strictly for fitting preprocessors/conformal)
        dev_splits = pd.read_parquet(ROOT / "splits" / "private_ispy2_splits_v1.parquet")
        ispy2_pk = pd.read_parquet(ROOT / "data" / "processed" / "ispy2_t0_pk_features.parquet")
        dev_df = dev_splits.merge(ispy2_pk, on="patient_key", how="inner")
        train_df = dev_df[dev_df["split"] == "train"].copy().reset_index(drop=True)
        val_df = dev_df[dev_df["split"] == "val"].copy().reset_index(drop=True)
        cal_df = dev_df[dev_df["split"] == "calibration"].copy().reset_index(drop=True)
        self.ispy2_test_df = dev_df[dev_df["split"] == "internal_test"].copy().reset_index(drop=True)

        ext_meta = pd.read_parquet(ROOT / "splits" / "private_external_ispy1_locked.parquet")
        ext_pk = pd.read_parquet(ROOT / "data" / "processed" / "ispy1_t0_pk_features.parquet")
        self.ispy1_ext_df = ext_meta.merge(ext_pk, on="patient_key", how="inner").reset_index(drop=True)

        # Strict train-only preprocessors + clinical prior
        self.clin_prep = TrainOnlyTabularPreprocessor(CLINICAL_COLS).fit(train_df)
        self.pk_ab_prep = TrainOnlyTabularPreprocessor(PK_ABBREV_COLS).fit(train_df)
        self.pk_full_prep = TrainOnlyTabularPreprocessor(self.pk_full_cols).fit(train_df)

        x_tr_c, m_tr_c = self.clin_prep.transform(train_df)
        self.clin_lr = LogisticRegression(C=0.5, max_iter=1000, random_state=2026)
        self.clin_lr.fit(np.concatenate([x_tr_c, m_tr_c], axis=1), train_df["label_pcr"].to_numpy(dtype=np.int64))

        # Load frozen G4 3-seed PK-STOP ensemble + B03 Raw 3D CNN seed 17 comparator
        base_dims = dict(num_clin=len(CLINICAL_COLS), num_pk_ab=len(PK_ABBREV_COLS), num_pk_full=len(self.pk_full_cols))
        self.pk_models: List[PKStopCrossTrialNet] = []
        for s in (17, 29, 43):
            m = PKStopCrossTrialNet(
                **base_dims, use_pk_maps=True, use_habitat_pooling=True, use_kinetic_sde=True, use_residual_prior=True
            ).to(self.device)
            sd = torch.load(ROOT / "artifacts" / "checkpoints_g4" / f"PK_STOP_full_seed{s}.pt", map_location=self.device, weights_only=True)
            m.load_state_dict(sd)
            m.eval()
            self.pk_models.append(m)

        self.raw_cnn = PKStopCrossTrialNet(
            **base_dims, use_pk_maps=False, use_habitat_pooling=False, use_kinetic_sde=False, use_residual_prior=False
        ).to(self.device)
        self.raw_cnn.load_state_dict(
            torch.load(ROOT / "artifacts" / "checkpoints_g4" / "B03_raw_3dcnn_multimodal_seed17.pt", map_location=self.device, weights_only=True)
        )
        self.raw_cnn.eval()

        # Fit temperature strictly on validation split (disjoint from conformal calibration — SCI-06)
        y_val = val_df["label_pcr"].to_numpy(dtype=np.int64)
        val_logits_ab, val_logits_fu = [], []
        for idx in range(len(val_df)):
            res = self._infer_row(val_df.iloc[idx], ROOT / "data" / "processed" / "ispy2_t0", gain=1.0, mc_samples=8, run_raw=False)
            val_logits_ab.append(res["logit_ab"])
            val_logits_fu.append(res["logit_full"])
        self.t_ab = fit_temperature(np.asarray(val_logits_ab, dtype=np.float64), y_val)
        self.t_fu = fit_temperature(np.asarray(val_logits_fu, dtype=np.float64), y_val)

        # Precompute untouched calibration scores on I-SPY2 calibration split (N=92) for live conformal updates
        self.y_cal = cal_df["label_pcr"].to_numpy(dtype=np.int64)
        cal_logits_ab, cal_logits_fu, cal_unc_ab, cal_unc_fu = [], [], [], []
        for idx in range(len(cal_df)):
            res = self._infer_row(cal_df.iloc[idx], ROOT / "data" / "processed" / "ispy2_t0", gain=1.0, mc_samples=8, run_raw=False)
            cal_logits_ab.append(res["logit_ab"])
            cal_logits_fu.append(res["logit_full"])
            cal_unc_ab.append(res["unc_ab"])
            cal_unc_fu.append(res["unc_full"])

        self.cal_logits_ab = np.asarray(cal_logits_ab, dtype=np.float64)
        self.cal_logits_fu = np.asarray(cal_logits_fu, dtype=np.float64)
        self.cal_unc_ab = np.asarray(cal_unc_ab, dtype=np.float64)
        self.cal_unc_fu = np.asarray(cal_unc_fu, dtype=np.float64)
        self.cal_p_ab = 1.0 / (1.0 + np.exp(-self.cal_logits_ab / self.t_ab))
        self.cal_p_fu = 1.0 / (1.0 + np.exp(-self.cal_logits_fu / self.t_fu))

    def _infer_row(self, row: pd.Series, npz_dir: Path, gain: float = 1.0, mc_samples: int = 12, run_raw: bool = True) -> Dict:
        df1 = pd.DataFrame([row])
        xc, mc = self.clin_prep.transform(df1)
        xpa, _ = self.pk_ab_prep.transform(df1)
        xpf, _ = self.pk_full_prep.transform(df1)
        cp = float(np.clip(self.clin_lr.predict_proba(np.concatenate([xc, mc], axis=1))[:, 1][0], 1e-4, 1.0 - 1e-4))
        cl = np.array([np.log(cp / (1.0 - cp))], dtype=np.float32)

        npz_path = npz_dir / f"{row['patient_key']}.npz"
        with np.load(npz_path) as d:
            vol_np = d["vol"].astype(np.float32) * float(gain)
            msk_np = d["mask"].astype(np.float32)

        vol_t = torch.from_numpy(vol_np[None, ...]).to(self.device)
        msk_t = torch.from_numpy(msk_np[None, ...]).to(self.device)
        xc_t = torch.from_numpy(xc).to(self.device)
        mc_t = torch.from_numpy(mc).to(self.device)
        xpa_t = torch.from_numpy(xpa).to(self.device)
        xpf_t = torch.from_numpy(xpf).to(self.device)
        cl_t = torch.from_numpy(cl).to(self.device)

        torch.manual_seed(2026)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(2026)
        t0 = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        with torch.no_grad():
            outs = [m(vol_t, msk_t, xc_t, mc_t, xpa_t, xpf_t, cl_t, mc_samples=mc_samples) for m in self.pk_models]
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logit_ab = float(np.mean([o["logit_ab"].item() for o in outs]))
        logit_fu = float(np.mean([o["logit_full"].item() for o in outs]))
        probs_ab = [o["prob_ab"].item() for o in outs]
        probs_fu = [o["prob_full"].item() for o in outs]
        unc_ab = float(np.mean([o["unc_ab"].item() for o in outs]) + np.std(probs_ab))
        unc_fu = float(np.mean([o["unc_full"].item() for o in outs]) + np.std(probs_fu))
        voi = float(np.mean([o["voi_upgrade"].item() for o in outs]))

        raw_prob_ab, raw_prob_fu = None, None
        if run_raw:
            with torch.no_grad():
                ro = self.raw_cnn(vol_t, msk_t, xc_t, mc_t, xpa_t, xpf_t, cl_t, mc_samples=1)
                raw_prob_ab = float(ro["prob_ab"].item())
                raw_prob_fu = float(ro["prob_full"].item())

        return {
            "vol_np": vol_np,
            "msk_np": msk_np,
            "clin_prior_prob": cp,
            "logit_ab": logit_ab,
            "logit_full": logit_fu,
            "unc_ab": unc_ab,
            "unc_full": unc_fu,
            "voi_upgrade": voi,
            "raw_prob_ab": raw_prob_ab,
            "raw_prob_full": raw_prob_fu,
            "latency_ms": latency_ms,
        }

    def render_slice_panel_b64(self, vol_np: np.ndarray, msk_np: np.ndarray, slice_idx: int) -> str:
        """Render 4-panel radiology canvas (Pre, Early, PK-Habitat Core/Rim/BPE, PE_early map)."""
        vol_t = torch.from_numpy(vol_np[None, ...])
        msk_t = torch.from_numpy(msk_np[None, ...])
        with torch.no_grad():
            core, rim, bpe = extract_habitat_masks(msk_t)
            pk_maps, _ = compute_bpe_anchored_pk_maps(vol_t, msk_t, phase_mode="full")

        z = int(np.clip(slice_idx, 0, vol_np.shape[1] - 1))
        pre_s = vol_np[0, z]
        early_s = vol_np[1, z]
        pe_s = pk_maps[0, 0, z].numpy()
        ser_s = pk_maps[0, 2, z].numpy()
        core_s = core[0, 0, z].numpy()
        rim_s = rim[0, 0, z].numpy()

        fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.85), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        titles = [
            f"Pre-Contrast T1 (z={z})",
            "Early Post-Contrast",
            "PK-Habitat (Core / 5mm Rim)",
            "BPE-Anchored PE Map",
        ]

        vmax_mri = max(float(np.percentile(early_s, 99)), 1e-4)
        axes[0].imshow(pre_s, cmap="gray", vmin=0, vmax=vmax_mri)
        axes[1].imshow(early_s, cmap="gray", vmin=0, vmax=vmax_mri)

        # Habitat RGB overlay on Early Post-Contrast
        base = np.clip(early_s / vmax_mri, 0, 1)
        rgb = np.stack([base, base, base], axis=-1)
        rgb[rim_s > 0.5] = 0.55 * rgb[rim_s > 0.5] + 0.45 * np.array([0.96, 0.62, 0.04])   # Amber 5mm Rim
        rgb[core_s > 0.5] = 0.45 * rgb[core_s > 0.5] + 0.55 * np.array([0.94, 0.27, 0.27]) # Crimson Core
        axes[2].imshow(rgb)

        im3 = axes[3].imshow(np.clip(pe_s, -0.5, 4.0), cmap="inferno", vmin=-0.2, vmax=3.0)
        for ax, t in zip(axes, titles):
            ax.set_title(t, color="#e2e8f0", fontsize=8.8, fontweight="bold", pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")

        fig.subplots_adjust(top=0.84, bottom=0.04, left=0.015, right=0.985, wspace=0.05)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("ascii")


app = FastAPI(title="PK-STOP Retrospective Research Prototype", version="1.0.0")
ENGINE: Optional[PKStopEngine] = None


@app.on_event("startup")
def _startup() -> None:
    global ENGINE
    ENGINE = PKStopEngine()


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/health")
def health() -> Dict:
    assert ENGINE is not None
    return {
        "status": "ok",
        "disclaimer": "RETROSPECTIVE RESEARCH PROTOTYPE — NOT APPROVED FOR CLINICAL DEPLOYMENT",
        "device": str(ENGINE.device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only",
        "n_ispy1_external_cases": len(ENGINE.ispy1_ext_df),
        "n_ispy2_test_cases": len(ENGINE.ispy2_test_df),
        "n_ensemble_members": len(ENGINE.pk_models),
        "temperatures": {"T0_abbreviated": round(ENGINE.t_ab, 3), "T0_full": round(ENGINE.t_fu, 3)},
    }


@app.get("/api/cases")
def list_cases(cohort: str = "ispy1_external", limit: int = 30) -> Dict:
    assert ENGINE is not None
    df = ENGINE.ispy1_ext_df if cohort == "ispy1_external" else ENGINE.ispy2_test_df
    items = []
    for _, r in df.head(limit).iterrows():
        subtype = "TNBC" if r["TripleNeg"] == 1 else ("HER2+" if r["HER2pos"] == 1 else "HR+/HER2-")
        items.append({
            "patient_key": str(r["patient_key"]),
            "age": round(float(r["age"]), 1) if pd.notna(r["age"]) else None,
            "subtype": subtype,
            "tum_vol_cc": round(float(r["tum_vol"]), 2) if pd.notna(r["tum_vol"]) else None,
        })
    return {"cohort": cohort, "cases": items}


@app.post("/api/predict")
def predict_case(req: PredictRequest) -> Dict:
    assert ENGINE is not None
    df = ENGINE.ispy1_ext_df if req.cohort == "ispy1_external" else ENGINE.ispy2_test_df
    npz_dir = ROOT / "data" / "processed" / ("ispy1_t0" if req.cohort == "ispy1_external" else "ispy2_t0")

    matches = df[df["patient_key"] == req.patient_key]
    if len(matches) == 0:
        raise HTTPException(status_code=404, detail=f"Patient {req.patient_key} not found in {req.cohort}")
    row = matches.iloc[0]

    # Run inference at baseline gain=1.0 AND requested gain_multiplier to quantify exact invariance
    res_g = ENGINE._infer_row(row, npz_dir, gain=req.gain_multiplier, mc_samples=16, run_raw=True)
    res_1 = res_g if abs(req.gain_multiplier - 1.0) < 1e-6 else ENGINE._infer_row(row, npz_dir, gain=1.0, mc_samples=16, run_raw=True)

    p_ab = float(1.0 / (1.0 + np.exp(-res_g["logit_ab"] / ENGINE.t_ab)))
    p_fu = float(1.0 / (1.0 + np.exp(-res_g["logit_full"] / ENGINE.t_fu)))
    p_ab_base = float(1.0 / (1.0 + np.exp(-res_1["logit_ab"] / ENGINE.t_ab)))
    p_fu_base = float(1.0 / (1.0 + np.exp(-res_1["logit_full"] / ENGINE.t_fu)))

    # Fit Prespecified Unequal-Alpha Sequential Conformal Controller strictly on untouched I-SPY2 calibration split (SCI-03: a1 + a2 == alpha)
    a1_fn = round(req.alpha_fn / 3.0, 4)
    a2_fn = round(req.alpha_fn - a1_fn, 4)
    a1_fp = round(req.alpha_fp / 3.0, 4)
    a2_fp = round(req.alpha_fp - a1_fp, 4)
    ctrl = AsymmetricConformalRiskController(alpha_fn=req.alpha_fn, alpha_fp=req.alpha_fp, uncertainty_weight=0.25, enforce_budget=True)
    ctrl.fit_stage("T0_abbreviated", ENGINE.y_cal, ENGINE.cal_p_ab, ENGINE.cal_unc_ab, alpha_fn_override=a1_fn, alpha_fp_override=a1_fp)
    ctrl.fit_stage("T0_full", ENGINE.y_cal, ENGINE.cal_p_fu, ENGINE.cal_unc_fu, alpha_fn_override=a2_fn, alpha_fp_override=a2_fp)
    ctrl.validate_global_alpha_budget(["T0_abbreviated", "T0_full"])

    pol = BiLevelStoppingPolicy(ctrl, phase_cost=0.15, visit_cost=0.40, cost_weight=0.10)
    dec = pol.decide_patient(
        stage_probs={"T0_abbreviated": p_ab, "T0_full": p_fu},
        stage_uncs={"T0_abbreviated": res_g["unc_ab"], "T0_full": res_g["unc_full"]},
        stage_voi={"T0_full": res_g["voi_upgrade"] + 0.05},
        visit_order=["T0"],
        any_data_observed=True,
    )

    # Pick slice with largest tumor cross-section by default
    msk_z = res_g["msk_np"][0].sum(axis=(1, 2))
    best_z = int(np.argmax(msk_z)) if msk_z.max() > 0 else res_g["vol_np"].shape[1] // 2
    z_use = best_z if req.slice_idx is None else int(np.clip(req.slice_idx, 0, res_g["vol_np"].shape[1] - 1))
    panel_b64 = ENGINE.render_slice_panel_b64(res_g["vol_np"], res_g["msk_np"], z_use)

    subtype = "TNBC" if row["TripleNeg"] == 1 else ("HER2+" if row["HER2pos"] == 1 else "HR+/HER2-")
    out = {
        "disclaimer": "RETROSPECTIVE RESEARCH PROTOTYPE — NOT FOR CLINICAL USE",
        "patient_key": req.patient_key,
        "cohort": req.cohort,
        "slice_idx": z_use,
        "max_slice_idx": int(res_g["vol_np"].shape[1] - 1),
        "clinical_profile": {
            "age": round(float(row["age"]), 1) if pd.notna(row["age"]) else None,
            "subtype": subtype,
            "HR": int(row["HR"]) if pd.notna(row["HR"]) else None,
            "HER2": int(row["HER2"]) if pd.notna(row["HER2"]) else None,
            "tum_vol_cc": round(float(row["tum_vol"]), 2) if pd.notna(row["tum_vol"]) else None,
            "core_pe_early": round(float(row["core_pe_early_mean"]), 3),
            "rim_to_core_pe": round(float(row["rim_to_core_pe_early"]), 3),
            "core_ser": round(float(row["core_ser_mean"]), 3),
        },
        "predictions": {
            "clinical_prior_prob": round(res_g["clin_prior_prob"], 4),
            "pk_stop_abbreviated_prob": round(p_ab, 4),
            "pk_stop_abbreviated_unc": round(res_g["unc_ab"], 4),
            "pk_stop_full_prob": round(p_fu, 4),
            "pk_stop_full_unc": round(res_g["unc_full"], 4),
            "expected_voi_upgrade": round(res_g["voi_upgrade"], 4),
        },
        "invariance_stress_test": {
            "gain_multiplier": req.gain_multiplier,
            "pk_stop_abs_drift": round(abs(p_fu - p_fu_base), 6),
            "raw_3dcnn_prob_at_1x": round(res_1["raw_prob_full"], 4),
            "raw_3dcnn_prob_at_gain": round(res_g["raw_prob_full"], 4),
            "raw_3dcnn_abs_drift": round(abs(res_g["raw_prob_full"] - res_1["raw_prob_full"]), 6),
        },
        "conformal_decision": {
            "stopped_stage": dec["stopped_stage"],
            "abstained": bool(dec["abstained"]),
            "predicted_pcr": dec["predicted_pcr"],
            "prediction_set": [0, 1] if dec["abstained"] else [int(dec["predicted_pcr"])],
            "alpha_fn_budget": req.alpha_fn,
            "alpha_fp_budget": req.alpha_fp,
            "total_proxy_cost": round(float(dec["total_proxy_cost"]), 3),
        },
        "system_telemetry": {
            "device": str(ENGINE.device),
            "ensemble_inference_ms": round(res_g["latency_ms"], 2),
        },
        "slice_panel_png_b64": panel_b64,
    }
    if req.reveal_ground_truth:
        out["retrospective_ground_truth_pcr"] = int(row["label_pcr"])
    return out


app.mount("/static", StaticFiles(directory=str(ROOT / "app" / "static")), name="static")
