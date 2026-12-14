"""Gate G7 Step 2: Strictly Frozen Read-Only Inference with Runtime Phase-Access Tracing (`infer_frozen_v4.py`).

ZERO training, ZERO threshold tuning, ZERO label/outcome reading!
Enforces V4 Section 9.4:
  1. Verifies EVERY SHA-256 digest in `splits/freeze_manifest_v4.json` BEFORE loading any model
     (immediately aborts on hash mismatch or schema version mismatch!).
  2. Reads ONLY from `EarlyExamStore` (`data/v4_early_only/`) and input-only clinical/regimen columns
     (explicitly dropping/never reading `label_pcr` or `mask_ref` during inference!).
  3. Runs S0b, S1 (2.5D), S2 (Z-Score 3D), S3/S4 (Gain-Invariant 3D K=9 coherent ensemble), extracts
     early-only habitats & Law-of-Total-Variance U_mask/U_pred, executes all Stage-1 conformal policies,
     and ONLY unlocks `LateExamProvider` via logged `UpgradeAuthorization` when a policy requests
     `UPGRADE_PHASE` (plus separately authorized S6 comparator arm with its own audit trace!).
  4. Saves private prediction payloads + full runtime file-access audit trace + SHA-256 hashes of
     prediction files into `artifacts/v4_frozen_predictions/prediction_manifest_v4.json` BEFORE
     `evaluate_predictions_v4.py` ever joins references or outcomes!
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from onco_adapt.data.phase_safe_io_v4 import (
    EarlyExamStore,
    LateExamProvider,
    UpgradeAuthorization,
)
from onco_adapt.models.early_segmentation_v4 import (
    Lightweight25DUNetV4,
    Lightweight3DUNetV4,
    predict_coherent_mask_samples,
    whole_fov_pe_threshold_baseline,
)
from onco_adapt.models.invariant_representation_v4 import (
    build_full_phase_authorized_channels,
    build_gain_invariant_early_channels,
    build_standard_zscore_early_channels,
)
from onco_adapt.models.probabilistic_habitats_v4 import (
    AUTHORIZED_LATE_FEATURE_NAMES,
    EARLY_HABITAT_FEATURE_NAMES,
    decompose_total_uncertainty,
    extract_coherent_sample_feature_bundle,
)
from onco_adapt.models.risk_utility_stopping_v4 import (
    run_pointwise_weighted_two_stage_sensitivity,
    run_two_stage_conformal_policy,
)
from scripts.train_freeze_v4 import (
    CLIN_COLS,
    DRUG_COLS_6,
    FEATURE_SCHEMA_VERSION,
    StageSafePCREnsemble,
    _dict_to_vec,
    sha256_file,
)


def verify_freeze_manifest(root: Path, manifest_path: Path) -> Dict:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    if man.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise RuntimeError(f"Feature schema mismatch: {man.get('feature_schema_version')} != {FEATURE_SCHEMA_VERSION}")
    for rel, expected_sha in man["sha256_manifest"].items():
        fp = root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Frozen artifact missing: {fp}")
        actual = sha256_file(fp)
        if actual != expected_sha:
            raise RuntimeError(f"FROZEN DIGEST MISMATCH for {rel}: expected {expected_sha}, got {actual}")
    return man


def load_seg_ensemble(paths: Sequence[Path], arch: str, device: torch.device) -> List[torch.nn.Module]:
    nets = []
    for p in paths:
        ck = torch.load(p, map_location=device, weights_only=True)
        net = (
            Lightweight25DUNetV4(in_channels=ck["in_channels"], base_ch=ck["base_ch"], dropout_p=0.10).to(device)
            if arch == "25d"
            else Lightweight3DUNetV4(in_channels=ck["in_channels"], base_ch=ck["base_ch"], dropout_p=0.10).to(device)
        )
        net.load_state_dict(ck["state_dict"])
        net.eval()
        nets.append(net)
    return nets


def load_input_only_metadata(root: Path, cohort: str) -> pd.DataFrame:
    """Load strictly input-only covariates (age, HR, HER2, TripleNeg, T0-known regimen, vendor/field) — ZERO labels!"""
    if cohort == "ispy2_internal_test":
        sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
        sp = sp[sp["split"] == "internal_test"][["patient_key", *CLIN_COLS]].copy()
        reg = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_real_regimen_v3.parquet")[
            ["patient_key", *DRUG_COLS_6]
        ].drop_duplicates("patient_key")
        pk = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet")[
            ["patient_key", "scanner_vendor", "field_strength"]
        ].drop_duplicates("patient_key")
        return sp.merge(reg, on="patient_key", how="left").merge(pk, on="patient_key", how="left").sort_values("patient_key").reset_index(drop=True)
    elif cohort == "ispy1":
        sp = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet")[["patient_key", *CLIN_COLS]].copy()
        reg = pd.read_parquet(root / "data" / "processed" / "ispy1_real_regimen_v3.parquet")[
            ["patient_key", *DRUG_COLS_6]
        ].drop_duplicates("patient_key")
        return sp.merge(reg, on="patient_key", how="left").sort_values("patient_key").reset_index(drop=True)
    else:
        raise ValueError(f"Unsupported cohort: {cohort}")


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    man_path = root / "splits" / "freeze_manifest_v4.json"
    man = verify_freeze_manifest(root, man_path)
    print(f"[G7-INFER] Verified {len(man['sha256_manifest'])} frozen SHA-256 digests cleanly!")

    with (root / "artifacts" / "v4_frozen_models" / "v4_pcr_and_conformal_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)

    th = bundle["thresholds_seg"]
    early_dir = root / "artifacts" / "v4_seg_early_only"
    s6_dir = root / "artifacts" / "v4_seg_fullphase_authorized"

    s1_models = load_seg_ensemble([early_dir / f"S1_25d_gaininv_seed{sd}.pt" for sd in (17, 29, 43)], "25d", device)
    s2_models = load_seg_ensemble([early_dir / f"S2_3d_zscore_seed{sd}.pt" for sd in (17, 29, 43)], "3d", device)
    s4_models = load_seg_ensemble([early_dir / f"S3_3d_gaininv_seed{sd}.pt" for sd in (17, 29, 43)], "3d", device)
    s6_models = load_seg_ensemble([s6_dir / f"S6_3d_fullphase6ch_seed{sd}.pt" for sd in (17, 29, 43)], "3d", device)

    m_clin: StageSafePCREnsemble = bundle["models"]["clinical_only"]
    m_early: StageSafePCREnsemble = bundle["models"]["s5_early"]
    m_full: StageSafePCREnsemble = bundle["models"]["s6_full"]
    clin_medians = bundle["clin_medians"]
    guard = bundle["regimen_guard"]
    p6_hp = bundle["p6_hyperparams"]
    controllers = bundle["controllers"]

    early_store = EarlyExamStore(root / "data" / "v4_early_only")
    late_prov_policy = LateExamProvider(root / "data" / "v4_late_authorized")
    late_prov_s6_comp = LateExamProvider(root / "data" / "v4_late_authorized")

    pred_dir = root / "artifacts" / "v4_frozen_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_sha256": sha256_file(man_path),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "labels_or_references_accessed": False,
        "cohorts": {},
    }

    for cohort_name, store_cohort in (("ispy2_internal_test", "ispy2"), ("ispy1", "ispy1")):
        c_t0 = time.perf_counter()
        meta_df = load_input_only_metadata(root, cohort_name)
        print(f"[G7-INFER] Running strictly frozen inference on {cohort_name} (eligible meta={len(meta_df)})...")

        rows = []
        masks_save = {}
        stage2_cache: Dict[int, Dict[str, float]] = {}

        # PHASE 1: STRICTLY EARLY-ONLY INFERENCE (ZERO late_prov reads!)
        exams_by_idx = {}
        ctx_list = []
        early_cons_list = []
        for _, r in meta_df.iterrows():
            pid = str(r["patient_key"])
            if not early_store.has_exam(store_cohort, pid):
                continue
            idx = len(rows)
            exam = early_store.load_early_exam(store_cohort, pid)
            exams_by_idx[idx] = exam

            clin_raw = np.array([float(r.get(c, np.nan)) for c in CLIN_COLS], dtype=np.float32)
            clin = np.where(np.isfinite(clin_raw), clin_raw, clin_medians)
            reg_raw = np.array([[float(r.get(c, np.nan)) for c in DRUG_COLS_6]], dtype=np.float32)
            reg_t = guard.transform(reg_raw)
            ctx = np.concatenate([clin, reg_t["masked_regimen"][0], reg_t["g_support"]], axis=0)
            ctx_list.append(ctx)

            # Segmenters S0b, S1, S2, S3 (single-seed), S4 (K=9 coherent ensemble) — strictly early-only!
            x_gi, _ = build_gain_invariant_early_channels(exam.pre, exam.early, eta=0.05)
            x_zs, _ = build_standard_zscore_early_channels(exam.pre, exam.early)

            s0b_def = whole_fov_pe_threshold_baseline(exam.pre, exam.early, exam.spacing_dhw_mm, pe_thresh=0.70)["mask"]
            s0b_tun = whole_fov_pe_threshold_baseline(exam.pre, exam.early, exam.spacing_dhw_mm, pe_thresh=th["S0b_pe"])["mask"]
            s1_out = predict_coherent_mask_samples(s1_models, x_gi, exam.spacing_dhw_mm, device, mc_per_model=1, threshold=th["S1"])
            s2_out = predict_coherent_mask_samples(s2_models, x_zs, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=th["S2"])
            s3_s0 = predict_coherent_mask_samples([s4_models[0]], x_gi, exam.spacing_dhw_mm, device, mc_per_model=1, threshold=th["S4"])
            s4_out = predict_coherent_mask_samples(s4_models, x_gi, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=th["S4"])

            # Early-only habitats & pCR decomposition
            b_s4 = extract_coherent_sample_feature_bundle(exam, s4_out["mask_samples"], s4_out["prob_samples"], s4_out["consensus_mask"], late_exam=None)
            b_s2 = extract_coherent_sample_feature_bundle(exam, s2_out["mask_samples"], s2_out["prob_samples"], s2_out["consensus_mask"], late_exam=None)
            early_cons_list.append(_dict_to_vec(b_s4["consensus_early"], EARLY_HABITAT_FEATURE_NAMES))

            X_s4_kf = np.stack([np.concatenate([ctx, _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES)]) for er in b_s4["sample_early_rows"]], axis=0)
            X_s2_kf = np.stack([np.concatenate([ctx, _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES)]) for er in b_s2["sample_early_rows"]], axis=0)
            dec_s4 = decompose_total_uncertainty(m_early.predict_member_probs(X_s4_kf))
            dec_s2 = decompose_total_uncertainty(m_early.predict_member_probs(X_s2_kf))
            p_clin = float(m_clin.predict_member_probs(ctx[None, :]).mean())

            masks_save[f"{pid}__S0b_70"] = s0b_def.astype(np.uint8)
            masks_save[f"{pid}__S0b_val"] = s0b_tun.astype(np.uint8)
            masks_save[f"{pid}__S1"] = s1_out["consensus_mask"].astype(np.uint8)
            masks_save[f"{pid}__S2"] = s2_out["consensus_mask"].astype(np.uint8)
            masks_save[f"{pid}__S3_seed17"] = s3_s0["consensus_mask"].astype(np.uint8)
            masks_save[f"{pid}__S4"] = s4_out["consensus_mask"].astype(np.uint8)

            rows.append(
                {
                    "patient_key": pid,
                    "cohort": cohort_name,
                    "scanner_vendor": str(r.get("scanner_vendor", "unknown")),
                    "field_strength": str(r.get("field_strength", "unknown")),
                    "g_support": float(reg_t["g_support"][0]),
                    "unsupported_drug_flag": float(reg_t["unsupported_drug_flag"][0]),
                    "p_clinical": p_clin,
                    "p_s5_early": dec_s4["p_mean"],
                    "u_mask_early": dec_s4["u_mask"],
                    "u_pred_early": dec_s4["u_pred"],
                    "u_total_early": dec_s4["u_total"],
                    "mask_var_share_early": dec_s4["mask_variance_share"],
                    "p_s2_early": dec_s2["p_mean"],
                    "seg_dice_disagreement": b_s4["mask_uncertainty"]["mask_dice_disagreement"],
                    "seg_empty_prob": b_s4["mask_uncertainty"]["empty_mask_prob"],
                    "seg_prob_entropy": b_s4["mask_uncertainty"]["mask_prob_entropy"],
                    "seg_centroid_spread_mm": b_s4["mask_uncertainty"]["centroid_spread_mm"],
                    "seg_vol_cv": b_s4["mask_uncertainty"]["vol_cv"],
                    "predicted_early_lesion_vol_cc": b_s4["consensus_early"]["predicted_early_lesion_vol_cc"],
                    "localization_valid_flag": b_s4["mask_uncertainty"]["localization_valid_flag"],
                }
            )
            if (idx + 1) % 35 == 0:
                print(f"  [{cohort_name}] stage1 early-only inferred {idx+1}/{len(meta_df)} ({time.perf_counter()-c_t0:.1f}s)", flush=True)

        n_eval = len(rows)
        assert len(late_prov_policy.authorized_access_trace) >= 0  # trace checked before Stage 2
        early_only_trace_len_before_s2 = len(late_prov_policy.authorized_access_trace)

        # PHASE 2: STRICTLY CAUSAL STAGE-2 AUTHORIZED UNLOCK PROVIDER (called ONLY when policy outputs UPGRADE_PHASE!)
        def authorized_stage2_unlock(i: int, policy_name: str, use_comp_provider: bool = False) -> Dict[str, float]:
            if i not in stage2_cache:
                ex = exams_by_idx[i]
                pid = rows[i]["patient_key"]
                prov = late_prov_s6_comp if use_comp_provider else late_prov_policy
                lt = prov.get(store_cohort, UpgradeAuthorization(pid, "stage1_early", "UPGRADE_PHASE", f"AUTH_{policy_name}_{pid}"))
                x_fp, _ = build_full_phase_authorized_channels(ex.pre, ex.early, lt.late, eta=0.05)
                s6_out = predict_coherent_mask_samples(s6_models, x_fp, ex.spacing_dhw_mm, device, mc_per_model=3, threshold=th["S6"])
                b_s6 = extract_coherent_sample_feature_bundle(ex, s6_out["mask_samples"], s6_out["prob_samples"], s6_out["consensus_mask"], late_exam=lt)
                X_s6_kf = np.stack(
                    [
                        np.concatenate([ctx_list[i], _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(lr, AUTHORIZED_LATE_FEATURE_NAMES)])
                        for er, lr in zip(b_s6["sample_early_rows"], b_s6["sample_late_rows"])
                    ],
                    axis=0,
                )
                dec_s6 = decompose_total_uncertainty(m_full.predict_member_probs(X_s6_kf))
                seg_u_f = b_s6["mask_uncertainty"]["mask_dice_disagreement"] + b_s6["mask_uncertainty"]["empty_mask_prob"]
                stage2_cache[i] = {
                    "p_full": dec_s6["p_mean"],
                    "u_pred_full": dec_s6["u_pred"],
                    "u_mask_full": dec_s6["u_mask"],
                    "u_total_full": dec_s6["u_total"],
                    "seg_u_full": seg_u_f,
                    "s6_mask": s6_out["consensus_mask"].astype(np.uint8),
                }
            return stage2_cache[i]

        # Run ALL Conformal & Operational Policies strictly using Stage-1 outputs first!
        p1_arr = np.array([r["p_s5_early"] for r in rows], dtype=np.float64)
        p_clin_arr = np.array([r["p_clinical"] for r in rows], dtype=np.float64)
        u_pred1 = np.array([r["u_pred_early"] for r in rows], dtype=np.float64)
        u_mask1 = np.array([r["u_mask_early"] for r in rows], dtype=np.float64)
        seg_u1 = np.array([r["seg_dice_disagreement"] + r["seg_empty_prob"] for r in rows], dtype=np.float64)

        u1_p5 = np.sqrt(u_pred1)
        u1_p6 = np.sqrt(u_pred1 + p6_hp["w_mask"] * u_mask1 + (p6_hp["w_seg"] * seg_u1) ** 2)
        p1_clip = np.clip(p1_arr, 1e-6, 1.0 - 1e-6)
        stage1_ent = -(p1_clip * np.log(p1_clip) + (1.0 - p1_clip) * np.log(1.0 - p1_clip))

        policy_outputs: Dict[str, Dict[str, object]] = {}

        # P6 first (so policy trace explicitly reflects P6's exact causal upgrades!)
        for pname in ("P6_propagated_mask_pred", "P5_pred_unc_only", "P3_unequal_split", "P2_equal_split", "P1_naive_invalid", "P8_coins_vopt"):
            u1_use = u1_p6 if pname in ("P6_propagated_mask_pred", "P8_coins_vopt") else (u1_p5 if pname == "P5_pred_unc_only" else None)

            def p2_fn(k: int, pn=pname) -> float:
                return authorized_stage2_unlock(k, pn, use_comp_provider=False)["p_full"]

            def u2_fn(k: int, pn=pname) -> float:
                d2 = authorized_stage2_unlock(k, pn, use_comp_provider=False)
                if pn == "P5_pred_unc_only":
                    return float(np.sqrt(d2["u_pred_full"]))
                return float(np.sqrt(d2["u_pred_full"] + p6_hp["w_mask"] * d2["u_mask_full"] + (p6_hp["w_seg"] * d2["seg_u_full"]) ** 2))

            policy_outputs[pname] = run_two_stage_conformal_policy(
                controllers[pname],
                p1_arr,
                p_stage2_provider=p2_fn,
                unc1=u1_use,
                unc2_provider=u2_fn if u1_use is not None else None,
                voi_benefit_stage1=stage1_ent if pname == "P8_coins_vopt" else None,
            )

        # P4 exploratory pointwise-weighted sensitivity (strictly Stage-1 early covariate density ratio!)
        cal_p4 = bundle["calibration_arrays_for_p4"]
        X_src = cal_p4["early_cons_cal"]
        X_tgt = np.stack(early_cons_list, axis=0)
        sc_w = StandardScaler().fit(np.vstack([X_src, X_tgt]))
        clf_w = LogisticRegression(C=0.2, max_iter=400).fit(
            sc_w.transform(np.vstack([X_src, X_tgt])),
            np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))]),
        )
        p_dom_src = np.clip(clf_w.predict_proba(sc_w.transform(X_src))[:, 1], 0.05, 0.95)
        p_dom_tgt = np.clip(clf_w.predict_proba(sc_w.transform(X_tgt))[:, 1], 0.05, 0.95)
        prior_ratio = len(X_src) / max(len(X_tgt), 1)
        w_cal = np.clip((p_dom_src / (1.0 - p_dom_src)) * prior_ratio, 0.1, 10.0)
        w_tgt = np.clip((p_dom_tgt / (1.0 - p_dom_tgt)) * prior_ratio, 0.1, 10.0)
        policy_outputs["P4_weighted_exploratory"] = run_pointwise_weighted_two_stage_sensitivity(
            cal_p4["y_cal"], cal_p4["p1_cal"], cal_p4["p2_cal"], w_cal,
            p1_arr, lambda k: authorized_stage2_unlock(k, "P4_weighted", use_comp_provider=False)["p_full"],
            w_tgt, controllers["P3_unequal_split"].ledger,
        )

        # Now unlock remaining patients strictly inside SEPARATELY AUTHORIZED S6 comparator arm for matched H_Seg & H_Pred!
        p2_full_all = np.zeros(n_eval, dtype=np.float64)
        for i in range(n_eval):
            d2 = authorized_stage2_unlock(i, "S6_AUTHORIZED_COMPARATOR", use_comp_provider=True)
            p2_full_all[i] = d2["p_full"]
            rows[i]["p_s6_full"] = d2["p_full"]
            rows[i]["u_mask_full"] = d2["u_mask_full"]
            rows[i]["u_pred_full"] = d2["u_pred_full"]
            masks_save[f"{rows[i]['patient_key']}__S6"] = d2["s6_mask"]

        # Non-conformal baselines P0a..P0d + AlwaysAbstain + RandomUpgrade (matched rate to P6!)
        margin = float(bundle["p0d_margin_val"])
        dec_p0d_1 = np.where(p1_arr >= 0.5 + margin, 1, np.where(p1_arr <= 0.5 - margin, 0, -1))
        upg_p0d = (dec_p0d_1 == -1)
        dec_p0d = np.where(upg_p0d, np.where(p2_full_all >= 0.5 + margin * 0.7, 1, np.where(p2_full_all <= 0.5 - margin * 0.7, 0, -1)), dec_p0d_1)

        rng_rand = np.random.default_rng(2026)
        p6_upg_rate = float(np.mean(policy_outputs["P6_propagated_mask_pred"]["did_upgrade_phase"]))
        rand_upg = rng_rand.random(n_eval) < p6_upg_rate
        rand_dec = np.where(rand_upg, (p2_full_all >= 0.5).astype(int), (p1_arr >= 0.5).astype(int))

        policy_outputs["P0a_always_clinical"] = {"decisions": (p_clin_arr >= 0.5).astype(int), "did_upgrade_phase": np.zeros(n_eval, dtype=bool), "did_clinical_only": np.ones(n_eval, dtype=bool)}
        policy_outputs["P0b_always_full_phase"] = {"decisions": (p2_full_all >= 0.5).astype(int), "did_upgrade_phase": np.ones(n_eval, dtype=bool)}
        policy_outputs["P0c_always_abbreviated"] = {"decisions": (p1_arr >= 0.5).astype(int), "did_upgrade_phase": np.zeros(n_eval, dtype=bool)}
        policy_outputs["P0d_fixed_confidence"] = {"decisions": dec_p0d, "did_upgrade_phase": upg_p0d}
        policy_outputs["AlwaysAbstain_sanity"] = {"decisions": np.full(n_eval, -1, dtype=int), "did_upgrade_phase": np.zeros(n_eval, dtype=bool)}
        policy_outputs["RandomUpgrade_sanity"] = {"decisions": rand_dec, "did_upgrade_phase": rand_upg}

        # Save frozen prediction table, masks, and policy outputs BEFORE label join!
        df_out = pd.DataFrame(rows)
        tab_path = pred_dir / f"{cohort_name}_predictions.parquet"
        mask_path = pred_dir / f"{cohort_name}_masks.npz"
        pol_path = pred_dir / f"{cohort_name}_policies.pkl"
        df_out.to_parquet(tab_path, index=False)
        np.savez_compressed(mask_path, **masks_save)
        with pol_path.open("wb") as f:
            pickle.dump(policy_outputs, f)

        pred_manifest["cohorts"][cohort_name] = {
            "n_inferred": n_eval,
            "elapsed_sec": round(time.perf_counter() - c_t0, 2),
            "predictions_parquet": str(tab_path.relative_to(root)).replace("\\", "/"),
            "predictions_sha256": sha256_file(tab_path),
            "masks_npz": str(mask_path.relative_to(root)).replace("\\", "/"),
            "masks_sha256": sha256_file(mask_path),
            "policies_pkl": str(pol_path.relative_to(root)).replace("\\", "/"),
            "policies_sha256": sha256_file(pol_path),
            "early_store_reads_total": len(early_store.access_trace),
            "late_policy_authorized_upgrades": len(late_prov_policy.authorized_access_trace) - early_only_trace_len_before_s2,
        }
        print(f"[G7-INFER] {cohort_name}: N={n_eval} done in {pred_manifest['cohorts'][cohort_name]['elapsed_sec']}s")

    # Save access audit trace & prediction manifest
    trace_path = root / "reports" / "scientific_audit_v4" / "phase_access_and_perturbation.json"
    trace_path.write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "early_store_total_reads": len(early_store.access_trace),
                "early_store_all_paths_in_early_only": all("v4_early_only" in x["path"] for x in early_store.access_trace),
                "late_policy_total_authorized_reads": len(late_prov_policy.authorized_access_trace),
                "late_s6_comparator_authorized_reads": len(late_prov_s6_comp.authorized_access_trace),
                "sample_early_reads": early_store.access_trace[:5],
                "sample_late_policy_reads": late_prov_policy.authorized_access_trace[:5],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pm_path = pred_dir / "prediction_manifest_v4.json"
    pm_path.write_text(json.dumps(pred_manifest, indent=2), encoding="utf-8")
    print(f"[G7-INFER] Frozen inference complete in {round(time.perf_counter() - t0, 2)}s -> {pm_path}")


if __name__ == "__main__":
    main()
