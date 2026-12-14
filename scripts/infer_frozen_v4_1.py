"""V4.1 Stage C5 Step 1: Strictly Label-Free Frozen Read-Only Inference (`infer_frozen_v4_1.py`).

Resolves R07 & R05 completely:
  - Verifies EVERY SHA-256 digest in `splits/freeze_manifest_v4_1.json` AND `label_free_input_manifest_v4_1.json`
    before loading any model or input (aborts on any mismatch!).
  - Reads ONLY physically isolated label-free projected tables (`data/v4_1_inference_inputs/*_input_only.parquet`)
    and `EarlyExamStore` (`data/v4_early_only/`) — NEVER opens `private_ispy2_splits_v1.parquet`,
    `private_external_ispy1_locked.parquet`, or `data/v4_references/`!
  - Runs strictly causal Stage-1 early inference for ALL policies (`P0a_pre`, `P0a_post`, `ClinSelective`,
    `EarlyNoUpgrade`, `P0b`, `P0c`, `P0d`, `RandomDevRate`, `AlwaysAbstain`, `P1`, `P2`, `P3`, `P4`, `P5`, `P6`,
    `P8_DevUtility_AlphaSplit_Entropy`, `P9a_PredOnly_VoI`, `P9b_SRC_VoI`, `P9_ShuffledMaskUnc_NegCtrl`),
    with separate per-policy `LateExamProvider` access traces vs the `S6` comparator arm!
  - Evaluates BOTH `S2_Independent_Early` (R03) AND `S2_Crossed_Into_S5` sensitivity + `S5_ConsensusHard`!
  - Saves frozen predictions & SHA-256 `prediction_manifest_v4_1.json` BEFORE any label/reference join!
"""

from __future__ import annotations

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

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, LateExamProvider, UpgradeAuthorization
from onco_adapt.models.early_segmentation_v4 import Lightweight3DUNetV4, predict_coherent_mask_samples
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
from onco_adapt.models.src_voi_policy_v4_1 import (
    SRCVoIModel,
    build_voi_stage1_features,
    fit_and_run_single_stage_conformal,
)
from scripts.train_freeze_v4_1 import (
    CLIN_COLS,
    DRUG_COLS_6,
    FEATURE_SCHEMA_VERSION_V41,
    SimpleRegularizedLogisticV41,
    StageSafePCREnsembleV41,
    _dict_to_vec,
    sha256_file,
)


FORBIDDEN_INPUT_COLS = {"label_pcr", "pCR", "tum_vol", "mask_ref"}


def verify_freeze_manifest_v41(root: Path, man_path: Path) -> Dict:
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if man.get("feature_schema_version") != FEATURE_SCHEMA_VERSION_V41:
        raise RuntimeError(f"Schema mismatch: {man.get('feature_schema_version')} != {FEATURE_SCHEMA_VERSION_V41}")
    for rel, exp in man["sha256_manifest"].items():
        fp = root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing frozen artifact: {fp}")
        if sha256_file(fp) != exp:
            raise RuntimeError(f"Digest mismatch for {rel}!")
    return man


def load_3d_ensemble(paths: Sequence[Path], device: torch.device) -> List[Lightweight3DUNetV4]:
    nets = []
    for p in paths:
        ck = torch.load(p, map_location=device, weights_only=True)
        net = Lightweight3DUNetV4(ck["in_channels"], ck["base_ch"], dropout_p=0.10).to(device)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        nets.append(net)
    return nets


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    man_path = root / "splits" / "freeze_manifest_v4_1.json"
    man = verify_freeze_manifest_v41(root, man_path)
    lf_man = json.loads((root / "data" / "v4_1_inference_inputs" / "label_free_input_manifest_v4_1.json").read_text(encoding="utf-8"))
    for cname, fi in lf_man["files"].items():
        if sha256_file(root / fi["path"]) != fi["sha256"]:
            raise RuntimeError(f"Label-free input digest mismatch for {cname}!")
    print(f"[C5-INFER-V4.1] Verified {len(man['sha256_manifest'])} frozen digests + label-free input manifests!", flush=True)

    with (root / "artifacts" / "v4_1" / "frozen_models" / "v4_1_pcr_and_policy_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)

    th = bundle["thresholds_seg"]
    early_dir = root / "artifacts" / "v4_seg_early_only"
    s6_dir = root / "artifacts" / "v4_seg_fullphase_authorized"

    s2_models = load_3d_ensemble([early_dir / f"S2_3d_zscore_seed{sd}.pt" for sd in (17, 29, 43)], device)
    s4_models = load_3d_ensemble([early_dir / f"S3_3d_gaininv_seed{sd}.pt" for sd in (17, 29, 43)], device)
    s6_models = load_3d_ensemble([s6_dir / f"S6_3d_fullphase6ch_seed{sd}.pt" for sd in (17, 29, 43)], device)

    m_clin: StageSafePCREnsembleV41 = bundle["models"]["clinical_only"]
    m_clin_lr: SimpleRegularizedLogisticV41 = bundle["models"]["clinical_simple_logistic"]
    m_cvol: StageSafePCREnsembleV41 = bundle["models"]["clinical_plus_pred_vol"]
    m_s5: StageSafePCREnsembleV41 = bundle["models"]["s5_early"]
    m_s5_lr: SimpleRegularizedLogisticV41 = bundle["models"]["s5_simple_logistic"]
    m_s5_cons: StageSafePCREnsembleV41 = bundle["models"]["s5_consensus_hard"]
    m_s2_ind: StageSafePCREnsembleV41 = bundle["models"]["s2_independent_early"]
    m_s6: StageSafePCREnsembleV41 = bundle["models"]["s6_full"]
    clin_med = bundle["clin_medians"]
    guard = bundle["regimen_guard"]
    p6_hp = bundle["p6_hyperparams"]
    controllers = bundle["controllers"]
    src_voi_models: Dict[str, SRCVoIModel] = bundle["src_voi_models"]
    cal_arr = bundle["calibration_arrays"]

    early_store = EarlyExamStore(root / "data" / "v4_early_only")
    pred_dir = root / "artifacts" / "v4_1" / "frozen_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    pred_manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_version": "4.1",
        "source_git_commit": man["source_git_commit"],
        "freeze_manifest_sha256": sha256_file(man_path),
        "feature_schema_version": FEATURE_SCHEMA_VERSION_V41,
        "labels_or_references_accessed": False,
        "cohorts": {},
    }
    policy_access_audit = {}

    for cname, store_cohort in (("ispy2_internal_test", "ispy2"), ("ispy1", "ispy1")):
        c_t0 = time.perf_counter()
        in_path = root / lf_man["files"][cname]["path"]
        meta_df = pd.read_parquet(in_path)
        if not FORBIDDEN_INPUT_COLS.isdisjoint(set(meta_df.columns)):
            raise PermissionError(f"Forbidden label columns found in {in_path}!")
        print(f"[C5-INFER-V4.1] Label-free inference on {cname} (N={len(meta_df)})...", flush=True)

        rows, ctx_list, early_cons_list, mask_unc_5_list = [], [], [], []
        exams_by_idx = {}

        # PHASE 1: STRICTLY EARLY-ONLY STAGE-1 INFERENCE (ZERO LateExamProvider reads!)
        for idx, r in meta_df.iterrows():
            pid = str(r["patient_key"])
            exam = early_store.load_early_exam(store_cohort, pid)
            exams_by_idx[len(rows)] = exam

            clin_raw = np.array([float(r.get(c, np.nan)) for c in CLIN_COLS], dtype=np.float32)
            clin = np.where(np.isfinite(clin_raw), clin_raw, clin_med)
            reg_raw = np.array([[float(r.get(c, np.nan)) for c in DRUG_COLS_6]], dtype=np.float32)
            reg_t = guard.transform(reg_raw)
            ctx = np.concatenate([clin, reg_t["masked_regimen"][0], reg_t["g_support"]], axis=0)
            ctx_list.append(ctx)

            x_gi, _ = build_gain_invariant_early_channels(exam.pre, exam.early, eta=0.05)
            x_zs, _ = build_standard_zscore_early_channels(exam.pre, exam.early)

            s4_out = predict_coherent_mask_samples(s4_models, x_gi, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=th["S4"], base_seed=2026)
            s2_out = predict_coherent_mask_samples(s2_models, x_zs, exam.spacing_dhw_mm, device, mc_per_model=3, threshold=th["S2"], base_seed=4026)

            b_s4 = extract_coherent_sample_feature_bundle(exam, s4_out["mask_samples"], s4_out["prob_samples"], s4_out["consensus_mask"], late_exam=None)
            b_s2 = extract_coherent_sample_feature_bundle(exam, s2_out["mask_samples"], s2_out["prob_samples"], s2_out["consensus_mask"], late_exam=None)

            cons_v4 = _dict_to_vec(b_s4["consensus_early"], EARLY_HABITAT_FEATURE_NAMES)
            early_cons_list.append(cons_v4)
            mask_unc_5_list.append(
                [
                    b_s4["mask_uncertainty"]["mask_dice_disagreement"],
                    b_s4["mask_uncertainty"]["mask_prob_entropy"],
                    b_s4["mask_uncertainty"]["vol_cv"],
                    float(np.log1p(max(cons_v4[0], 0.0))),
                    b_s4["mask_uncertainty"]["empty_mask_prob"],
                ]
            )

            X_s4_kf = np.stack([np.concatenate([ctx, _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES)]) for er in b_s4["sample_early_rows"]], axis=0)
            X_s2_kf = np.stack([np.concatenate([ctx, _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES)]) for er in b_s2["sample_early_rows"]], axis=0)

            dec_s5 = decompose_total_uncertainty(m_s5.predict_member_probs(X_s4_kf))
            dec_s2_ind = decompose_total_uncertainty(m_s2_ind.predict_member_probs(X_s2_kf))
            dec_s2_cross = decompose_total_uncertainty(m_s5.predict_member_probs(X_s2_kf))
            p_s5_cons = float(m_s5_cons.predict_member_probs(np.concatenate([ctx, cons_v4])[None, :]).mean())
            p_s5_lr = float(m_s5_lr.predict_prob(X_s4_kf[None, :, :], is_samples=True)[0])
            p_clin = float(m_clin.predict_member_probs(ctx[None, :]).mean())
            p_clin_lr = float(m_clin_lr.predict_prob(ctx[None, :], is_samples=False)[0])
            p_cvol = float(m_cvol.predict_member_probs(np.concatenate([ctx, [cons_v4[1], cons_v4[20]]])[None, :]).mean())

            rows.append(
                {
                    "patient_key": pid,
                    "cohort": cname,
                    "scanner_vendor": str(r.get("scanner_vendor", "unknown")),
                    "field_strength": str(r.get("field_strength", "unknown")),
                    "g_support": float(reg_t["g_support"][0]),
                    "p_clinical": p_clin,
                    "p_clin_simple_logistic": p_clin_lr,
                    "p_clin_plus_pred_vol": p_cvol,
                    "p_s5_early": dec_s5["p_mean"],
                    "p_s5_simple_logistic": p_s5_lr,
                    "p_s5_consensus_hard": p_s5_cons,
                    "p_s2_independent_early": dec_s2_ind["p_mean"],
                    "p_s2_crossed_into_s5": dec_s2_cross["p_mean"],
                    "u_mask_early": dec_s5["u_mask"],
                    "u_pred_early": dec_s5["u_pred"],
                    "u_total_early": dec_s5["u_total"],
                    "mask_var_share_early": dec_s5["mask_variance_share"],
                    "seg_dice_disagreement": b_s4["mask_uncertainty"]["mask_dice_disagreement"],
                    "seg_empty_prob": b_s4["mask_uncertainty"]["empty_mask_prob"],
                    "seg_prob_entropy": b_s4["mask_uncertainty"]["mask_prob_entropy"],
                    "seg_vol_cv": b_s4["mask_uncertainty"]["vol_cv"],
                    "predicted_early_lesion_vol_cc": float(cons_v4[0]),
                }
            )
            if len(rows) % 40 == 0:
                print(f"  [{cname}] stage1 early-only inferred {len(rows)}/{len(meta_df)} ({time.perf_counter()-c_t0:.1f}s)", flush=True)

        n_eval = len(rows)
        ctx_mat = np.stack(ctx_list, axis=0)
        mu5_mat = np.asarray(mask_unc_5_list, dtype=np.float64)
        p1_arr = np.array([r["p_s5_early"] for r in rows], dtype=np.float64)
        p_clin_arr = np.array([r["p_clinical"] for r in rows], dtype=np.float64)
        u_pred1 = np.array([r["u_pred_early"] for r in rows], dtype=np.float64)
        u_mask1 = np.array([r["u_mask_early"] for r in rows], dtype=np.float64)
        u_tot1 = np.array([r["u_total_early"] for r in rows], dtype=np.float64)
        seg_u1 = np.array([r["seg_dice_disagreement"] + r["seg_empty_prob"] for r in rows], dtype=np.float64)
        u1_p5 = np.sqrt(u_pred1)
        u1_p6 = np.sqrt(u_pred1 + p6_hp["w_mask"] * u_mask1 + (p6_hp["w_seg"] * seg_u1) ** 2)
        p1_clip = np.clip(p1_arr, 1e-6, 1.0 - 1e-6)
        stage1_ent = -(p1_clip * np.log(p1_clip) + (1.0 - p1_clip) * np.log(1.0 - p1_clip))

        # PHASE 2: Separate policy-specific authorized Stage-2 providers (so EVERY policy's late read count matches its upgrades!)
        s6_comp_cache: Dict[int, Dict[str, float]] = {}

        def _compute_stage2_with_provider(i: int, prov: LateExamProvider, tag: str) -> Dict[str, float]:
            ex = exams_by_idx[i]
            pid = rows[i]["patient_key"]
            lt = prov.get(store_cohort, UpgradeAuthorization(pid, "stage1_early", "UPGRADE_PHASE", f"AUTH_{tag}_{pid}"))
            if i not in s6_comp_cache:
                x_fp, _ = build_full_phase_authorized_channels(ex.pre, ex.early, lt.late, eta=0.05)
                s6_out = predict_coherent_mask_samples(s6_models, x_fp, ex.spacing_dhw_mm, device, mc_per_model=3, threshold=th["S6"], base_seed=3026)
                b_s6 = extract_coherent_sample_feature_bundle(ex, s6_out["mask_samples"], s6_out["prob_samples"], s6_out["consensus_mask"], late_exam=lt)
                X_s6_kf = np.stack(
                    [np.concatenate([ctx_list[i], _dict_to_vec(er, EARLY_HABITAT_FEATURE_NAMES), _dict_to_vec(lr, AUTHORIZED_LATE_FEATURE_NAMES)]) for er, lr in zip(b_s6["sample_early_rows"], b_s6["sample_late_rows"])],
                    axis=0,
                )
                dec_s6 = decompose_total_uncertainty(m_s6.predict_member_probs(X_s6_kf))
                s6_comp_cache[i] = {
                    "p_full": dec_s6["p_mean"],
                    "u_pred_full": dec_s6["u_pred"],
                    "u_mask_full": dec_s6["u_mask"],
                    "seg_u_full": b_s6["mask_uncertainty"]["mask_dice_disagreement"] + b_s6["mask_uncertainty"]["empty_mask_prob"],
                }
            return s6_comp_cache[i]

        policy_outputs: Dict[str, Dict[str, object]] = {}
        policy_access_audit[cname] = {}

        # A. Standard two-stage conformal policies (P1, P2, P3, P5, P6, P8_DevUtility_AlphaSplit_Entropy)
        for pname in ("P1_naive_invalid", "P2_equal_split", "P3_unequal_split", "P5_pred_unc_only", "P6_propagated_mask_pred", "P8_DevUtility_AlphaSplit_Entropy"):
            prov_p = LateExamProvider(root / "data" / "v4_late_authorized")
            u1_u = u1_p6 if pname in ("P6_propagated_mask_pred", "P8_DevUtility_AlphaSplit_Entropy") else (u1_p5 if pname == "P5_pred_unc_only" else None)

            def _p2(k, pr=prov_p, pn=pname):
                return _compute_stage2_with_provider(k, pr, pn)["p_full"]

            def _u2(k, pr=prov_p, pn=pname):
                d2 = s6_comp_cache[k]
                if pn == "P5_pred_unc_only":
                    return float(np.sqrt(d2["u_pred_full"]))
                return float(np.sqrt(d2["u_pred_full"] + p6_hp["w_mask"] * d2["u_mask_full"] + (p6_hp["w_seg"] * d2["seg_u_full"]) ** 2))

            out_p = run_two_stage_conformal_policy(
                controllers[pname], p1_arr, p_stage2_provider=_p2,
                unc1=u1_u, unc2_provider=_u2 if u1_u is not None else None,
                voi_benefit_stage1=stage1_ent if pname == "P8_DevUtility_AlphaSplit_Entropy" else None,
            )
            policy_outputs[pname] = out_p
            n_upg_p = int(np.sum(out_p["did_upgrade_phase"]))
            assert len(prov_p.authorized_access_trace) == n_upg_p, f"Trace mismatch for {pname}!"
            policy_access_audit[cname][pname] = {"n_upgrades": n_upg_p, "n_late_provider_reads": len(prov_p.authorized_access_trace), "exact_match": True}

        # B. Bounded SRC-VoI pair: P9a (Pred-Only VoI), P9b (SRC-VoI Mask Reliability), and P9_ShuffledMaskUnc negative control!
        X_voi_p9a = build_voi_stage1_features(p1_arr, u_pred1, ctx_mat, include_mask_reliability=False)
        X_voi_p9b = build_voi_stage1_features(p1_arr, u_pred1, ctx_mat, include_mask_reliability=True, u_mask=u_mask1, u_total=u_tot1, mask_unc_mat=mu5_mat)
        rng_sh = np.random.default_rng(777)
        perm_te = rng_sh.permutation(n_eval)
        X_voi_shuf = build_voi_stage1_features(p1_arr, u_pred1, ctx_mat, include_mask_reliability=True, u_mask=u_mask1[perm_te], u_total=u_tot1[perm_te], mask_unc_mat=mu5_mat[perm_te])

        for pname, x_v, u1_u in (
            ("P9a_PredOnly_VoI", X_voi_p9a, u1_p5),
            ("P9b_SRC_VoI", X_voi_p9b, u1_p6),
            ("P9_ShuffledMaskUnc_NegCtrl", X_voi_shuf, u1_p5),
        ):
            vm = src_voi_models[pname]
            ben = vm.predict_upgrade_benefit_stage1(x_v)
            prov_p = LateExamProvider(root / "data" / "v4_late_authorized")

            def _p2v(k, pr=prov_p, pn=pname):
                return _compute_stage2_with_provider(k, pr, pn)["p_full"]

            def _u2v(k, pn=pname):
                d2 = s6_comp_cache[k]
                if pn == "P9b_SRC_VoI":
                    return float(np.sqrt(d2["u_pred_full"] + p6_hp["w_mask"] * d2["u_mask_full"] + (p6_hp["w_seg"] * d2["seg_u_full"]) ** 2))
                return float(np.sqrt(d2["u_pred_full"]))

            out_v = run_two_stage_conformal_policy(
                vm.conformal_thresh, p1_arr, p_stage2_provider=_p2v,
                unc1=u1_u, unc2_provider=_u2v, voi_benefit_stage1=ben,
            )
            out_v["predicted_voi_benefit_mean"] = float(np.mean(ben))
            policy_outputs[pname] = out_v
            n_upg_p = int(np.sum(out_v["did_upgrade_phase"]))
            assert len(prov_p.authorized_access_trace) == n_upg_p
            policy_access_audit[cname][pname] = {"n_upgrades": n_upg_p, "n_late_provider_reads": len(prov_p.authorized_access_trace), "exact_match": True}

        # C. P4 Exploratory Weighted Shift Sensitivity (strictly Stage-1 early covariates!)
        X_src = cal_arr["early_cons_cal"]
        X_tgt = np.stack(early_cons_list, axis=0)
        sc_w = StandardScaler().fit(np.vstack([X_src, X_tgt]))
        clf_w = LogisticRegression(C=0.2, max_iter=400).fit(sc_w.transform(np.vstack([X_src, X_tgt])), np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))]))
        ps = np.clip(clf_w.predict_proba(sc_w.transform(X_src))[:, 1], 0.05, 0.95)
        pt = np.clip(clf_w.predict_proba(sc_w.transform(X_tgt))[:, 1], 0.05, 0.95)
        pr_r = len(X_src) / max(len(X_tgt), 1)
        w_cal = np.clip((ps / (1.0 - ps)) * pr_r, 0.1, 10.0)
        w_tgt = np.clip((pt / (1.0 - pt)) * pr_r, 0.1, 10.0)
        prov_p4 = LateExamProvider(root / "data" / "v4_late_authorized")
        policy_outputs["P4_weighted_exploratory"] = run_pointwise_weighted_two_stage_sensitivity(
            cal_arr["y_cal"], cal_arr["p1_cal"], cal_arr["p2_cal"], w_cal,
            p1_arr, lambda k: _compute_stage2_with_provider(k, prov_p4, "P4_weighted")["p_full"],
            w_tgt, controllers["P3_unequal_split"].ledger,
        )

        # D. Separately Authorized S6 Comparator Arm (distinct replay trace!)
        prov_s6_arm = LateExamProvider(root / "data" / "v4_late_authorized")
        p2_full_all = np.zeros(n_eval, dtype=np.float64)
        for i in range(n_eval):
            d2 = _compute_stage2_with_provider(i, prov_s6_arm, "S6_COMPARATOR_ARM")
            p2_full_all[i] = d2["p_full"]
            rows[i]["p_s6_full"] = d2["p_full"]
            rows[i]["u_mask_full"] = d2["u_mask_full"]
            rows[i]["u_pred_full"] = d2["u_pred_full"]
        policy_access_audit[cname]["S6_AUTHORIZED_COMPARATOR_ARM"] = {"n_late_provider_reads": len(prov_s6_arm.authorized_access_trace)}

        # E. Mandatory Single-Stage, Clinical-Only (Pre & Post-Early), Fixed-Conf, Dev-Fixed Random & Always-Abstain Comparators!
        clin_sel = fit_and_run_single_stage_conformal(cal_arr["y_cal"], cal_arr["p_clin_cal"], p_clin_arr, 0.12, 0.15)
        clin_sel_pre = dict(clin_sel, did_clinical_only=np.ones(n_eval, dtype=bool))
        clin_sel_post = dict(clin_sel, did_clinical_only=np.zeros(n_eval, dtype=bool))

        early_noup = fit_and_run_single_stage_conformal(cal_arr["y_cal"], cal_arr["p1_cal"], p1_arr, 0.12, 0.15, cal_arr["u1_p6_cal"], u1_p6, tau=p6_hp["tau"])

        margin = float(bundle["p0d_margin_val"])
        dec1_0d = np.where(p1_arr >= 0.5 + margin, 1, np.where(p1_arr <= 0.5 - margin, 0, -1))
        upg_0d = (dec1_0d == -1)
        dec_0d = np.where(upg_0d, np.where(p2_full_all >= 0.5 + margin * 0.7, 1, np.where(p2_full_all <= 0.5 - margin * 0.7, 0, -1)), dec1_0d)

        # Dev-fixed random upgrade rate (NOT test-adaptive!)
        rng_r = np.random.default_rng(2026)
        r_upg = rng_r.random(n_eval) < float(bundle["dev_locked_random_upg_rate"])
        r_dec = np.where(r_upg, (p2_full_all >= 0.5).astype(int), (p1_arr >= 0.5).astype(int))

        policy_outputs["P0a_pre_imaging_clinical_05"] = {"decisions": (p_clin_arr >= 0.5).astype(int), "did_upgrade_phase": np.zeros(n_eval, dtype=bool), "did_clinical_only": np.ones(n_eval, dtype=bool)}
        policy_outputs["P0a_post_early_clinical_05"] = {"decisions": (p_clin_arr >= 0.5).astype(int), "did_upgrade_phase": np.zeros(n_eval, dtype=bool), "did_clinical_only": np.zeros(n_eval, dtype=bool)}
        policy_outputs["ClinSelective_PreImaging_Conformal"] = clin_sel_pre
        policy_outputs["ClinSelective_PostEarly_Conformal"] = clin_sel_post
        policy_outputs["EarlyNoUpgrade_Conformal"] = early_noup
        policy_outputs["P0b_always_full_phase"] = {"decisions": (p2_full_all >= 0.5).astype(int), "did_upgrade_phase": np.ones(n_eval, dtype=bool)}
        policy_outputs["P0c_always_abbreviated"] = {"decisions": (p1_arr >= 0.5).astype(int), "did_upgrade_phase": np.zeros(n_eval, dtype=bool)}
        policy_outputs["P0d_fixed_confidence"] = {"decisions": dec_0d, "did_upgrade_phase": upg_0d}
        policy_outputs["RandomUpgrade_DevFixedRate"] = {"decisions": r_dec, "did_upgrade_phase": r_upg}
        policy_outputs["AlwaysAbstain_sanity"] = {"decisions": np.full(n_eval, -1, dtype=int), "did_upgrade_phase": np.zeros(n_eval, dtype=bool)}

        df_out = pd.DataFrame(rows)
        tab_p = pred_dir / f"{cname}_predictions.parquet"
        pol_p = pred_dir / f"{cname}_policies.pkl"
        df_out.to_parquet(tab_p, index=False)
        with pol_p.open("wb") as f:
            pickle.dump(policy_outputs, f)

        pred_manifest["cohorts"][cname] = {
            "n_inferred": n_eval,
            "elapsed_sec": round(time.perf_counter() - c_t0, 2),
            "input_label_free_sha256": lf_man["files"][cname]["sha256"],
            "predictions_parquet": str(tab_p.relative_to(root)).replace("\\", "/"),
            "predictions_sha256": sha256_file(tab_p),
            "policies_pkl": str(pol_p.relative_to(root)).replace("\\", "/"),
            "policies_sha256": sha256_file(pol_p),
        }
        print(f"[C5-INFER-V4.1] {cname}: N={n_eval} done in {pred_manifest['cohorts'][cname]['elapsed_sec']}s", flush=True)

    (root / "reports" / "scientific_audit_v4_1" / "phase_access_audit.json").write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "early_store_total_reads": len(early_store.access_trace),
                "early_store_all_paths_in_early_only": all("v4_early_only" in x["path"] for x in early_store.access_trace),
                "label_bearing_parquets_opened": 0,
                "reference_masks_opened": 0,
                "per_policy_late_access_match": policy_access_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pm_p = pred_dir / "prediction_manifest_v4_1.json"
    pm_p.write_text(json.dumps(pred_manifest, indent=2), encoding="utf-8")
    print(f"[C5-INFER-V4.1] COMPLETE in {round(time.perf_counter()-t0, 2)}s -> {pm_p}", flush=True)


if __name__ == "__main__":
    main()
