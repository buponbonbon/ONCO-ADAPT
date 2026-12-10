"""Print concise, complete audit summary of Gate G3 and Gate G5b V3 results (including CIs)."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    g5 = json.loads((root / "reports" / "scientific_audit_v3" / "g5_v3_external_evaluation_results.json").read_text(encoding="utf-8"))
    for k, v in g5.items():
        if not isinstance(v, dict) or "models" not in v:
            continue
        print(f"\n================ {k} ================")
        print(f"Status: {v['governance_status']} | N={v['n_evaluated']} | pCR={v['n_pcr_pos']} ({v['pcr_rate_pct']}%) | ESS={v['stopping'].get('ess_stage1')}/{v['stopping'].get('ess_stage2')}")
        for mk, mv in v["models"].items():
            print(f"  {mk:34s} | AUROC={mv['auroc']:.4f} AUPRC={mv['auprc']:.4f} Brier={mv['brier']:.4f} ECE={mv['ece']:.4f} AURC={mv['aurc']:.4f}")
        print("  -- Paired Bootstrap 95% CIs (2,000 reps) --")
        for bk, bv in v["paired_bootstrap_2000"].items():
            print(
                f"    {bk:38s} | dAUC={bv['delta_auroc']:+.4f} {bv['delta_auroc_ci95']} | "
                f"dPR={bv['delta_auprc']:+.4f} {bv['delta_auprc_ci95']} | dBrier={bv['delta_brier']:+.4f} {bv['delta_brier_ci95']}"
            )
        print("  -- Stopping Policies (Dual Estimands + Wilson 95% CIs) --")
        for pk, pv in v["stopping"]["policies"].items():
            st = pv.get("stage_stop_pct", {})
            print(
                f"    {pk:42s} | Cov={pv['coverage_pct']:5.1f}% Stages={st} Acc={pv['certified_accuracy']*100:5.1f}% ({pv['certified_accuracy_k_n']}) "
                f"FN_pop={pv['conformal_fn_k_n']}({pv['conformal_fn_miscoverage']*100:4.1f}%, CI={pv['conformal_fn_wilson95']}) "
                f"FP_pop={pv['conformal_fp_k_n']}({pv['conformal_fp_miscoverage']*100:4.1f}%, CI={pv['conformal_fp_wilson95']}) "
                f"FN_dec={pv['decided_only_fn_k_n']} FP_dec={pv['decided_only_fp_k_n']} Cost={pv['avg_proxy_cost']:.2f}"
            )
        if "lambda_sweep_p3" in v["stopping"]:
            print("  -- Lambda Sweep (P3) --")
            for lam, pv in v["stopping"]["lambda_sweep_p3"].items():
                print(
                    f"    lam={lam:4s} | Cov={pv['coverage_pct']:5.1f}% Stages={pv['stage_stop_pct']} "
                    f"Acc={pv['certified_accuracy']*100:5.1f}% FN={pv['conformal_fn_k_n']} FP={pv['conformal_fp_k_n']} Cost={pv['avg_proxy_cost']:.3f}"
                )


if __name__ == "__main__":
    main()
