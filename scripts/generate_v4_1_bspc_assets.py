"""Generate Elsevier BSPC (Biomedical Signal Processing and Control) mandatory submission assets.

Creates inside `manuscript/v4_1_bspc/`:
  1. `graphical_abstract_bspc.pdf` & `graphical_abstract_bspc.tiff` (>=1600x640 px @ 300 dpi; Elsevier spec >=1328x531 px!)
  2. `highlights_bspc.txt` (+ `.docx` if python-docx available), strictly verifying EVERY bullet <= 85 characters!
  3. Copies auto-generated macros, figures, and verified BibTeX cleanly from `manuscript/v4_1/`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "reports" / "scientific_audit_v4_1"
V41_DIR = ROOT / "manuscript" / "v4_1"
BSPC_DIR = ROOT / "manuscript" / "v4_1_bspc"
BSPC_DIR.mkdir(parents=True, exist_ok=True)

HIGHLIGHTS = [
    "Automated early-phase (<=240s) full-FOV 3D MRI FTV estimation on native grids.",
    "Gain-invariant 3D ensemble resists 8% noise better than matched Z-score (-0.001).",
    "Unsupervised mask ensemble QC flags Dice<0.50 failures (AUROC 0.909 / 0.871).",
    "Strict fixed-epoch OOF audit finds early pCR noninferiority is not established.",
    "Bounded SRC-VoI fails cross-trial shift; 2-vox motion and break-even c_ref>=1.15.",
]


def build_highlights() -> None:
    for i, h in enumerate(HIGHLIGHTS, 1):
        assert len(h) <= 85, f"Highlight #{i} exceeds 85 chars ({len(h)}): {h}"
    txt = "Highlights (Biomedical Signal Processing and Control — Max 85 chars/bullet)\n\n" + "\n".join(
        f"- {h}" for h in HIGHLIGHTS
    ) + "\n"
    (BSPC_DIR / "highlights_bspc.txt").write_text(txt, encoding="utf-8")
    try:
        import docx
        doc = docx.Document()
        doc.add_heading("Highlights", level=1)
        for h in HIGHLIGHTS:
            doc.add_paragraph(h, style="List Bullet")
        doc.save(str(BSPC_DIR / "highlights_bspc.docx"))
    except Exception:
        pass
    print("[BSPC] Verified 5 Highlights (lengths:", [len(h) for h in HIGHLIGHTS], ")", flush=True)


def build_graphical_abstract() -> None:
    """Landscape Graphical Abstract at 1800 x 720 px (6.0 x 2.4 in @ 300 dpi) — strictly exceeds 1328 x 531 px!"""
    fig = plt.figure(figsize=(10.0, 4.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    # Clean white background + top banner
    ax.add_patch(patches.Rectangle((0, 0), 10, 4, facecolor="#FFFFFF", edgecolor="none"))
    ax.add_patch(patches.Rectangle((0.15, 3.40), 9.70, 0.46, facecolor="#0F172A", edgecolor="none"))
    ax.text(
        5.0, 3.63,
        "PK-SegStop V4.1: Early-Phase Breast DCE-MRI Signal Processing, Unsupervised Mask QC & Failure-Mode Audit",
        color="white", fontsize=10.4, fontweight="bold", ha="center", va="center", family="DejaVu Sans",
    )

    # Panel 1 (Left): Isolated Signal-Processing Pipeline
    p1 = patches.FancyBboxPatch((0.20, 0.35), 2.85, 2.88, boxstyle="round,pad=0.06,rounding_size=0.10", facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=1.5)
    ax.add_patch(p1)
    ax.text(1.625, 3.04, "1. Isolated Early-Phase Pipeline", color="#1E3A8A", fontsize=9.2, fontweight="bold", ha="center")
    steps = [
        ("Full-FOV Abbrev. MRI", "Pre (S0) + Early (S1 <= 240s)\nLabel-free inputs; 0 ref/late reads"),
        ("Gain-Invariant Transform", "A = p75(S0>0) -> [Z0, Z1, D, PE]\nExact common-gain invariance"),
        ("Coherent 3D U-Net (K=9)", "3 seeds x MC=3 | 9 strict OOF folds\nNative NIfTI eval (140 + 160 scans)"),
        ("Physical-mm Habitats + LTV", "Core / Rim (5mm) / Bg (12mm)\nU_tot = U_mask + U_pred (45 draws)"),
    ]
    y0 = 2.52
    for title, desc in steps:
        bx = patches.FancyBboxPatch((0.36, y0 - 0.34), 2.53, 0.50, boxstyle="round,pad=0.03,rounding_size=0.06", facecolor="white", edgecolor="#93C5FD", linewidth=1.0)
        ax.add_patch(bx)
        ax.text(1.625, y0 + 0.03, title, color="#1D4ED8", fontsize=7.6, fontweight="bold", ha="center")
        ax.text(1.625, y0 - 0.18, desc, color="#334155", fontsize=6.4, ha="center", va="center")
        y0 -= 0.62

    # Arrow 1 -> 2
    ax.annotate("", xy=(3.40, 1.80), xytext=(3.10, 1.80), arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.0, color="#334155"))

    # Panel 2 (Middle): What Works Reliably (Green/Teal)
    p2 = patches.FancyBboxPatch((3.45, 0.35), 2.95, 2.88, boxstyle="round,pad=0.06,rounding_size=0.10", facecolor="#F0FDFA", edgecolor="#0D9488", linewidth=1.5)
    ax.add_patch(p2)
    ax.text(4.925, 3.04, "2. Supported Capabilities", color="#115E59", fontsize=9.2, fontweight="bold", ha="center")
    wins = [
        ("True Native-Grid Tier B FTV", "I-SPY2 Dice 0.616 (med 0.647)\nI-SPY1 Dice 0.575 (med 0.627)\n+0.538 / +0.478 vs PE threshold\nCanon-to-native bias < 0.004"),
        ("Noise Resilience (R10 Stress)", "8% Gaussian noise: S4 -0.001 vs\nmatched Z-score S2 -0.020 Dice\nExact 0.25x-10x common-gain inv."),
        ("Reference-Free Mask QC", "Flags native Dice < 0.50 failures:\nAUROC 0.909 (I-SPY2 disagr.)\nAUROC 0.871 (I-SPY1 entropy)\nLocal GPU: 1.34s native -> Stage-1"),
    ]
    y0 = 2.58
    for title, desc in wins:
        bx = patches.FancyBboxPatch((3.61, y0 - 0.56), 2.63, 0.72, boxstyle="round,pad=0.03,rounding_size=0.06", facecolor="white", edgecolor="#5EEAD4", linewidth=1.0)
        ax.add_patch(bx)
        ax.text(4.925, y0 + 0.04, title, color="#0F766E", fontsize=7.6, fontweight="bold", ha="center")
        ax.text(4.925, y0 - 0.26, desc, color="#1E293B", fontsize=6.4, ha="center", va="center")
        y0 -= 0.84

    # Arrow 2 -> 3
    ax.annotate("", xy=(6.75, 1.80), xytext=(6.45, 1.80), arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.0, color="#334155"))

    # Panel 3 (Right): Three Verified Barriers to Clinical Scan Omission (Amber/Red)
    p3 = patches.FancyBboxPatch((6.80, 0.35), 3.00, 2.88, boxstyle="round,pad=0.06,rounding_size=0.10", facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.5)
    ax.add_patch(p3)
    ax.text(8.30, 3.04, "3. Audited Barriers to Omission", color="#991B1B", fontsize=9.2, fontweight="bold", ha="center")
    barriers = [
        ("Barrier A: Inter-Phase Motion", "2-voxel spatial shift drops Dice\nby -0.162 (S4) & -0.164 (S2);\ndeformable registration required."),
        ("Barrier B: pCR Noninferiority", "Early vs Full Delta-AUROC CIs:\n[-0.075,+0.034] / [-0.039,+0.057]\nNI (-0.02) NOT MET; Clin-LR 0.751."),
        ("Barrier C: Conformal Shift & Cost", "SRC-VoI (P9b vs P9a) CI spans 0;\nI-SPY1 cov drops to 7.5% (83% upg)\nBreak-even c_ref* = 1.15 / 2.33 > 0.35"),
    ]
    y0 = 2.58
    for title, desc in barriers:
        bx = patches.FancyBboxPatch((6.96, y0 - 0.56), 2.68, 0.72, boxstyle="round,pad=0.03,rounding_size=0.06", facecolor="white", edgecolor="#FCA5A5", linewidth=1.0)
        ax.add_patch(bx)
        ax.text(8.30, y0 + 0.04, title, color="#B91C1C", fontsize=7.6, fontweight="bold", ha="center")
        ax.text(8.30, y0 - 0.26, desc, color="#1E293B", fontsize=6.4, ha="center", va="center")
        y0 -= 0.84

    # Footer
    ax.text(
        5.0, 0.14,
        "Retrospective Research Audit (N=1,102 I-SPY2/I-SPY1, Previously Viewed, Tier B Clinical FTV, 73/73 Tests Pass, 0.0e+00 Recompute Diff) — Not for Clinical Scan Omission",
        color="#475569", fontsize=6.8, ha="center", va="center", style="italic",
    )

    fig.savefig(BSPC_DIR / "graphical_abstract_bspc.pdf", dpi=300)
    fig.savefig(BSPC_DIR / "graphical_abstract_bspc.tiff", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(BSPC_DIR / "graphical_abstract_bspc.png", dpi=300)
    plt.close(fig)
    print("[BSPC] Graphical Abstract saved (3000x1200 px @ 300 dpi -> PDF, TIFF, PNG)", flush=True)


def sync_shared_assets() -> None:
    for fn in (
        "v4_1_metrics_macros.tex",
        "references_v4_1.bib",
        "fig1_v4_1_architecture.pdf",
        "fig1_v4_1_architecture.tex",
        "fig2_v4_1_native_seg_and_robustness.pdf",
        "fig3_v4_1_pcr_and_reliability.pdf",
        "fig4_v4_1_risk_utility_breakeven.pdf",
        "figS1_v4_1_failure_overlays.pdf",
    ):
        shutil.copy2(V41_DIR / fn, BSPC_DIR / fn)


def main() -> None:
    sync_shared_assets()
    build_highlights()
    build_graphical_abstract()


if __name__ == "__main__":
    main()
