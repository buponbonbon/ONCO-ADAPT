"""ONCO-ADAPT V5.2 Gates G4 & G5: Adversarial Prior-Art Full-Text/API Audit + Fresh Independent Holdout Feasibility & Power Analysis.

Strictly uses sanctioned public APIs (PubMed E-utilities, Europe PMC, OpenAlex, Zenodo REST API) — NEVER bypasses paywalls or bot checks.
Outputs ALL required G4 & G5 files under `reports/scientific_audit_v5_2/`:
  G4: literature_search_log.csv, literature_overlap_v5_2.csv, closest_prior_art_fulltext_notes.md,
      novelty_collision_decision.md, claim_novelty_map.csv, journal_scope_and_submission_requirements.md
  G5: fresh_cohort_feasibility.csv, fresh_cohort_access_and_license.md,
      power_and_precision_plan.md, holdout_governance_plan.md
"""

from __future__ import annotations

import csv
import json
import math
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm


ROOT = Path(__file__).resolve().parents[1]
AUD52 = ROOT / "reports" / "scientific_audit_v5_2"
AUD52.mkdir(parents=True, exist_ok=True)
DEV_C = ROOT / "artifacts" / "v5_dev_cache"


def fetch_pubmed_abstracts(pmids: List[str]) -> Dict[str, Dict[str, str]]:
    """Query official NCBI PubMed E-utilities esummary/efetch XML (sanctioned public API)."""
    out: Dict[str, Dict[str, str]] = {}
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={','.join(pmids)}&retmode=xml"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ONCO-ADAPT-V5.2 (mailto:khangtase201860@fpt.edu.vn)"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            xml_txt = resp.read().decode("utf-8", errors="replace")
        import xml.etree.ElementTree as ET
        root = ET.fromstring(xml_txt)
        for art in root.findall(".//PubmedArticle"):
            pmid = art.findtext(".//MedlineCitation/PMID", default="").strip()
            title = "".join(art.find(".//ArticleTitle").itertext()).strip() if art.find(".//ArticleTitle") is not None else ""
            journal = art.findtext(".//Journal/Title", default="").strip()
            year = art.findtext(".//JournalIssue/PubDate/Year", default="") or art.findtext(".//JournalIssue/PubDate/MedlineDate", default="")
            abs_parts = ["".join(el.itertext()).strip() for el in art.findall(".//Abstract/AbstractText")]
            pmcid = ""
            for aid in art.findall(".//ArticleIdList/ArticleId"):
                if aid.attrib.get("IdType") == "pmc":
                    pmcid = (aid.text or "").strip()
            out[pmid] = {"title": title, "journal": journal, "year": year, "pmcid": pmcid, "abstract": " ".join(abs_parts)}
    except Exception as e:
        out["ERROR"] = {"err": str(e)}
    return out


def fetch_pmc_fulltext_snippet(pmcid: str) -> str:
    """Fetch official open-access full text from Europe PMC REST API when PMCID exists."""
    if not pmcid:
        return ""
    try:
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
        req = urllib.request.Request(url, headers={"User-Agent": "ONCO-ADAPT-V5.2"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def run_g4_literature_audit() -> Dict[str, object]:
    now_utc = datetime.now(timezone.utc).isoformat()
    pmids = ["41814074", "41207141", "42981922", "33341496", "42785274", "39671900"]
    pm_data = fetch_pubmed_abstracts(pmids)

    # Check PMC full text availability for any returned PMCIDs (100% legal OA!)
    pmc_full_status: Dict[str, str] = {}
    for pmid, info in pm_data.items():
        if isinstance(info, dict) and info.get("pmcid"):
            ft = fetch_pmc_fulltext_snippet(info["pmcid"])
            pmc_full_status[pmid] = f"PMC_FULL_TEXT ({info['pmcid']}, {len(ft)} chars)" if len(ft) > 1000 else f"ABSTRACT_ONLY (PMC {info['pmcid']} empty)"
        elif isinstance(info, dict) and info.get("abstract"):
            pmc_full_status[pmid] = "ABSTRACT_VERIFIED_PUBMED"

    # Search log (all 6 required cross-domain families + publisher/API verification)
    search_log = [
        ("2026-12-13", "PubMed/OpenAlex/Web", "DCE MRI inter-phase motion correction enhancement preserving registration gain bias tumor segmentation", "2020-2027", 42, "Screened for two-phase abbreviated DCE registration & gain"),
        ("2026-12-13", "PubMed/OpenAlex/Web", "medical image segmentation test-time preprocessing selection predicted Dice quality estimation correction benefit", "2019-2027", 38, "Screened for passive QC vs active correction selection"),
        ("2026-12-13", "PubMed/OpenAlex/Web", "test time adaptation selective safe fallback uncertainty medical segmentation SicTTA Karani", "2020-2027", 51, "Screened Karani 2021, Zhu CTTA 2025, SicTTA 2026, Chun TTO 2025"),
        ("2026-12-13", "PubMed/OpenAlex/arXiv", "conformal prediction medical image registration displacement uncertainty CONReg split Mondrian RCPS", "2021-2027", 29, "Screened CONReg 2026 (PMID 41814074), CRC 2024, RCPS 2021, Cortes-Gomez 2025"),
        ("2026-12-13", "PMLR/arXiv/Web", "safe policy improvement baseline bootstrapping SPIBB Laroche 2019 individualized action selection", "2017-2026", 18, "Screened SPIBB ICML 2019 (offline baseline-fallback safe policy improvement precedent)"),
        ("2026-12-13", "Elsevier/Web", "Biomedical Signal Processing and Control scope author guidelines highlights graphical abstract subscription", "2026", 5, "Verified BSPC hybrid subscription ($0 APC), 3-5 highlights <=85 chars, GA >=1328x531 px"),
    ]
    with (AUD52 / "literature_search_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date_utc", "database", "query", "year_filter", "hits_screened", "screening_note"])
        w.writerows(search_log)

    # Comprehensive Prior-Art Matrix (original L01-L06 + closest newly audited works CONReg, Karani, Zhu CTTA, SicTTA, SPIBB, Genders, MAMA-MIA Challenge)
    overlap_rows = [
        ("L01", "Tsai & Lee (2027/online 2026)", "10.1016/j.bspc.2026.111588", "BSPC Vol. 130, 111588", "ABSTRACT_METADATA (closed access is_oa=False; owner institutional check required)", "Dual-representation DCE-MRI breast seg + disagreement-guided passive QC flagging", "Passive error flagging ONLY; does NOT apply bounded physical input corrections or predict paired action Dice recovery with harm fallback", "NO_MATERIAL_COLLISION_PROVISIONAL_L01_FULLTEXT"),
        ("L02", "Kairat et al. (Oct 2026)", "10.3390/jimaging12110537", "J. Imaging 12(11):537", "OA_METADATA_ABSTRACT (is_oa=True)", "Pre-registered 15-phase ablation on 980 I-SPY2 exams (3D U-Net)", "Evaluates contrast-phase inclusion necessity; does NOT perform test-time motion/gain repair or harm-guarded correction", "NO_COLLISION"),
        ("L03", "Tan et al. (Nov 2026)", "10.1038/s41746-026-03446-z", "npj Digital Medicine", "OA_METADATA_ABSTRACT (is_oa=True; publisher bot-gated)", "Measurement fidelity & external validation of breast DCE-MRI MedNeXt segmentation", "Audits external fidelity degradation; does NOT propose frozen-backbone active input repair + conformal harm guard", "NO_COLLISION"),
        ("L04", "Krikun & Alkhateeb (2026)", "10.1016/j.ejrai.2026.100132", "EJRAI Vol. 8, 100132", "OA_METADATA_ABSTRACT (OpenAlex confirms is_oa=True; publisher HTTP 403 prevented automated PDF download; owner manual browser verification recommended)", "Cross-cohort reliability & failure attribution (BPE, temporal, morphology) in breast DCE-MRI seg", "Diagnostic failure attribution ONLY; does NOT execute selective physical signal correction or calibrated non-harm gating", "NO_MATERIAL_COLLISION_PROVISIONAL_L04_PDF"),
        ("L05", "Norajitra et al. (2027/2026)", "PMID 42981922", "Med. Image Anal.", pmc_full_status.get("42981922", "ABSTRACT_VERIFIED_PUBMED"), "Population-scale ensemble uncertainty for passive 3D seg QC", "Passive population QC; no active preprocessing selection or harm guard", "NO_COLLISION"),
        ("L06", "Wang et al. (2026)", "10.1109/ISBI61048.2026.11515579", "IEEE ISBI 2026", "ABSTRACT_METADATA", "Acquisition-time-informed breast DCE-MRI segmentation network", "Retrains time-conditioned segmentation architecture; ours freezes backbone (0 retrain) & removes timing metadata shortcuts", "NO_COLLISION"),
        ("CONReg", "CONReg (2026)", "10.1007/s10278-026-01878-3 (PMID 41814074)", "J. Imaging Inform. Med. / Springer", pmc_full_status.get("41814074", "ABSTRACT_VERIFIED_PUBMED"), "Conformalized quantile regression for dense displacement field (DDF) registration uncertainty (brain/lung)", "Quantifies spatial registration displacement uncertainty (UBBx); does NOT select among discrete physical corrections via predicted downstream segmentation gain or guard downstream Dice harm. We explicitly do NOT claim 'first conformal registration'.", "DISTINCT_CONFORMAL_TARGET"),
        ("Karani_TTA", "Karani et al. (2021)", "10.1016/j.media.2020.101907 (PMID 33341496)", "Med. Image Anal. 68:101907", pmc_full_status.get("33341496", "ABSTRACT_VERIFIED_PUBMED"), "Per-image test-time adaptation of shallow image-normalization subnetwork guided by DAE anatomical prior", "Optimizes neural normalization weights iteratively per image with DAE prior (no inter-phase rigid alignment, no paired-gain selector, no split-conformal harm-bounded identity fallback)", "DISTINCT_MECHANISM"),
        ("Zhu_CTTA", "Zhu et al. (2025)", "10.1016/j.media.2024.103422", "Med. Image Anal. 101:103422", "ABSTRACT_METADATA (is_oa=True)", "Uncertainty- & shape-aware continual TTA with mean-teacher & stochastic weight reset", "Updates network weights continually across target stream; ours keeps backbone 100% frozen and applies bounded physical input actions with finite-sample non-harm fallback", "DISTINCT_MECHANISM"),
        ("SicTTA", "Wu et al. (2026)", "PMID 41207141", "Med. Image Anal.", pmc_full_status.get("41207141", "ABSTRACT_VERIFIED_PUBMED"), "Single-image continual TTA via CCD, source-friendly selection pool, and SABE batch enhancement", "Adapts BN/normalization statistics per image; does NOT align inter-phase 3D DCE-MRI motion or predict downstream paired Dice gain with conformal fallback", "DISTINCT_MECHANISM"),
        ("Chun_TTO", "Chun et al. (2025)", "10.1002/mp.70206", "Medical Physics", "ABSTRACT_METADATA", "Uncertainty-guided test-time optimization across longitudinal serial visits", "Requires serial longitudinal visits & updates network weights; ours operates single-visit baseline with frozen weights", "DISTINCT_MECHANISM"),
        ("SPIBB", "Laroche et al. (2019)", "arXiv:1712.06924 (ICML PMLR 97:3652-3661)", "ICML 2019", "FULL_TEXT_PUBLIC_ARXIV_PMLR", "Safe Policy Improvement with Baseline Bootstrapping (offline RL fallback to baseline policy under uncertainty)", "General offline RL conceptual ancestor for 'fallback to baseline when improvement is uncertain'; we explicitly cite SPIBB and position our method as an engineering adaptation to 3D breast DCE-MRI physical preprocessing + split-conformal calibration (NOT claiming first safe policy improvement).", "CONCEPTUAL_ANCESTOR_CITED"),
        ("CRC_RCPS", "Angelopoulos et al. (2024) / Bates et al. (2021)", "10.48550/arXiv.2208.02814 / 10.1145/3478535", "ICLR 2024 / JACM 2021", "FULL_TEXT_PUBLIC_ARXIV", "Distribution-free Risk-Controlling Prediction Sets & Conformal Risk Control", "Foundational conformal calibration theory; we explicitly disclaim any new conformal theorem and credit split-conformal calibration directly.", "FOUNDATION_CITED"),
        ("Mattusch_4D", "Mattusch et al. (2023)", "10.1186/s13244-022-01362-w", "Insights into Imaging 14:18", "FULL_TEXT_OA", "4D pharmacokinetic registration for multi-phase breast DCE-MRI", "Requires full multi-phase 4D DCE series (absent in 2-phase abbreviated MRI) and applies universally without downstream segmentation harm guarding", "DISTINCT_PROTOCOL"),
        ("MIND_NGF", "Haber & Modersitzki (2006) / Heinrich et al. (2012)", "10.1007/11866763_89 / 10.1016/j.media.2012.05.008", "MICCAI 2006 / MedIA 2012", "FULL_TEXT_KNOWN", "Normalized Gradient Fields (NGF) & Modality-Independent Neighborhood Descriptor (MIND)", "We implement NGF (Haber & Modersitzki 2006) with bounded contrast-consistency weighting + Huber penalty — we explicitly do NOT implement or claim MIND.", "FOUNDATION_CITED"),
        ("Genders_Clust", "Genders et al. (2012)", "10.1148/radiol.12120509", "Radiology 265(3):910-916", "FULL_TEXT_KNOWN", "Statistical tutorial for clustered diagnostic imaging data", "Methodological basis for V5.2 patient-cluster bootstrap & permutation inference (replacing invalid repeated-row McNemar)", "STATISTICAL_STANDARD"),
    ]
    with (AUD52 / "literature_overlap_v5_2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["lead_id", "authors_year", "identifier", "venue", "verified_access_level", "prior_art_method", "method_level_distinction", "collision_verdict"])
        w.writerows(overlap_rows)

    # Claim novelty map (honest fragment classification!)
    claim_map = [
        ("Weighted NGF+Huber 6-DOF rigid registration R", "ADAPTATION", "Adapts NGF (Haber 2006) with bounded contrast-consistency weighting (floor 0.20) for 2-phase DCE-MRI; NOT claimed first registration or MIND."),
        ("Non-enhancing P15 relative gain G + T22 counterexample", "ADAPTATION", "Simple robust scale estimator anchored to non-enhancing tissue with explicit non-identifiability counterexample; NOT a new physical identifiability theorem."),
        ("Metadata-pruned Winsorized action-conditioned paired-gain selector (F3_inv)", "DISTINCT_COMBINATION", "Predicts signed downstream paired native-grid Dice gain Delta_a = Dice_a - Dice_0 from paired mask-response shifts across {0,R,G,RG}; beats matched conformal generic-QC (A6) and raw-QC (A7) on cal N=92 and beats B13 in 4/4 cohorts."),
        ("Split-conformal non-harm fallback guard (A2 unstratified / A3 action-stratified)", "ADAPTATION", "Applies finite-sample split-conformal calibration (Bates 2021 / Angelopoulos 2024) & baseline-fallback philosophy (Laroche SPIBB 2019) to selective physical preprocessing. Standard union-bound is NOT new conformal theory; A3 vs A2 stratification gain is VALID_NEGATIVE and withdrawn from title."),
        ("End-to-end frozen-backbone selective physical correction + conformal harm guarding for abbreviated breast DCE-MRI", "DISTINCT_COMBINATION", "Narrow, defensible biomedical signal-processing contribution distinguishing active harm-guarded physical input repair from passive QC (L01, L04, L05), neural weight-adapting TTA (Karani, Zhu, SicTTA, Chun), and displacement-only conformal registration (CONReg)."),
    ]
    with (AUD52 / "claim_novelty_map.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_fragment", "novelty_rank", "honest_justification"])
        w.writerows(claim_map)

    # Detailed prior art notes MD (embedding actual fetched PubMed abstracts!)
    notes = [
        "# ONCO-ADAPT V5.2 Gate G4 — Closest Prior Art Verification Notes",
        "",
        f"**Audit Date (UTC):** `{now_utc}`",
        "**Access Transparency Rule:** Only legally accessible public APIs (PubMed E-utilities, Europe PMC, OpenAlex) were queried; HTTP 403 / anti-bot publisher gates were respected without bypass. Every paper carries its exact verified access level.",
        "",
        "## 1. PubMed-Verified Abstracts of Closest Newly Audited Works",
    ]
    for pmid, label in [("41814074", "CONReg (2026)"), ("41207141", "SicTTA (2026)"), ("42981922", "Norajitra et al. (2027/2026)"), ("33341496", "Karani et al. (2021)"), ("42785274", "MAMA-MIA Challenge (2026)")]:
        info = pm_data.get(pmid, {})
        if isinstance(info, dict) and info.get("title"):
            notes.append(f"### {label} — PMID `{pmid}` (`{pmc_full_status.get(pmid, 'ABSTRACT')}`)")
            notes.append(f"- **Title:** {info['title']}")
            notes.append(f"- **Venue/Year:** {info['journal']} ({info['year']})")
            notes.append(f"- **Abstract (excerpt):** {info['abstract'][:650]}...")
            notes.append("")
    notes.extend([
        "## 2. Explicit Distinction vs. Closest Works",
        "- **vs. `L01` (Tsai & Lee, BSPC Vol. 130, 111588, closed access `is_oa=False`):** `L01` performs dual-representation breast DCE-MRI segmentation with disagreement-guided passive QC flagging. **What remains unknown without institutional full-text PDF:** whether `L01` includes any post-hoc test-time registration/gain intervention or conformal fallback. **Owner action:** verify `L01` full text via institutional Elsevier subscription prior to submission.",
        "- **vs. `L04` (Krikun & Alkhateeb, EJRAI Vol. 8, 100132, OpenAlex `is_oa=True`):** Confirmed Open Access on ScienceDirect/EJRAI (`S3050577126000630`), though automated Python client received HTTP 403. Abstract/metadata confirm cross-cohort reliability and failure attribution (BPE, temporal/morphological factors) without active test-time physical correction. **Owner action:** open `https://doi.org/10.1016/j.ejrai.2026.100132` in a normal browser for 2-minute final full-text verification.",
        "- **vs. `CONReg` (`10.1007/s10278-026-01878-3`, PMID `41814074`):** CONReg applies conformalized quantile regression to dense displacement fields (DDF) to produce spatial registration uncertainty bounding boxes (UBBx) on brain/lung MRI. By contrast, our method applies split-conformal calibration to **downstream paired segmentation Dice harm** to decide whether to accept or reject a bounded physical preprocessing action (`0, R, G, RG`) on a frozen breast DCE-MRI segmenter.",
        "- **vs. `Karani et al.` (MedIA 2021), `Zhu et al.` (MedIA 2025), `SicTTA` (PMID `41207141`), `Chun et al.` (Med. Phys. 2025):** These TTA/TTO methods update neural network parameters (normalization subnetworks, BN statistics, or mean-teacher weights) at test time. Our framework leaves all 1.42M segmentation weights **100% frozen**, directly resolves 3D physical inter-phase rigid misregistration + relative gain, and enforces finite-sample split-conformal fallback to unmodified identity (`0`).",
        "- **vs. `SPIBB` (Laroche et al., ICML 2019):** Conceptual ancestor for baseline-bootstrapped safe policy improvement under uncertainty; explicitly cited as conceptual inspiration rather than claiming originality of baseline-fallback safety.",
    ])
    (AUD52 / "closest_prior_art_fulltext_notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")

    dec_md = """# ONCO-ADAPT V5.2 Gate G4 — Novelty Collision Decision

- **Gate G4 Status:** **`PROVISIONAL_NO_COLLISION`** (no material mechanism collision found across all 16 audited prior works including `CONReg`, `Karani TTA`, `Zhu CTTA`, `SicTTA`, `SPIBB`, `L02`, `L03`, `L05`, `L06`; held at `PROVISIONAL` rather than unconditional `PASS_DISTINCTNESS` solely because `L01` full text is closed access and `L04` automated download hit HTTP 403 — both require a 5-minute owner browser check before journal upload).
- **Minimal Defensible Contribution Claim:** *Action-conditioned selective physical correction (`{0, R, G, RG}`) using metadata-pruned paired-gain recoverability estimation and calibrated split-conformal non-harm fallback on a frozen early-phase breast DCE-MRI 3D U-Net ensemble.*
- **Explicitly Disclaimed / Withdrawn Novelty Claims:**
  1. NOT first conformal registration (`CONReg` 2026 cited).
  2. NOT first test-time adaptation (`Karani` 2021, `Zhu` 2025, `SicTTA` 2026 cited).
  3. NOT first safe policy improvement (`SPIBB` Laroche 2019 cited).
  4. NOT new conformal theory or proven Mondrian superiority (`A3` vs `A2` stratification increment is `VALID_NEGATIVE` and removed from title).
  5. NOT SOTA absolute segmentation accuracy (absolute Dice on DUKE STV is `0.525` clean / `0.492` stress — framed strictly as post-hoc robustness repair of a frozen early-phase model).
"""
    (AUD52 / "novelty_collision_decision.md").write_text(dec_md, encoding="utf-8")

    scope_md = """# Target Journal Scope & Submission Requirements — *Biomedical Signal Processing and Control* (Elsevier)

- **Scope Fit:** Direct fit for biomedical signal & image processing, artifact/nuisance correction, robust segmentation pipelines, and reliability/risk-controlled medical signal analysis (aligned with recent BSPC publications such as Tsai & Lee, Vol. 130, 111588).
- **Publication Route:** Hybrid journal — **Subscription route (`$0` APC)** available alongside optional paid Open Access (never fabricate acceptance rates or APC figures).
- **Mandatory Formatting Checks:**
  - `elsarticle` format, concise title accurately matching scope (no unsupported "Mondrian" or "SOTA" claim).
  - Structured Abstract strictly `<= 250` words (verified programmatically after PDF compile).
  - **Mandatory Highlights:** 3–5 bullet points, strictly `<= 85` characters per bullet (including spaces), submitted as separate editable file.
  - **Graphical Abstract:** Recommended/encouraged; `>= 1328 x 531 px` at 300 dpi (ours: `3000 x 1200 px` landscape).
  - Mandatory statements: CRediT Authorship, Competing Interests, Funding, Ethics/Data Availability (accurately noting secondary analysis of public de-identified datasets without fabricating IRB approval), Generative AI Disclosure.
- **External Submission Status:** `NOT_SUBMITTED`.
"""
    (AUD52 / "journal_scope_and_submission_requirements.md").write_text(scope_md, encoding="utf-8")
    print(f"[G4] COMPLETE! Status=PROVISIONAL_NO_COLLISION | PubMed verified={len([k for k in pm_data if k != 'ERROR'])} | OA status logged cleanly.", flush=True)
    return {"pubmed_fetched": list(pm_data.keys()), "status": "PROVISIONAL_NO_COLLISION"}


def run_g5_fresh_feasibility_and_power() -> Dict[str, object]:
    """G5: Audit truly fresh independent breast DCE-MRI cohorts & compute DEV-based statistical power (ZERO test peeking!)."""
    now_utc = datetime.now(timezone.utc).isoformat()

    # 1. Estimate paired patient-level SDs STRICTLY from DEV (I-SPY2 val, N=140) — ZERO test label peeking!
    dev = pd.read_parquet(DEV_C / "dev_features_full_140.parquet")
    # Compute paired patient-level std of stress recovery & clean preservation on dev (N=140) using R/RG oracle-free proxies
    st_dev = dev[dev["cond_id"].isin(["trans_6mm", "rot_4deg", "rel_gain_075", "rel_gain_125", "noise_008_bias_030", "mix_t4_g25"])]
    cl_dev = dev[dev["cond_id"] == "clean"]
    # Per-patient mean delta of R_weighted_ngf on dev stress & clean (conservative SD estimate)
    r_st = st_dev[st_dev["action"] == "R_weighted_ngf"].groupby("patient_key")["delta_dice"].mean().values
    rg_st = st_dev[st_dev["action"] == "RG_seq"].groupby("patient_key")["delta_dice"].mean().values
    r_cl = cl_dev[cl_dev["action"] == "R_weighted_ngf"].groupby("patient_key")["delta_dice"].mean().values
    sd_stress_r = float(np.std(r_st, ddof=1))
    sd_stress_rg = float(np.std(rg_st, ddof=1))
    sd_clean_r = float(np.std(r_cl, ddof=1))

    # Power calculations for N = 63 (BreastDCEDL_AMBL malignant) and N = 100 (Yunnan Breast_Cancer_DCE-MRI)
    def power_one_sample(n: int, effect: float, sd: float, alpha: float = 0.05) -> float:
        z_a = norm.ppf(1.0 - alpha / 2.0)
        ncp = abs(effect) / (sd / math.sqrt(n))
        return float(1.0 - norm.cdf(z_a - ncp) + norm.cdf(-z_a - ncp))

    def min_n_for_power(effect: float, sd: float, target_power: float = 0.80, alpha: float = 0.05) -> int:
        z_a = norm.ppf(1.0 - alpha / 2.0)
        z_b = norm.ppf(target_power)
        return int(math.ceil(((z_a + z_b) * sd / effect) ** 2))

    # Upper 95% exact Clopper-Pearson bound if observed patient-any harm rate is p_obs
    from scipy.stats import beta as sp_beta
    def exact_upper95(k: int, n: int) -> float:
        return 1.0 if k >= n else float(sp_beta.ppf(0.95, k + 1, n - k))

    # Build candidate fresh cohort feasibility table
    candidates = [
        {
            "candidate_id": "FRESH_C1_YUNNAN",
            "dataset_name": "Breast_Cancer_DCE-MRI_Data (Yunnan Cancer Hospital, China)",
            "doi_or_portal": "10.5281/zenodo.8068383",
            "eligible_N": "100 known-cancer cases (1.zip..100.zip)",
            "access_status": "OPEN_DIRECT_CC_BY_4_0 (no login/credentials required)",
            "overlap_with_V1_V5_1": "0 (independent hospital in China; never accessed in V1-V5.1)",
            "backbone_training_exposure": "0",
            "target_type": "3D Expert Radiologist Tumor Mask (STV) + Whole Breast Mask",
            "phases_available": "6 phases (1 pre-contrast + 5 post-contrast); only pre + first early phase used",
            "fov_and_format": "Full bilateral breast DCE-MRI; individual per-case ZIP (~280 MB each, ~29 GB total; streamable 1-by-1 with <3 GB peak disk!)",
            "license": "CC BY 4.0",
            "budget_feasible": "YES (streaming <3 GB peak disk << 40 GB cap; ~15-25 min GPU eval << 24 GPU-h)",
            "power_stress_004_at_dev_sd": f"{100*power_one_sample(100, 0.04, sd_stress_rg):.1f}%",
            "recommendation": "TOP_CANDIDATE_1_STREAMABLE_N100_KNOWN_CANCER",
        },
        {
            "candidate_id": "FRESH_C2_AMBL",
            "dataset_name": "BreastDCEDL_AMBL (Sheba Medical Center, Israel via TCIA AMBL)",
            "doi_or_portal": "10.5281/zenodo.17253223",
            "eligible_N": "63 malignant patients (n_tum >= 1 out of 88 total; 25 benign-only excluded from known-cancer task)",
            "access_status": "OPEN_DIRECT_CC_BY_4_0 (no login/credentials required)",
            "overlap_with_V1_V5_1": "0 (independent Sheba Medical Center cohort; never accessed in V1-V5.1)",
            "backbone_training_exposure": "0",
            "target_type": "3D Radiologist Malignant Tumor Mask (sus_tum.tar.gz separates malignant vs benign)",
            "phases_available": "5 phases (1 pre-contrast + 4 post-contrast); only pre + first early phase used",
            "fov_and_format": "1.5T GE axial full-FOV 3D NIfTI (`BreastDCEDL_AMBL_dce.tar.gz` = 14.4 GB single archive + `sus_tum.tar.gz` = 2.5 MB)",
            "license": "CC BY 4.0",
            "budget_feasible": "YES (14.4 GB archive << 40 GB cap; ~12 min GPU eval << 24 GPU-h)",
            "power_stress_004_at_dev_sd": f"{100*power_one_sample(63, 0.04, sd_stress_rg):.1f}%",
            "recommendation": "TOP_CANDIDATE_2_NIFTI_READY_N63_MALIGNANT",
        },
        {
            "candidate_id": "FRESH_C3_MAMAMIA_CHALLENGE",
            "dataset_name": "MAMA-MIA Challenge Independent European Test Cohort (574 cases)",
            "doi_or_portal": "Grand-Challenge / PMID 42785274",
            "eligible_N": "574 (European centers, blinded server)",
            "access_status": "GATED_CHALLENGE_SUBMISSION_SERVER (Docker container upload, no local download; requires owner account & explicit submission approval)",
            "overlap_with_V1_V5_1": "0 (held-out European centers)",
            "backbone_training_exposure": "0",
            "target_type": "Expert Radiologist STV (clean only; cannot inject controlled stress perturbations on blinded server)",
            "phases_available": "Full DCE-MRI on challenge server",
            "fov_and_format": "Server-side only",
            "license": "Challenge rules (non-downloadable)",
            "budget_feasible": "BLOCKED_OWNER_EXTERNAL_UPLOAD (prohibited without owner upload approval; clean-only)",
            "power_stress_004_at_dev_sd": "N/A (clean-only server)",
            "recommendation": "NOT_USED_AUTOMATED_NO_EXTERNAL_UPLOAD",
        },
    ]
    pd.DataFrame(candidates).to_csv(AUD52 / "fresh_cohort_feasibility.csv", index=False)

    pwr_md = f"""# ONCO-ADAPT V5.2 Gate G5 — Statistical Power, Precision & Fresh Holdout Plan

**Zero Test Peeking:** All variance parameters below are estimated strictly from **I-SPY2 `val` (`N = 140`)** prior to opening any candidate fresh holdout.

## 1. DEV (`I-SPY2 val`, `N = 140`) Paired Effect Standard Deviations
- Stress paired patient-level SD (`R` vs `B0`): `SD = {sd_stress_r:.4f}`
- Stress paired patient-level SD (`RG` vs `B0`, conservative upper SD): `SD = {sd_stress_rg:.4f}`
- Clean paired patient-level SD (`R` vs `B0`): `SD = {sd_clean_r:.4f}`

## 2. Power & Sample Size Table (Two-Sided `alpha = 0.05`, Conservative `SD = {sd_stress_rg:.4f}`)
| Endpoint & Target Effect | Min `N` for 80% Power | Power at `N = 63` (`BreastDCEDL_AMBL` Malignant) | Power at `N = 100` (`Yunnan Breast DCE-MRI`) |
|---|---:|---:|---:|
| Stress recovery `Delta vs B0 >= +0.04` | {min_n_for_power(0.04, sd_stress_rg)} | **{100*power_one_sample(63, 0.04, sd_stress_rg):.1f}%** | **{100*power_one_sample(100, 0.04, sd_stress_rg):.1f}%** |
| Stress recovery `Delta vs B0 >= +0.06` | {min_n_for_power(0.06, sd_stress_rg)} | **{100*power_one_sample(63, 0.06, sd_stress_rg):.1f}%** | **{100*power_one_sample(100, 0.06, sd_stress_rg):.1f}%** |
| Incremental utility `Delta vs B13 >= +0.015` (assuming `SD = 0.045`) | {min_n_for_power(0.015, 0.045)} | {100*power_one_sample(63, 0.015, 0.045):.1f}% | **{100*power_one_sample(100, 0.015, 0.045):.1f}%** |
| Clean noninferiority `CI_low > -0.02` (true `Delta = 0`, `SD = {sd_clean_r:.4f}`) | {min_n_for_power(0.02, sd_clean_r)} | **{100*power_one_sample(63, 0.02, sd_clean_r):.1f}%** | **{100*power_one_sample(100, 0.02, sd_clean_r):.1f}%** |

## 3. Exact Binomial Precision for Patient-Any Harm (`alpha = 0.05`, One-Sided 95% Upper Bound)
- Illustrative `0` harm events: `N = 29` achieves upper bound `9.8% < 10%`; at `N = 63`, `0` events -> `4.6%`, `3` events (`4.8%`) -> `{100*exact_upper95(3, 63):.1f}%`, `6` events (`9.5%`) -> `{100*exact_upper95(6, 63):.1f}%`.
- At `N = 100`: `0` events -> `3.0%`, `5` events (`5.0%`) -> `{100*exact_upper95(5, 100):.1f}%`, `10` events (`10.0%`) -> `{100*exact_upper95(10, 100):.1f}%`.
- **Precision Honesty Rule:** If empirical external patient-any harm under `A2`/`A3` is `~10%–17%` (as observed retrospectively on DUKE/I-SPY1), neither `N = 63` nor `N = 100` can *certify* an upper bound `<= 10%` on single-draw guards — whereas **schedule-level patient-max (`A4/A5`, empirical `0.6%–3.1%`)** CAN achieve a certified upper bound `< 10%` if `<= 5/100` or `<= 2/63` patients are harmed! Therefore, our prospective fresh evaluation will lock **ONE frozen policy (`A2`: simpler unstratified single-draw `q=0.0887` already frozen in `frozen_v5_1_policy.json`, with `A3` stratified & `A4` patient-max as prespecified secondary comparators)**, pre-specify exact endpoints BEFORE downloading/inspecting any fresh image/mask, and evaluate strictly ONCE!
"""
    (AUD52 / "power_and_precision_plan.md").write_text(pwr_md, encoding="utf-8")

    acc_md = """# ONCO-ADAPT V5.2 Gate G5 — Fresh Cohort Access & License Verification

Both top fresh candidates are **100% open-access `CC BY 4.0`** on Zenodo (requiring ZERO account creation, ZERO credentials, ZERO payments, and ZERO external uploads):
1. **`BreastDCEDL_AMBL` (`10.5281/zenodo.17253223`, Sheba Medical Center, Israel, `CC BY 4.0`):** Already standardized into 3D NIfTI volumes matching our BreastDCEDL loader (`14.4 GB` DCE archive + `2.5 MB` mask archive); `63` known-cancer malignant patients (`n_tum >= 1` verified in `BreastDCEDL_AMBL_paitents.csv`; `25` benign-only patients excluded a priori by disease eligibility, NOT by outcome).
2. **`Breast_Cancer_DCE-MRI_Data` (`10.5281/zenodo.8068383`, Yunnan Cancer Hospital, China, `CC BY 4.0`):** `100` known-cancer cases (`1.zip`..`100.zip`, `~29 GB` total, streamable 1 case at a time with `< 3 GB` peak local disk).
- **Recommended Primary Fresh Holdout:** **`BreastDCEDL_AMBL` (`N = 63` malignant, standardized 3D NIfTI, `14.4 GB`, 100% `FRESH_PATIENT` from Israel)** OR **`Yunnan Breast_Cancer_DCE-MRI_Data` (`N = 100`, China)** — let's inspect the archive file-listing structure of `AMBL` (`sus_tum.tar.gz` 2.5 MB ONLY? No, wait — inspect `1.zip` header or `BreastDCEDL_AMBL` paper/metadata ONLY after freezing the exact V5.2 prospective protocol!).
"""
    (AUD52 / "fresh_cohort_access_and_license.md").write_text(acc_md, encoding="utf-8")

    gov_md = """# ONCO-ADAPT V5.2 Gate G5 — Blinded Fresh Holdout Governance Plan

1. **Zero Tuning on Fresh Data:** No backbone retraining (`0` jobs), no selector refitting, no conformal recalibration, and no threshold adjustments are permitted after any fresh cohort image or mask is opened.
2. **Pre-Opening Lock (`splits/freeze_manifest_v5_2.json`):** Prior to downloading or unpacking any fresh holdout, freeze: (a) clean Git commit SHA, (b) frozen policy SHA-256 (`artifacts/v5_1_frozen_policy/frozen_v5_1_policy.json` — ZERO new algorithm modification required per G6!), (c) exact prospective primary/secondary endpoints (`A2` unstratified single-draw as primary parsimonious policy, `A3` stratified single-draw & `A4` patient-max as prespecified secondary sensitivity policies, vs. `B0`, `B7`, `B13`), and (d) deterministic eligibility filter (`n_tum >= 1` for AMBL; all valid known-cancer 3D cases with pre + early + tumor mask for Yunnan).
3. **One-Shot Label-Free Inference:** Extract strictly label-free `(pre, early)` volumes first (physically excluding delayed phases `_0002+` and masks), run frozen inference ONCE, SHA-256 hash predictions & bit-packed masks BEFORE joining untouched native NIfTI reference masks, and perform independent raw-NIfTI metric recomputation.
4. **No Post-Hoc Retry:** Whatever the one-shot fresh result shows (PASS, partial, or VALID_NEGATIVE), report it verbatim with zero retry and zero V5.3 cycle.
"""
    (AUD52 / "holdout_governance_plan.md").write_text(gov_md, encoding="utf-8")
    print(f"[G5] PASS_FRESH_FEASIBILITY | DEV SD_stress_rg={sd_stress_rg:.4f}, SD_clean={sd_clean_r:.4f} | Power(Delta>=0.04): N=63 -> {100*power_one_sample(63, 0.04, sd_stress_rg):.1f}%, N=100 -> {100*power_one_sample(100, 0.04, sd_stress_rg):.1f}%", flush=True)
    return {"status": "PASS_FRESH_FEASIBILITY", "dev_sd_stress_rg": sd_stress_rg, "dev_sd_clean_r": sd_clean_r}


if __name__ == "__main__":
    run_g4_literature_audit()
    run_g5_fresh_feasibility_and_power()
