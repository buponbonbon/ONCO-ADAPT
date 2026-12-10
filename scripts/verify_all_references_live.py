"""Fetch authoritative CrossRef / DataCite metadata for ALL 39 candidate references
and live-verify every single DOI via CrossRef/DataCite + doi.org Handle API!
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path


ALL_DOIS = [
    # Core Breast Oncology & Multi-Trial Multimodal DCE-MRI
    ("cortazar2014pathological", "10.1016/S0140-6736(13)62422-8"),
    ("hylton2012locally", "10.1148/radiol.12110748"),
    ("tofts1999estimating", "10.1002/(SICI)1522-2586(199909)10:3<223::AID-JMRI2>3.0.CO;2-S"),
    ("braman2017peritumoral", "10.1186/s13058-017-0846-1"),
    ("li2020ispy2multifeature", "10.1038/s41523-020-00203-7"),
    ("onishi2021bpe", "10.1148/radiol.2021203645"),
    ("shi2023habitat", "10.1148/radiol.222830"),
    ("xu2025habitat", "10.1186/s40644-025-00929-2"),
    ("nishizawa2025attention", "10.1186/s12967-025-06617-w"),
    ("fridman2026breastdcedl", "10.1038/s41597-026-06589-6"),
    ("cruz2026longitudinal", "10.48550/arXiv.2608.09991"),
    ("ding2025clarity", "10.48550/arXiv.2512.08029"),
    ("sun2026manas", "10.1016/j.ejrad.2026.113214"),
    ("triad2026mia", "10.1016/j.media.2026.103992"),
    # Abbreviated Breast MRI
    ("kuhl2014abbreviated", "10.1200/JCO.2013.52.5386"),
    ("comstock2020abbreviated", "10.1001/jama.2020.0572"),
    ("chen2026abbreviated", "10.21037/qims-2025-2066"),
    # Continuous-Time Neural ODE/SDE & Irregular Longitudinal Time Series
    ("rubanova2019latentode", "10.48550/arXiv.1907.03907"),
    ("debrouwer2019gruode", "10.48550/arXiv.1905.12374"),
    ("kidger2020neuralcde", "10.48550/arXiv.2005.08926"),
    ("kidger2021neuralsde", "10.48550/arXiv.2102.03657"),
    # Sequential Stopping, Active Acquisition & Conformal Risk Control
    ("lan1983discrete", "10.1093/biomet/70.3.659"),
    ("tibshirani2019conformal", "10.48550/arXiv.1904.06019"),
    ("bates2021rcps", "10.1145/3478535"),
    ("angelopoulos2024conformal", "10.48550/arXiv.2208.02814"),
    ("rahbar2026afasurvey", "10.24963/ijcai.2026/860"),
    ("bingham2026clinicalafa", "10.64898/2026.08.30.26361745"),
    ("li2026coins", "10.48550/arXiv.2609.07112"),
    ("wu2026safetostop", "10.48550/arXiv.2609.09678"),
    # Calibration, Selective Prediction, Dataset Shift & Clinical AI Standards
    ("saito2015pr", "10.1371/journal.pone.0118432"),
    ("guo2017calibration", "10.48550/arXiv.1706.04599"),
    ("geifman2017selective", "10.48550/arXiv.1705.08500"),
    ("vancalster2019calibration", "10.1186/s12916-019-1466-7"),
    ("wolff2019probast", "10.7326/M18-1376"),
    ("riley2021samplesize", "10.1002/sim.9025"),
    ("collins2024tripodai", "10.1136/bmj-2023-078378"),
    ("tejani2024claim", "10.1148/ryai.240300"),
    ("silva2025shift", "10.1016/j.jbi.2025.104902"),
    # Public Imaging Cohorts & Data Infrastructure
    ("saha2018duke", "10.1038/s41416-018-0185-8"),
    ("fedorov2021idc", "10.1158/0008-5472.CAN-21-0950"),
    ("li2022ispy2tcia", "10.7937/TCIA.D8Z0-9T85"),
    ("newitt2016ispy1tcia", "10.7937/K9/TCIA.2016.HdHpgJLK"),
]


def fetch(url: str, timeout: int = 15):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "PK-STOP-DOIAudit/2.0 (mailto:khangtase201860@fpt.edu.vn)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", errors="ignore"))
    except Exception as e:
        return -1, str(e)


def main() -> None:
    out = []
    ok_n = 0
    for key, doi in ALL_DOIS:
        qdoi = urllib.parse.quote(doi, safe="")
        # 1. Verify doi.org Handle API directly (guarantees https://doi.org/<doi> resolves!)
        h_code, h_data = fetch(f"https://doi.org/api/handles/{qdoi}")
        handle_ok = (h_code == 200 and isinstance(h_data, dict) and h_data.get("responseCode") == 1)

        # 2. Fetch authoritative metadata from CrossRef or DataCite
        meta = {}
        c_code, c_data = fetch(f"https://api.crossref.org/works/{qdoi}")
        if c_code == 200 and isinstance(c_data, dict) and "message" in c_data:
            m = c_data["message"]
            yr = None
            for k in ("published-print", "published-online", "issued"):
                if k in m and "date-parts" in m[k] and m[k]["date-parts"]:
                    yr = m[k]["date-parts"][0][0]
                    break
            auths = [f"{a.get('family','')}, {a.get('given','')}" for a in (m.get("author") or [])[:6]]
            meta = {
                "source": "CrossRef",
                "title": (m.get("title") or [""])[0],
                "journal": (m.get("container-title") or [""])[0],
                "year": yr,
                "volume": m.get("volume", ""),
                "issue": m.get("issue", ""),
                "page": m.get("page", ""),
                "authors": auths,
                "n_authors": len(m.get("author") or []),
            }
        else:
            d_code, d_data = fetch(f"https://api.datacite.org/dois/{qdoi}")
            if d_code == 200 and isinstance(d_data, dict) and "data" in d_data:
                a = d_data["data"]["attributes"]
                auths = [c.get("name", "") for c in (a.get("creators") or [])[:6]]
                meta = {
                    "source": "DataCite",
                    "title": (a.get("titles") or [{}])[0].get("title", ""),
                    "journal": a.get("publisher", ""),
                    "year": a.get("publicationYear"),
                    "authors": auths,
                    "n_authors": len(a.get("creators") or []),
                }

        verified = bool(handle_ok and meta)
        if verified:
            ok_n += 1
        rec = {"key": key, "doi": doi, "doi_url": f"https://doi.org/{doi}", "handle_ok": handle_ok, "verified": verified, **meta}
        out.append(rec)
        tag = "PASS" if verified else "FAIL"
        print(f"[{tag}] {key:25s} | {doi:38s} | {meta.get('year')} | {str(meta.get('title',''))[:52]}", flush=True)

    print(f"\nSUMMARY: {ok_n} / {len(ALL_DOIS)} DOIs LIVE-VERIFIED (Handle 200 + CrossRef/DataCite metadata)!", flush=True)
    Path("reports/reference_doi_live_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
