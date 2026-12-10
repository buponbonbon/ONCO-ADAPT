"""Live aggregate metadata check against public TCIA NBIA REST API (G0 verification).

Downloads ZERO patient images or PHI — queries only public collection-level modality/patient counts.
"""

from __future__ import annotations

import json
from pathlib import Path

import requests

BASE_URL = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
TARGET_COLLECTIONS = ["ISPY2", "ISPY1", "ACRIN-6698", "Duke-Breast-Cancer-MRI"]


def query_collection_summary(collection: str) -> dict[str, object]:
    out: dict[str, object] = {"collection": collection, "status": "ok"}
    try:
        r_mod = requests.get(
            f"{BASE_URL}/getModalityValues",
            params={"Collection": collection, "format": "json"},
            timeout=20,
        )
        r_mod.raise_for_status()
        out["modalities"] = [x.get("Modality") for x in r_mod.json()]

        r_pat = requests.get(
            f"{BASE_URL}/getPatient",
            params={"Collection": collection, "format": "json"},
            timeout=30,
        )
        r_pat.raise_for_status()
        patients = r_pat.json()
        out["public_patient_count"] = len(patients)
    except Exception as exc:
        out["status"] = f"error: {exc}"
    return out


def main() -> None:
    results = [query_collection_summary(c) for c in TARGET_COLLECTIONS]
    out_path = Path(__file__).resolve().parents[1] / "reports" / "g0_tcia_live_api_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
