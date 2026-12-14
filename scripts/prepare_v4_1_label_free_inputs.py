"""V4.1 Stage C1 (R07): Physically Separate Label-Free Inference Input Projection (`prepare_v4_1_label_free_inputs.py`).

Fixes R07: `infer_frozen_v4_1.py` NEVER opens `private_ispy2_splits_v1.parquet` or
`private_external_ispy1_locked.parquet` (which contain `label_pcr` / `pCR` / `tum_vol`).
Instead, this data-preparation step projects ONLY stage-safe T0 input columns using `columns=[...]`
and writes physically isolated input-only tables into `data/v4_1_inference_inputs/`, verifying zero
prohibited columns and hashing them for `freeze_manifest_v4_1.json`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


CLIN_COLS = ["age", "HR", "HER2", "TripleNeg"]
DRUG_COLS_6 = [
    "drug_taxane",
    "drug_platinum",
    "drug_immunotherapy",
    "drug_anti_her2",
    "drug_anthracycline",
    "drug_targeted_other",
]
FORBIDDEN_COLS = {"label_pcr", "pCR", "tum_vol", "mask_start", "mask_end", "sraw", "eraw", "scol", "ecol", "mask_ref"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "v4_1_inference_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. I-SPY2 internal_test label-free projection (strictly `columns=[...]` — never loads label_pcr!)
    sp2 = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet", columns=["patient_key", "split", *CLIN_COLS])
    sp2 = sp2[sp2["split"] == "internal_test"].drop(columns=["split"]).copy()
    reg2 = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_real_regimen_v3.parquet", columns=["patient_key", *DRUG_COLS_6]).drop_duplicates("patient_key")
    pk2 = pd.read_parquet(root / "data" / "processed" / "ispy2_t0_pk_features.parquet", columns=["patient_key", "scanner_vendor", "field_strength"]).drop_duplicates("patient_key")
    i2_in = sp2.merge(reg2, on="patient_key", how="left").merge(pk2, on="patient_key", how="left").sort_values("patient_key").reset_index(drop=True)
    # Filter to extracted full-FOV exams so inference input table is exact
    i2_avail = {p.stem for p in (root / "data" / "v4_early_only" / "ispy2").glob("*.npz")}
    i2_in = i2_in[i2_in["patient_key"].astype(str).isin(i2_avail)].reset_index(drop=True)
    assert FORBIDDEN_COLS.isdisjoint(set(i2_in.columns)), "Forbidden column leaked!"
    assert i2_in["patient_key"].is_unique, "Duplicate patient_key!"
    p_i2 = out_dir / "ispy2_internal_test_input_only.parquet"
    i2_in.to_parquet(p_i2, index=False)

    # 2. I-SPY1 external label-free projection (strictly `columns=[...]` — never loads label_pcr!)
    sp1 = pd.read_parquet(root / "splits" / "private_external_ispy1_locked.parquet", columns=["patient_key", *CLIN_COLS])
    reg1 = pd.read_parquet(root / "data" / "processed" / "ispy1_real_regimen_v3.parquet", columns=["patient_key", *DRUG_COLS_6]).drop_duplicates("patient_key")
    i1_in = sp1.merge(reg1, on="patient_key", how="left").sort_values("patient_key").reset_index(drop=True)
    i1_avail = {p.stem for p in (root / "data" / "v4_early_only" / "ispy1").glob("*.npz")}
    i1_in = i1_in[i1_in["patient_key"].astype(str).isin(i1_avail)].reset_index(drop=True)
    assert FORBIDDEN_COLS.isdisjoint(set(i1_in.columns)), "Forbidden column leaked!"
    assert i1_in["patient_key"].is_unique, "Duplicate patient_key!"
    p_i1 = out_dir / "ispy1_input_only.parquet"
    i1_in.to_parquet(p_i1, index=False)

    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "forbidden_columns_verified_absent": sorted(FORBIDDEN_COLS),
        "files": {
            "ispy2_internal_test": {
                "path": str(p_i2.relative_to(root)).replace("\\", "/"),
                "n_rows": int(len(i2_in)),
                "columns": list(i2_in.columns),
                "sha256": sha256_file(p_i2),
            },
            "ispy1": {
                "path": str(p_i1.relative_to(root)).replace("\\", "/"),
                "n_rows": int(len(i1_in)),
                "columns": list(i1_in.columns),
                "sha256": sha256_file(p_i1),
            },
        },
    }
    (out_dir / "label_free_input_manifest_v4_1.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[C1-R07] Created physically isolated label-free inference inputs: I-SPY2={len(i2_in)}, I-SPY1={len(i1_in)}")


if __name__ == "__main__":
    main()
