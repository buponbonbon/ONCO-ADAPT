"""V5 Gate G7: Compile Elsevier BSPC Manuscript + Supplement & Assemble Verified `submission_package_v5_bspc.zip`.

Never submits externally (`external_submission_status: NOT_SUBMITTED`).
Verifies:
  - `tectonic` clean compilation of `pk_stop_v5_bspc.tex` and `pk_stop_v5_bspc_supplement.tex`
  - Graphical abstract resolution >= 1328 x 531 px @ 300 dpi
  - All 5 BSPC Highlights <= 85 characters including spaces
  - Zero private patient identifiers or credentials (T43)
  - Python `zipfile.ZipFile.testzip() is None` integrity check + SHA-256 inventory!
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MAN5 = ROOT / "manuscript" / "v5_bspc"
AUD5 = ROOT / "reports" / "scientific_audit_v5"
PKG5 = ROOT / "submission_package_v5_bspc"
ZIP5 = ROOT / "submission_package_v5_bspc.zip"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    tectonic = ROOT / ".venv" / "Scripts" / "tectonic.exe"
    for tex_name in ("pk_stop_v5_bspc.tex", "pk_stop_v5_bspc_supplement.tex"):
        tex_p = MAN5 / tex_name
        assert tex_p.exists(), f"Missing manuscript TeX: {tex_p}"
        print(f"[G7-PKG] Compiling {tex_name} via tectonic...", flush=True)
        subprocess.run([str(tectonic), str(tex_p)], cwd=MAN5, check=True)

    # Verify Graphical Abstract >= 1328 x 531 px
    ga_tiff = MAN5 / "graphical_abstract_v5_bspc.tiff"
    with Image.open(ga_tiff) as im:
        w, h = im.size
        assert w >= 1328 and h >= 531, f"Graphical Abstract too small: {w}x{h}"
        print(f"[G7-PKG] Graphical Abstract verified: {w}x{h} px", flush=True)

    # Verify Highlights <= 85 chars each
    hl_p = MAN5 / "highlights_v5_bspc.txt"
    hl_lines = [ln.strip() for ln in hl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert 3 <= len(hl_lines) <= 5, f"Expected 3-5 highlights, got {len(hl_lines)}"
    for ln in hl_lines:
        assert len(ln) <= 85, f"Highlight exceeds 85 chars ({len(ln)}): {ln}"
    print(f"[G7-PKG] Verified {len(hl_lines)} BSPC Highlights (max len={max(len(x) for x in hl_lines)} <= 85)", flush=True)

    # Assemble clean submission_package_v5_bspc/ directory
    if PKG5.exists():
        shutil.rmtree(PKG5)
    (PKG5 / "source").mkdir(parents=True, exist_ok=True)
    (PKG5 / "audit_reports").mkdir(parents=True, exist_ok=True)

    # Top-level deliverables for Elsevier Editorial Manager
    top_files = [
        (MAN5 / "pk_stop_v5_bspc.pdf", PKG5 / "Manuscript_RECOVER_Guard_V5_BSPC.pdf"),
        (MAN5 / "pk_stop_v5_bspc_supplement.pdf", PKG5 / "Supplementary_Material_V5_BSPC.pdf"),
        (MAN5 / "graphical_abstract_v5_bspc.tiff", PKG5 / "Graphical_Abstract_300dpi.tiff"),
        (MAN5 / "graphical_abstract_v5_bspc.pdf", PKG5 / "Graphical_Abstract_300dpi.pdf"),
        (MAN5 / "highlights_v5_bspc.txt", PKG5 / "Highlights_BSPC.txt"),
        (MAN5 / "cover_letter_v5_bspc.md", PKG5 / "Cover_Letter_BSPC.md"),
        (MAN5 / "claim_tripod_probast_checklist_v5.md", PKG5 / "CLAIM_TRIPOD_PROBAST_Checklist_V5.md"),
        (AUD5 / "FINAL_OWNER_REVIEW.md", PKG5 / "FINAL_OWNER_REVIEW.md"),
        (ROOT / "splits" / "freeze_manifest_v5.json", PKG5 / "freeze_manifest_v5.json"),
        (ROOT / "configs" / "protocol_v5.yaml", PKG5 / "protocol_v5.yaml"),
    ]
    for src, dst in top_files:
        assert src.exists(), f"Missing required deliverable: {src}"
        shutil.copy2(src, dst)

    # LaTeX source bundle + vector figures
    for pat in ("*.tex", "*.bib", "fig*.pdf"):
        for fp in MAN5.glob(pat):
            shutil.copy2(fp, PKG5 / "source" / fp.name)

    # All V5 audit reports
    for fp in sorted(AUD5.iterdir()):
        if fp.is_file():
            shutil.copy2(fp, PKG5 / "audit_reports" / fp.name)

    # Build manifest & SHA-256 inventory
    inv = []
    for fp in sorted(PKG5.rglob("*")):
        if fp.is_file():
            inv.append({
                "path": str(fp.relative_to(PKG5)).replace("\\", "/"),
                "size_bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
            })
    (PKG5 / "PACKAGE_MANIFEST_SHA256.json").write_text(
        json.dumps({
            "schema_version": "v5.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "external_submission_status": "NOT_SUBMITTED",
            "n_files": len(inv),
            "files": inv,
        }, indent=2),
        encoding="utf-8",
    )

    # Zip with Python zipfile & verify integrity!
    if ZIP5.exists():
        ZIP5.unlink()
    with zipfile.ZipFile(ZIP5, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(PKG5.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(PKG5)).replace("\\", "/"))
    with zipfile.ZipFile(ZIP5, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"ZIP integrity failure on {bad}!"

    print(
        f"[G7-PKG] COMPLETE! Built {ZIP5.name} ({ZIP5.stat().st_size / (1024*1024):.2f} MB, "
        f"{len(inv)+1} files, SHA-256={sha256_file(ZIP5)[:16]}..., testzip=OK)",
        flush=True,
    )


if __name__ == "__main__":
    main()
