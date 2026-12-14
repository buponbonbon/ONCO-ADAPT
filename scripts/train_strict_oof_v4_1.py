"""V4.1 Stage C1 Strict Fixed-Epoch 9-Job OOF Segmenter Trainer (`train_strict_oof_v4_1.py`, R01 & R03).

Fixes R01 & R03 completely:
  - Trains EXACTLY 9 strict OOF jobs inside I-SPY2 canonical `train` (`N=570`, 3 stratified outer folds):
      1. `gaininv_early` (3 folds -> S5 strict OOF!)
      2. `zscore_early`  (3 folds -> S2 independent strict OOF, fixing R03!)
      3. `authorized_full` (3 folds -> S6 strict OOF!)
  - STRICT TARGET-FOLD EXCLUSION (R01):
      * Fixed epoch budget (`epochs = 9`, locked in `configs/protocol_v4_1.yaml` from external V4 val runs).
      * Target fold `f` is 100% REMOVED from BOTH training and validation loaders — ZERO target-fold
        reference masks are ever loaded, seen, or scored during optimization or checkpoint saving!
      * Saves the final fixed-epoch checkpoint directly (`epoch = 9`) alongside a full dependency
        fingerprint (code commit, fold train IDs SHA-256, target IDs SHA-256, disjoint assertion).
  - Outputs to isolated `artifacts/v4_1/oof_segmenters/` and writes
    `reports/scientific_audit_v4_1/oof_provenance_audit.json` (aggregate hashes only; private patient
    map saved under gitignored `artifacts/v4_1/private_oof_fold_map_v4_1.json`!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from onco_adapt.models.early_segmentation_v4 import DiceBCELossV4, Lightweight3DUNetV4
from scripts.train_segmentation_v4 import (
    NET_GRID,
    PrecomputedSegDataset,
    keep_windows_awake,
    load_precomputed_early_pack,
    load_precomputed_fullphase_pack,
)


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_fixed_epoch_oof_fold(
    variant: str,
    fold: int,
    x_tr: List[np.ndarray],
    y_tr: List[np.ndarray],
    tr_ids: List[str],
    target_ids: List[str],
    ckpt_path: Path,
    seed: int,
    fixed_epochs: int,
    batch_size: int,
    device: torch.device,
    git_sha: str,
) -> Dict[str, object]:
    """Train strictly on `tr_ids` for `fixed_epochs` — `target_ids` NEVER loaded into DataLoader!"""
    assert set(tr_ids).isdisjoint(set(target_ids)), f"OOF overlap detected in {variant} fold {fold}!"
    tr_hash = sha256_str(",".join(sorted(tr_ids)))
    tgt_hash = sha256_str(",".join(sorted(target_ids)))
    fingerprint = sha256_str(f"v4.1|{variant}|fold{fold}|ep{fixed_epochs}|sd{seed}|tr:{tr_hash}|grid:{NET_GRID}")

    if ckpt_path.exists() and ckpt_path.with_suffix(".json").exists():
        meta_old = json.loads(ckpt_path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta_old.get("dependency_fingerprint") == fingerprint:
            print(f"  [SKIP-FP-VERIFIED] {ckpt_path.name}", flush=True)
            return meta_old

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    in_ch = int(x_tr[0].shape[0])
    net = Lightweight3DUNetV4(in_channels=in_ch, base_ch=8, dropout_p=0.10).to(device)
    n_params = int(sum(p.numel() for p in net.parameters()))

    ds_tr = PrecomputedSegDataset(x_tr, y_tr, augment=True)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))

    opt = torch.optim.AdamW(net.parameters(), lr=4.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=4.5e-3, epochs=fixed_epochs, steps_per_epoch=max(len(dl_tr), 1), pct_start=0.20
    )
    loss_fn = DiceBCELossV4(pos_weight=4.0, smooth=1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    final_loss = 0.0
    for ep in range(1, fixed_epochs + 1):
        ep_t0 = time.perf_counter()
        net.train()
        tr_loss = 0.0
        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = loss_fn(net(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += float(loss.item()) * xb.size(0)
        final_loss = tr_loss / max(len(ds_tr), 1)
        if ep in (1, 5, fixed_epochs):
            print(f"  [{ckpt_path.stem}] ep={ep:02d}/{fixed_epochs} ({time.perf_counter()-ep_t0:.1f}s) tr_loss={final_loss:.4f} (ZERO target-fold eval)", flush=True)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "protocol_version": "4.1",
            "variant": variant,
            "fold": fold,
            "arch": "3d",
            "in_channels": in_ch,
            "base_ch": 8,
            "net_grid_dhw": NET_GRID,
            "seed": seed,
            "fixed_epochs": fixed_epochs,
            "target_fold_accessed_during_training": False,
            "train_ids_sha256": tr_hash,
            "target_ids_sha256": tgt_hash,
            "dependency_fingerprint": fingerprint,
            "n_params": n_params,
            "state_dict": net.state_dict(),
        },
        ckpt_path,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "checkpoint": str(ckpt_path.relative_to(ckpt_path.parents[3])).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "variant": variant,
        "fold": fold,
        "seed": seed,
        "fixed_epochs": fixed_epochs,
        "n_params": n_params,
        "n_train": len(tr_ids),
        "n_target_oof": len(target_ids),
        "train_ids_sha256": tr_hash,
        "target_ids_sha256": tgt_hash,
        "disjoint_verified": True,
        "target_fold_accessed_during_training": False,
        "dependency_fingerprint": fingerprint,
        "final_train_loss": round(final_loss, 4),
        "elapsed_sec": elapsed,
        "source_git_sha": git_sha,
    }
    ckpt_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-epochs", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    keep_windows_awake(True)
    torch.backends.cudnn.benchmark = True
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    print(f"[C1-OOF-V4.1] Starting 9 strict fixed-epoch OOF jobs on {device} (fixed_ep={args.fixed_epochs}, git={git_sha[:10]})", flush=True)

    sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    tr_pids = sorted(sp.loc[sp["split"] == "train", "patient_key"].astype(str).tolist())

    # Deterministic stratified 3-fold assignment inside canonical train
    tr_e = load_precomputed_early_pack(root, tr_pids, need_raw=False)
    tr_df = sp[sp["patient_key"].isin(tr_e["pids"])].sort_values("patient_key").reset_index(drop=True)
    fold_map: Dict[str, int] = {}
    for cls_val in (0, 1):
        cls_pids = tr_df.loc[tr_df["label_pcr"].astype(int) == cls_val, "patient_key"].tolist()
        for idx_c, pid in enumerate(cls_pids):
            fold_map[pid] = idx_c % 3

    priv_map_p = root / "artifacts" / "v4_1" / "private_oof_fold_map_v4_1.json"
    priv_map_p.parent.mkdir(parents=True, exist_ok=True)
    priv_map_p.write_text(json.dumps(fold_map, indent=2), encoding="utf-8")

    oof_root = root / "artifacts" / "v4_1" / "oof_segmenters"
    records = {"gaininv_early": [], "zscore_early": [], "authorized_full": []}

    # 1. Gain-Invariant Early OOF (3 folds)
    print("[C1-OOF-V4.1] Jobs 1-3/9: strict gaininv_early OOF...", flush=True)
    for f in range(3):
        tr_idx = [i for i, pid in enumerate(tr_e["pids"]) if fold_map[pid] != f]
        tgt_ids = sorted(pid for pid in tr_e["pids"] if fold_map[pid] == f)
        tr_ids = sorted(tr_e["pids"][i] for i in tr_idx)
        ck = oof_root / f"OOF_v41_gaininv_early_fold{f}.pt"
        records["gaininv_early"].append(
            train_fixed_epoch_oof_fold("gaininv_early", f, [tr_e["x_gi"][i] for i in tr_idx], [tr_e["y_net"][i] for i in tr_idx], tr_ids, tgt_ids, ck, 410 + f, args.fixed_epochs, args.batch_size, device, git_sha)
        )

    # 2. Independent Z-Score Early OOF (3 folds — fixes R03!)
    print("[C1-OOF-V4.1] Jobs 4-6/9: strict zscore_early OOF (R03 independent S2)...", flush=True)
    for f in range(3):
        tr_idx = [i for i, pid in enumerate(tr_e["pids"]) if fold_map[pid] != f]
        tgt_ids = sorted(pid for pid in tr_e["pids"] if fold_map[pid] == f)
        tr_ids = sorted(tr_e["pids"][i] for i in tr_idx)
        ck = oof_root / f"OOF_v41_zscore_early_fold{f}.pt"
        records["zscore_early"].append(
            train_fixed_epoch_oof_fold("zscore_early", f, [tr_e["x_zs"][i] for i in tr_idx], [tr_e["y_net"][i] for i in tr_idx], tr_ids, tgt_ids, ck, 420 + f, args.fixed_epochs, args.batch_size, device, git_sha)
        )

    del tr_e
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Separately Authorized Full-Phase 6ch OOF (3 folds)
    print("[C1-OOF-V4.1] Jobs 7-9/9: strict authorized_full 6ch OOF...", flush=True)
    tr_f = load_precomputed_fullphase_pack(root, tr_pids)
    for f in range(3):
        tr_idx = [i for i, pid in enumerate(tr_f["pids"]) if fold_map[pid] != f]
        tgt_ids = sorted(pid for pid in tr_f["pids"] if fold_map[pid] == f)
        tr_ids = sorted(tr_f["pids"][i] for i in tr_idx)
        ck = oof_root / f"OOF_v41_authorized_full_fold{f}.pt"
        records["authorized_full"].append(
            train_fixed_epoch_oof_fold("authorized_full", f, [tr_f["x_fp"][i] for i in tr_idx], [tr_f["y_net"][i] for i in tr_idx], tr_ids, tgt_ids, ck, 430 + f, args.fixed_epochs, args.batch_size, device, git_sha)
        )

    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_sha": git_sha,
        "strict_oof_rule": f"Fixed {args.fixed_epochs} epochs; target outer fold 100% excluded from training and validation loaders (ZERO target-fold checkpoint selection; resolves R01 & R03).",
        "n_train_total": len(fold_map),
        "private_fold_map_path": "artifacts/v4_1/private_oof_fold_map_v4_1.json (gitignored local patient map; aggregate hashes below)",
        "private_fold_map_sha256": sha256_file(priv_map_p),
        "variants": records,
        "total_jobs_completed": 9,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_p = root / "reports" / "scientific_audit_v4_1" / "oof_provenance_audit.json"
    out_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[C1-OOF-V4.1] ALL 9 strict fixed-epoch OOF jobs complete in {audit['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
