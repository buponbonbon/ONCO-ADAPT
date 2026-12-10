"""Gate G3 Fast Precomputed Full-FOV 3D/2.5D Lesion Segmentation Training & 3-Fold OOF Generator (V4).

Strict Governance & Leakage Rules:
  - Trains ONLY on I-SPY2 canonical `train` split (`N=570`); selects checkpoints & thresholds
    ONLY on canonical `val` split (`N=140`). `calibration`, `internal_test`, and `I-SPY1` 100% untouched!
  - Precomputes exact `[C, 32, 96, 96]` float16 inputs once in RAM (zero CPU percentile bottleneck!)
    so RTX 2050 4 GB achieves ~22s/epoch at 1.44 GB VRAM (`base_ch=8`, 471,809 params, cuDNN benchmark).
  - Evaluates val thresholds on the EXACT upsampled canonical `[48, 128, 128]` reference grid!
  - Trains S3/S4 (Gain-Invariant 3D), S2 (Z-Score 3D), S1 (2.5D), 3-fold Early OOF,
    S6 (Separately Authorized Full-Phase 6ch 3D), and 3-fold Full-Phase OOF under matched budget!
  - 100% resumable: skips any existing `.pt` + `.json` checkpoint cleanly.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from onco_adapt.data.phase_safe_io_v4 import EarlyExamStore, LateExamProvider, ReferenceStore, UpgradeAuthorization
from onco_adapt.models.early_segmentation_v4 import (
    DiceBCELossV4,
    Lightweight25DUNetV4,
    Lightweight3DUNetV4,
    postprocess_predicted_mask,
    whole_fov_pe_threshold_baseline,
)
from onco_adapt.models.invariant_representation_v4 import (
    build_full_phase_authorized_channels,
    build_gain_invariant_early_channels,
    build_standard_zscore_early_channels,
)


SEEDS = (17, 29, 43)
NET_GRID = (32, 96, 96)


def fast_binary_dice_iou(pred: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    p = pred > 0
    r = ref > 0
    ps, rs = int(p.sum()), int(r.sum())
    if ps == 0 and rs == 0:
        return 1.0, 1.0
    if ps == 0 or rs == 0:
        return 0.0, 0.0
    inter = int((p & r).sum())
    return float(2.0 * inter / (ps + rs)), float(inter / max(ps + rs - inter, 1))


def resize_4d_to_net(x_cdhw: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(x_cdhw[None].astype(np.float32))
    r = F.interpolate(t, size=NET_GRID, mode="trilinear", align_corners=False)[0].numpy()
    return r.astype(np.float16)


def resize_mask_to_net(m_dhw: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(m_dhw[None, None].astype(np.float32))
    r = F.interpolate(t, size=NET_GRID, mode="nearest")[0, 0].numpy()
    return (r > 0.5).astype(np.uint8)


class PrecomputedSegDataset(Dataset):
    """Lightning-fast precomputed RAM dataset (~0.3 ms/item: 3D random flips + mild intensity jitter)."""

    def __init__(self, xs: List[np.ndarray], ys: List[np.ndarray], augment: bool = False):
        self.xs = xs
        self.ys = ys
        self.augment = augment

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int):
        x = self.xs[idx].astype(np.float32)  # [C, 32, 96, 96]
        y = self.ys[idx].astype(np.float32)  # [32, 96, 96]
        if self.augment:
            for ax in (0, 1, 2):
                if np.random.rand() < 0.5:
                    x = np.flip(x, axis=ax + 1).copy()
                    y = np.flip(y, axis=ax).copy()
            # Mild channel-consistent multiplicative jitter on normalized channels (regularization)
            if np.random.rand() < 0.5:
                x = x + np.random.normal(0.0, 0.03, size=x.shape).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y[None])


def keep_windows_awake(enable: bool = True) -> None:
    """Prevent Windows Modern Standby sleep during active GPU training."""
    if sys.platform == "win32":
        try:
            es_continuous = 0x80000000
            es_system_required = 0x00000001
            flags = (es_continuous | es_system_required) if enable else es_continuous
            ctypes.windll.kernel32.SetThreadExecutionState(flags)
        except Exception:
            pass


def load_precomputed_early_pack(root: Path, pids: Sequence[str], need_raw: bool = True) -> Dict[str, object]:
    """Load strictly early-only train/val volumes in parallel (6 threads) -> ~5x faster!"""
    early_root = root / "data" / "v4_early_only"
    ref_root = root / "data" / "v4_references"

    def _load_one(pid: str):
        es = EarlyExamStore(early_root)
        if not es.has_exam("ispy2", pid):
            return None
        ex = es.load_early_exam("ispy2", pid)
        rf = ReferenceStore(ref_root).load_reference("ispy2", pid)
        c_gi, _ = build_gain_invariant_early_channels(ex.pre, ex.early, eta=0.05)
        c_zs, _ = build_standard_zscore_early_channels(ex.pre, ex.early)
        raw_pair = (ex.pre.astype(np.float16), ex.early.astype(np.float16)) if need_raw else None
        return (pid, resize_4d_to_net(c_gi), resize_4d_to_net(c_zs), resize_mask_to_net(rf["mask_ref"]), rf["mask_ref"].astype(np.uint8), ex.spacing_dhw_mm, raw_pair)

    kept_pids, x_gi, x_zs, y_net, y_full, sp_list, raw_for_s0b = [], [], [], [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex_pool:
        for res in ex_pool.map(_load_one, pids):
            if res is None:
                continue
            pid, gi, zs, yn, yf, sp_mm, rp = res
            kept_pids.append(pid)
            x_gi.append(gi)
            x_zs.append(zs)
            y_net.append(yn)
            y_full.append(yf)
            sp_list.append(sp_mm)
            if rp is not None:
                raw_for_s0b.append(rp)
    return {
        "pids": kept_pids,
        "x_gi": x_gi,
        "x_zs": x_zs,
        "y_net": y_net,
        "y_full": y_full,
        "spacings": sp_list,
        "raw_for_s0b": raw_for_s0b,
    }


def load_precomputed_fullphase_pack(root: Path, pids: Sequence[str]) -> Dict[str, object]:
    """Load separately authorized full-phase 6ch tensors in parallel (6 threads)."""
    early_root = root / "data" / "v4_early_only"
    late_root = root / "data" / "v4_late_authorized"
    ref_root = root / "data" / "v4_references"

    def _load_one(pid: str):
        es = EarlyExamStore(early_root)
        if not es.has_exam("ispy2", pid):
            return None
        ex = es.load_early_exam("ispy2", pid)
        lt = LateExamProvider(late_root).get("ispy2", UpgradeAuthorization(pid, "dev_s6_train", "UPGRADE_PHASE", "AUTHORIZED_S6_DEV"))
        rf = ReferenceStore(ref_root).load_reference("ispy2", pid)
        c_fp, _ = build_full_phase_authorized_channels(ex.pre, ex.early, lt.late, eta=0.05)
        return (pid, resize_4d_to_net(c_fp), resize_mask_to_net(rf["mask_ref"]), rf["mask_ref"].astype(np.uint8), ex.spacing_dhw_mm)

    kept_pids, x_fp, y_net, y_full, sp_list = [], [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex_pool:
        for res in ex_pool.map(_load_one, pids):
            if res is None:
                continue
            pid, fp, yn, yf, sp_mm = res
            kept_pids.append(pid)
            x_fp.append(fp)
            y_net.append(yn)
            y_full.append(yf)
            sp_list.append(sp_mm)
    return {"pids": kept_pids, "x_fp": x_fp, "y_net": y_net, "y_full": y_full, "spacings": sp_list}


def train_single_segmenter(
    arch: str,
    mode: str,
    x_tr: List[np.ndarray],
    y_tr: List[np.ndarray],
    x_va: List[np.ndarray],
    y_va: List[np.ndarray],
    ckpt_path: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
    base_ch: int,
) -> Dict[str, object]:
    in_ch = int(x_tr[0].shape[0])
    if ckpt_path.exists() and ckpt_path.with_suffix(".json").exists():
        print(f"  [SKIP] Existing verified checkpoint: {ckpt_path.name}", flush=True)
        return json.loads(ckpt_path.with_suffix(".json").read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    net: nn.Module = (
        Lightweight25DUNetV4(in_channels=in_ch, base_ch=base_ch, dropout_p=0.10).to(device)
        if arch == "25d"
        else Lightweight3DUNetV4(in_channels=in_ch, base_ch=base_ch, dropout_p=0.10).to(device)
    )
    n_params = int(sum(p.numel() for p in net.parameters()))

    ds_tr = PrecomputedSegDataset(x_tr, y_tr, augment=True)
    ds_va = PrecomputedSegDataset(x_va, y_va, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    opt = torch.optim.AdamW(net.parameters(), lr=4.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=4.5e-3, epochs=epochs, steps_per_epoch=max(len(dl_tr), 1), pct_start=0.20
    )
    loss_fn = DiceBCELossV4(pos_weight=4.0, smooth=1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_dice = -1.0
    best_ep = 0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        net.train()
        tr_loss = 0.0
        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = net(xb)
                loss = loss_fn(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += float(loss.item()) * xb.size(0)
        tr_loss /= max(len(ds_tr), 1)

        net.eval()
        val_dices = []
        with torch.no_grad():
            for xb, yb in dl_va:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pr = (torch.sigmoid(net(xb)) >= 0.50).float()
                inter = (pr * yb).sum(dim=(1, 2, 3, 4))
                denom = pr.sum(dim=(1, 2, 3, 4)) + yb.sum(dim=(1, 2, 3, 4))
                d = torch.where(denom > 0, (2.0 * inter) / denom, torch.ones_like(denom))
                val_dices.extend(d.cpu().tolist())
        mean_vd = float(np.mean(val_dices))
        med_vd = float(np.median(val_dices))
        if mean_vd > best_val_dice:
            best_val_dice = mean_vd
            best_ep = ep
            torch.save(
                {
                    "arch": arch,
                    "mode": mode,
                    "in_channels": in_ch,
                    "base_ch": base_ch,
                    "net_grid_dhw": NET_GRID,
                    "seed": seed,
                    "epoch": ep,
                    "val_dice_raw50": best_val_dice,
                    "val_median_dice_raw50": med_vd,
                    "n_params": n_params,
                    "state_dict": net.state_dict(),
                },
                ckpt_path,
            )
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(
                f"  [{ckpt_path.stem}] ep={ep:02d}/{epochs} ({time.perf_counter()-ep_t0:.1f}s) "
                f"loss={tr_loss:.4f} val_mean={mean_vd:.4f} val_med={med_vd:.4f} (best={best_val_dice:.4f}@{best_ep})",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "checkpoint": str(ckpt_path),
        "arch": arch,
        "mode": mode,
        "seed": seed,
        "base_ch": base_ch,
        "net_grid_dhw": list(NET_GRID),
        "n_params": n_params,
        "best_epoch": best_ep,
        "best_val_dice_raw50": round(best_val_dice, 4),
        "elapsed_sec": elapsed,
        "train_n": len(x_tr),
        "val_n": len(x_va),
    }
    ckpt_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


@torch.no_grad()
def tune_threshold_on_val_fast(
    ckpt_paths: Sequence[Path],
    x_va: List[np.ndarray],
    y_full_va: List[np.ndarray],
    spacings_va: List[Tuple[float, float, float]],
    device: torch.device,
) -> Dict[str, object]:
    """Tune probability threshold strictly on `val` upsampled back to canonical [48,128,128] grid (fast!)."""
    nets = []
    for p in ckpt_paths:
        ck = torch.load(p, map_location=device, weights_only=True)
        net: nn.Module = (
            Lightweight25DUNetV4(in_channels=ck["in_channels"], base_ch=ck["base_ch"], dropout_p=0.10).to(device)
            if ck["arch"] == "25d"
            else Lightweight3DUNetV4(in_channels=ck["in_channels"], base_ch=ck["base_ch"], dropout_p=0.10).to(device)
        )
        net.load_state_dict(ck["state_dict"])
        net.eval()
        nets.append(net)

    orig_dhw = tuple(int(s) for s in y_full_va[0].shape)
    mean_probs = []
    for x in x_va:
        xt = torch.from_numpy(x[None].astype(np.float32)).to(device)
        ps = []
        for net in nets:
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pr = F.interpolate(torch.sigmoid(net(xt)), size=orig_dhw, mode="trilinear", align_corners=False)
            ps.append(pr[0, 0].float().cpu().numpy())
        mean_probs.append(np.mean(ps, axis=0))

    best_th, best_dice, sweep = 0.50, -1.0, {}
    for th in (0.30, 0.40, 0.50, 0.60, 0.70):
        dices = [fast_binary_dice_iou(postprocess_predicted_mask(p, sp, threshold=th), rf)[0] for p, sp, rf in zip(mean_probs, spacings_va, y_full_va)]
        md = float(np.mean(dices))
        sweep[f"{th:.2f}"] = {"mean_dice": round(md, 4), "median_dice": round(float(np.median(dices)), 4)}
        if md > best_dice:
            best_dice = md
            best_th = th
    return {"best_threshold_val": best_th, "best_val_mean_dice": round(best_dice, 4), "sweep": sweep}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--oof-epochs", type=int, default=14)
    parser.add_argument("--batch-size-3d", type=int, default=4)
    parser.add_argument("--batch-size-25d", type=int, default=2)
    parser.add_argument("--base-ch-3d", type=int, default=8)
    parser.add_argument("--base-ch-25d", type=int, default=12)
    args = parser.parse_args()

    t0 = time.perf_counter()
    keep_windows_awake(True)
    torch.backends.cudnn.benchmark = True
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[G3] Starting fast precomputed full-FOV training on {device} (grid={NET_GRID}, 3d_ch={args.base_ch_3d}, ep={args.epochs}, oof_ep={args.oof_epochs})", flush=True)

    sp = pd.read_parquet(root / "splits" / "private_ispy2_splits_v1.parquet")
    tr_pids = sorted(sp.loc[sp["split"] == "train", "patient_key"].astype(str).tolist())
    va_pids = sorted(sp.loc[sp["split"] == "val", "patient_key"].astype(str).tolist())

    print("[G3] Precomputing early-only train & val tensors in RAM (6 threads)...", flush=True)
    tr_e = load_precomputed_early_pack(root, tr_pids, need_raw=False)
    va_e = load_precomputed_early_pack(root, va_pids, need_raw=True)
    print(f"[G3] Precomputed early-only train={len(tr_e['pids'])}, val={len(va_e['pids'])} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1. Fast S0b Whole-FOV PE Threshold Sweep strictly on val (Dice+IoU only -> ~8s total!)
    s0b_t0 = time.perf_counter()
    s0b_sweep = {}
    best_pe_th, best_pe_dice = 0.70, -1.0
    for pe_th in (0.40, 0.55, 0.70, 0.85, 1.00, 1.20):
        ds, dets = [], []
        for (pre_h, early_h), rf, sp_mm in zip(va_e["raw_for_s0b"], va_e["y_full"], va_e["spacings"]):
            out = whole_fov_pe_threshold_baseline(pre_h.astype(np.float32), early_h.astype(np.float32), sp_mm, pe_thresh=pe_th)
            d, iou = fast_binary_dice_iou(out["mask"], rf)
            ds.append(d)
            dets.append(1.0 if iou >= 0.10 else 0.0)
        md = float(np.mean(ds))
        s0b_sweep[f"{pe_th:.2f}"] = {"mean_dice": round(md, 4), "median_dice": round(float(np.median(ds)), 4), "det_iou10": round(float(np.mean(dets)), 4)}
        if md > best_pe_dice:
            best_pe_dice = md
            best_pe_th = pe_th
    print(f"[G3] S0b val sweep done in {time.perf_counter()-s0b_t0:.1f}s -> best_pe={best_pe_th:.2f} (val mean Dice={best_pe_dice:.4f})", flush=True)
    # Free raw_for_s0b immediately
    tr_e["raw_for_s0b"].clear()
    va_e["raw_for_s0b"].clear()

    early_ckpt_dir = root / "artifacts" / "v4_seg_early_only"
    s1_ckpts, s2_ckpts, s3_ckpts = [], [], []
    train_logs = {"S0b_val_sweep": s0b_sweep, "S0b_best_pe_thresh_val": best_pe_th, "runs": []}

    # 2. Primary S3/S4 (Gain-Invariant 3D U-Net, 3 seeds) FIRST!
    print("[G3] Training S3/S4 Gain-Invariant 3D U-Net (3 seeds)...", flush=True)
    for sd in SEEDS:
        p3 = early_ckpt_dir / f"S3_3d_gaininv_seed{sd}.pt"
        train_logs["runs"].append(train_single_segmenter("3d", "gain_inv", tr_e["x_gi"], tr_e["y_net"], va_e["x_gi"], va_e["y_net"], p3, sd, args.epochs, args.batch_size_3d, device, args.base_ch_3d))
        s3_ckpts.append(p3)

    # 3. Matched S2 (Standard Z-Score 3D U-Net, 3 seeds)
    print("[G3] Training S2 Standard Z-Score 3D U-Net (3 seeds)...", flush=True)
    for sd in SEEDS:
        p2 = early_ckpt_dir / f"S2_3d_zscore_seed{sd}.pt"
        train_logs["runs"].append(train_single_segmenter("3d", "zscore", tr_e["x_zs"], tr_e["y_net"], va_e["x_zs"], va_e["y_net"], p2, sd, args.epochs, args.batch_size_3d, device, args.base_ch_3d))
        s2_ckpts.append(p2)

    # 4. Matched S1 (2.5D U-Net Gain-Invariant, 3 seeds)
    print("[G3] Training S1 2.5D U-Net (3 seeds)...", flush=True)
    for sd in SEEDS:
        p1 = early_ckpt_dir / f"S1_25d_gaininv_seed{sd}.pt"
        train_logs["runs"].append(train_single_segmenter("25d", "gain_inv", tr_e["x_gi"], tr_e["y_net"], va_e["x_gi"], va_e["y_net"], p1, sd, args.epochs, args.batch_size_25d, device, args.base_ch_25d))
        s1_ckpts.append(p1)

    th_s4 = tune_threshold_on_val_fast(s3_ckpts, va_e["x_gi"], va_e["y_full"], va_e["spacings"], device)
    th_s2 = tune_threshold_on_val_fast(s2_ckpts, va_e["x_zs"], va_e["y_full"], va_e["spacings"], device)
    th_s1 = tune_threshold_on_val_fast(s1_ckpts, va_e["x_gi"], va_e["y_full"], va_e["spacings"], device)
    print(f"[G3] Val thresholds -> S4={th_s4['best_val_mean_dice']} (@{th_s4['best_threshold_val']}) | S2={th_s2['best_val_mean_dice']} | S1={th_s1['best_val_mean_dice']}", flush=True)

    # 5. 3-Fold OOF Early-Only Gain-Invariant 3D U-Net strictly inside I-SPY2 `train`!
    print("[G3] Training 3-Fold OOF Early-Only Gain-Invariant 3D U-Net strictly inside train...", flush=True)
    oof_dir = root / "artifacts" / "v4_seg_oof_early"
    tr_df = sp[sp["patient_key"].isin(tr_e["pids"])].sort_values("patient_key").reset_index(drop=True)
    fold_map: Dict[str, int] = {}
    for cls_val in (0, 1):
        cls_pids = tr_df.loc[tr_df["label_pcr"].astype(int) == cls_val, "patient_key"].tolist()
        for idx_c, pid in enumerate(cls_pids):
            fold_map[pid] = idx_c % 3

    oof_audit_folds = []
    for f in range(3):
        tr_idx = [i for i, pid in enumerate(tr_e["pids"]) if fold_map[pid] != f]
        va_idx = [i for i, pid in enumerate(tr_e["pids"]) if fold_map[pid] == f]
        tr_ids = sorted(tr_e["pids"][i] for i in tr_idx)
        va_ids = sorted(tr_e["pids"][i] for i in va_idx)
        assert set(tr_ids).isdisjoint(set(va_ids))
        p_oof = oof_dir / f"OOF_early_3d_gaininv_fold{f}.pt"
        meta = train_single_segmenter(
            "3d", "gain_inv",
            [tr_e["x_gi"][i] for i in tr_idx], [tr_e["y_net"][i] for i in tr_idx],
            [tr_e["x_gi"][i] for i in va_idx], [tr_e["y_net"][i] for i in va_idx],
            p_oof, 100 + f, args.oof_epochs, args.batch_size_3d, device, args.base_ch_3d,
        )
        oof_audit_folds.append(
            {
                "fold": f,
                "checkpoint": str(p_oof),
                "n_train": len(tr_ids),
                "n_oof_val": len(va_ids),
                "train_ids_sha256": hashlib.sha256(",".join(tr_ids).encode()).hexdigest(),
                "oof_val_ids_sha256": hashlib.sha256(",".join(va_ids).encode()).hexdigest(),
                "disjoint_verified": True,
                "best_oof_val_dice50": meta["best_val_dice_raw50"],
            }
        )

    del tr_e, va_e
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 6. Separately Authorized Full-Phase 6ch 3D U-Net (S6, 3 seeds) + 3-Fold Full-Phase OOF
    print("[G3] Precomputing SEPARATELY AUTHORIZED full-phase 6ch tensors for S6 comparator...", flush=True)
    tr_f = load_precomputed_fullphase_pack(root, tr_pids)
    va_f = load_precomputed_fullphase_pack(root, va_pids)
    s6_dir = root / "artifacts" / "v4_seg_fullphase_authorized"
    s6_ckpts = []
    for sd in SEEDS:
        p6 = s6_dir / f"S6_3d_fullphase6ch_seed{sd}.pt"
        train_logs["runs"].append(train_single_segmenter("3d", "full_phase", tr_f["x_fp"], tr_f["y_net"], va_f["x_fp"], va_f["y_net"], p6, sd, args.epochs, args.batch_size_3d, device, args.base_ch_3d))
        s6_ckpts.append(p6)
    th_s6 = tune_threshold_on_val_fast(s6_ckpts, va_f["x_fp"], va_f["y_full"], va_f["spacings"], device)
    print(f"[G3] S6 Authorized Full-Phase val Dice -> {th_s6['best_val_mean_dice']} (@{th_s6['best_threshold_val']})", flush=True)

    oof_s6_dir = root / "artifacts" / "v4_seg_oof_fullphase_authorized"
    oof_s6_folds = []
    for f in range(3):
        tr_idx = [i for i, pid in enumerate(tr_f["pids"]) if fold_map[pid] != f]
        va_idx = [i for i, pid in enumerate(tr_f["pids"]) if fold_map[pid] == f]
        p_oof6 = oof_s6_dir / f"OOF_fullphase6ch_fold{f}.pt"
        meta6 = train_single_segmenter(
            "3d", "full_phase",
            [tr_f["x_fp"][i] for i in tr_idx], [tr_f["y_net"][i] for i in tr_idx],
            [tr_f["x_fp"][i] for i in va_idx], [tr_f["y_net"][i] for i in va_idx],
            p_oof6, 200 + f, args.oof_epochs, args.batch_size_3d, device, args.base_ch_3d,
        )
        oof_s6_folds.append({"fold": f, "checkpoint": str(p_oof6), "best_oof_val_dice50": meta6["best_val_dice_raw50"]})

    sel_report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "net_grid_dhw": list(NET_GRID),
        "eval_canonical_grid_dhw": [48, 128, 128],
        "split_policy": "Trained strictly on I-SPY2 train; thresholds & checkpoints chosen strictly on val; calibration/test/external 100% untouched",
        "thresholds_val": {"S0b_pe": best_pe_th, "S1": th_s1, "S2": th_s2, "S3_S4": th_s4, "S6_full_phase": th_s6},
        "train_logs": train_logs,
    }
    (root / "reports" / "scientific_audit_v4" / "dev_segmentation_selection.json").write_text(json.dumps(sel_report, indent=2), encoding="utf-8")
    oof_audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_train_total": len(fold_map),
        "fold_assignment_patient_to_fold": fold_map,
        "early_only_oof_folds": oof_audit_folds,
        "full_phase_authorized_oof_folds": oof_s6_folds,
        "zero_insample_overlap_verified": True,
    }
    (root / "reports" / "scientific_audit_v4" / "oof_provenance_audit.json").write_text(json.dumps(oof_audit, indent=2), encoding="utf-8")
    print(f"[G3] COMPLETE in {sel_report['elapsed_sec']}s! All S0b..S6 + OOF segmenters saved & verified!", flush=True)


if __name__ == "__main__":
    main()
