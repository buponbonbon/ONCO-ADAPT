# ONCO-ADAPT V5.2 — checkpoint recovery and RG_seq reproduction scout

- Repository: https://github.com/buponbonbon/ONCO-ADAPT
- Original ref: `fix/recover-guard-v5-2-scientific-integrity` at `dc077b57d4b1a8e901f2788e4746b86fff0a322b`.
- Input: `onco_adapt_v5_frozen_checkpoints.zip`, supplied separately by the author. Six exact bytes/hashes matched the committed dependency manifest. Strict state-dict loading succeeded; no fitting or retraining.
- Smoke ran the unmodified V5CandidatePipeline against its own digital phantom on CPU, with B1/S2 and RG_seq/S3; thresholds 0.5 each. See smoke.json.
- Real-image replay uses the first two complete eligible malignant pre/early pairs in the first 320 MiB of public AMBL (Zenodo 17253223). Uses original orientation/resize hooks, original AMBL candidate configuration, clean and existing locked 6 mm synthetic motion condition, then native-grid Dice. Not a fresh holdout, sample estimate, full-policy rerun, or bitwise GPU reproduction. AMBL has already been inspected; Yunnan remains unopened.
- Combined V5/V5.2 tests: 52 passed / 8 failed. One historical raw-byte check failed because 53/58 historical files in this Linux checkout are LF where the manifest matches CRLF (5/58 exact); independent CSV/JSON byte conversion reconciles all 58. The other seven failures refer to additional historical lightweight 2.5D checkpoints, the old frozen V5 policy, or locally staged inputs/splits not in Git. No manifest or repo file was edited.
- Full V5.2 A2/B7 requires the original `artifacts/v5_1_frozen_policy/frozen_v5_1_policy.json` (SHA-256 `fac253f2a0ed190e90351da326006d3107dc599871d3f9d624a615fec28e933b`). This is not needed for the fixed RG_seq baseline. No further author input required for fixed RG_seq.
- No code pushed; no PR. Neither the restored baseline nor this scout is a novelty gain.

## Reproduce locally
Use Linux / Python 3.12 and matching dependencies: CPU PyTorch 2.7.1, numpy, scipy, pandas, PyYAML, nibabel, scikit-learn, pytest, requests, pyarrow.
From the pinned repository root (use absolute path to this extracted bundle):
1. `python BUNDLE/verify_weights.py AUTHOR_CHECKPOINT_ZIP --install`
2. `PYTHONPATH=.:src python BUNDLE/smoke.py`
3. Optional, for the real replay: `python BUNDLE/get.py` then `PYTHONPATH=.:src python BUNDLE/replay.py`.
Create `/tmp/onco-replay` for local outputs and archive prefix. The download is public, not a private patient export. Bundle includes aggregate results and code only: no source scan, mask, patient ID or model weights.

V5.2-only integrity tests: 12 passed. Broader V5+V5.2 was not a full original-workspace rerun.
Input ZIP SHA-256: `71a34524f29c6e910604c4831d0325e2315f360d5cefd5dba9d819c5d4ff5410`.
