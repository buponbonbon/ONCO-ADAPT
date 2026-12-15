# V8.0: prospective development gate freeze and D0 diagnostic

**DEVELOPMENT_DIAGNOSTIC / NOT SCIENTIFICALLY ACCEPTED.** This archive does not promote a new algorithm, manuscript, model release, or accepted V8. Parent main: f42eb9ad0ca5b410ebb6d4180a34e1c347954b1d. Protocol/script committed at 80af3ae57b1fa287004c1f43c60e4add2a5800ef before new D0 inference. This is an exploratory repeat on previously used training data, not a fresh confirmatory preregistration.

## Actual executed evidence
- 32 original pilot train cases, one S3 seed (17), 24x64x64 pooled input and 48x128x128 logit grid; 224 forward passes. No semantic validation image/mask loads in diagnostic; ZIP CRC integrity check read all archive member bytes, including prior-viewed validation. No AMBL images, external holdout or Yunnan read in this run. No model training.
- Pilot SHA-256 matches V6 R6; ZIP CRC passed. Three S3 members matched original V6 hashes and strictly loaded in the reconstructed model (471,809 parameters each). Seed17 6a44952371462359abe5e9263c3d7316974c4fed87641a25f6f825c3650061f4; seed29 7631d17d2115e596cee83c6f3a69f8dc0da335f49f300385759c6f5dea06729e; seed43 8f0e2afdbadb21e4a49091ae8d4a2733c9f57f1c3ae744b50a40b24cd882706d. User's ZIP only contains these three weights, not full original V5 checkpoint bundle.
- CPU, torch 2.10.0+cpu, numpy 2.3.5, 3 torch threads. Network unavailable in runtime; local diagnostic.py Git blob 7331fa22ea7811f5de45a659ecc7725f031dbc1a matches frozen GitHub blob exactly; imported local copy of relevant Block/Bottleneck/Net/ch definitions transcribed from the V6 R6 snapshot (not full file, subset SHA-256 da74c94bf5e675f3f4d6e71bdb7bada777a9a371485e4c6b5244f096a45272e8). Independent full checkout replay is still required. Aggregate JSON transcribed from executed output; no private data or weights in PR.

| Arm | Mean Dice | Delta vs stress (95% paired CI) |
|---|---:|---:|
| Original clean | .450136 | descriptive only |
| Stressed no action | .319558 | reference |
| Known gain inverse | .390413 | +.070855 [.024207,.116444] |
| Known shift inverse | .348964 | +.029406 [.015431,.046145] |
| Known joint inverse | .452065 | +.132507 [.076541,.185548] |
| Blind robust intensity/alignment control | .363863 | +.044305 [.002439,.085050] |
| GT-selected oracle | .481799 | +.162241 [.122638,.203291] |
| Blind control on clean | .336855 | vs original clean -.113280 [-.155766,-.070832] |

D0 PASS_SCREEN_ONLY (29/32 oracle gains >=.02). Known inverse and GT oracle have privileged information; they are not deployable methods. Ordinary blind control improves average synthetic stress but causes unacceptable clean degradation and harm (5/32 stress losses >.02, one-sided upper95 .300842). It is not the proposed novel mechanism. No full S3/S4 ensemble/B7/A2 matched comparison, no external validation. This supports investigating benefit identification, not claiming that correction already works or that a new selector will work. G0-G9 not accepted.

## Reproduce privately
From a clean checkout of this branch, with lawful input archives outside Git:
```bash
python research/v8_protocol/diagnostic.py --pilot /private/onco_v6_ispy2_pilot.zip --weights /private/S3_checkpoints.zip --out /private/D0.json
```
Use the script with assertions enabled (no python -O). Record Python/PyTorch/numpy/pandas/scipy versions, hardware, discrepancy and output hashes. Recheck source DUA and patient split independently. Original mask endpoint is reference-grid pilot Dice, not native clinical segmentation.

## Next decision
1. Recover local V7 if any; finish dated adversarial novelty matrix and formal non-identifiability / feasible nuisance analysis before implementing a candidate.
2. Test whether a label-free physically constrained benefit-identification rule is non-equivalent to standard minimax, robust registration, risk control and previous RECOVER-Guard. Require a matched ordinary robust comparator and falsifying phantoms; do not call this novel without evidence.
3. Obtain full lawful development sample and exact full ensemble/RG/B7/A2 controls (AMBL archive currently unavailable in this run; AMBL is development-exposed). G3 must demonstrate headroom against strongest comparator before training; if no headroom pivot candidate generation or stop. Do not use held-out data for search.
4. Power and freeze confirmatory endpoints, cohort, nuisance conditions, statistical plan and thresholds. Preserve candidate external Yunnan untouched until eligible and authorized. If unavailable or underpowered, report BLOCKED/INCONCLUSIVE, not GO.
5. Maximum two distinct primary prototypes, then pivot to temporal acquisition if feasible, or a scientifically justified negative/limits study. All G0-G9 required for scientific GO; see PROTOCOL.md and gate_ledger.json.

The numeric targets are proposed owner-review margins, not clinical MCIDs or a guarantee of journal acceptance. Full literature review and clinical relevance validation remain unfinished.
