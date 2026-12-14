# ONCO-ADAPT same-phase new-mask pilot: held-out negative-residual local motion correction

Pinned ONCO-ADAPT V5.2 source dc077b57d4b1a8e901f2788e4746b86fff0a322b. No source patch, no checkpoint fit, no patient list in this bundle. For frozen model setup, use the separate RG_seq reproduction checkpoint. Staging uses previously opened public AMBL via the CERN Zenodo endpoint in the local fusion checkpoint. No fresh cohort opened.

## Comparison
Run the original four candidate generator actions and original RG_seq mask. From the same RG-corrected early volume, produce genuinely new images with three optional local residual warps. Common-random-number (shared channel dropout) comparisons use exactly the same three frozen networks, thresholds, and number of draws for each image; keep the original RG_seq output alongside the matched RG rerun so the coupling change is visible.
- Symmetric robust local gradient fit, centered local intercept, 9 mm smoothing and 2.5 mm residual displacement bound.
- One-sided version downweights positive log residuals more strongly as possible enhancement.
- Validated variant uses a deterministic spatial checkerboard for fitting and attenuates corrections where the separate checkerboard's negative residual loss does not improve. Spatial neighbors are correlated; this is a heuristic, not statistical coverage or a clinical safeguard.
- Compare untouched input and a predeclared smooth nonrigid perturbation with pointwise magnitude below 4 mm applied only to the early frame; native reference unchanged. Test on first four complete eligible previously used public AMBL pairs in the fixed archive prefix. This is a convenience development sample, not a holdout. Use `run.py --phantom` for a synthetic integration case, and `geometry_stress.py` for known-geometry texture scenes.

Before the real scores, the pilot continuation criterion was a gain of at least 0.02 mean Dice versus matched RG on synthetic motion, a gain over the symmetric same-information comparator, wins in at least three of four cases, and no mean loss over 0.01 clean. Passing this would warrant a larger evaluation, not publication or a novel-method claim. No re-tuning on this pilot reported as confirmation.

## Prior-art boundary
- [De-enhancing DCE breast MRI for robust registration](https://pmc.ncbi.nlm.nih.gov/articles/PMC2847185/) explicitly models enhancement and uses it to correct the registration objective. Related in mechanism, despite different model/solver.
- [4D PCA-based registration in DCE breast MRI](https://pmc.ncbi.nlm.nih.gov/articles/PMC9880129/) addresses motion with all temporal phases; not an equal-two-frame comparator here.
- [Motion correction and perfusion parameter estimation](https://pubmed.ncbi.nlm.nih.gov/22086390/) quantifies registration effects on DCE outputs.
- The new feature explored here is the fit/check split in the negative residual objective after the existing frozen pipeline. This does not establish priority or a distinct scientific contribution on its own. Synthetic motion is not evidence of naturally occurring patient motion or clinical safety.

## Result
All four pairs scored in both conditions. On simulated nonrigid motion, original RG_seq = 0.14089, matched RG = 0.13091, symmetric = 0.15828, one-sided = 0.13732, validated = 0.13454. The symmetric comparator improved +0.02737 vs matched RG and +0.01738 vs original RG, winning 2/4 with 2 ties against matched RG, while losing 0.01030 mean Dice clean vs matched RG. The proposed validated method improved only +0.00363 under motion, did not beat the simpler symmetric fit, and won 1/4 (3 ties) vs matched RG. Its count of reference-positive native voxels added outside the old union was 64, equal to matched RG; the symmetric fit recovered 324. This does not imply a net 260-voxel benefit across all decisions or clinical accuracy. Both proposed variants fail the continuation criterion.
In eight known-geometry texture scenes per enhancement level (0%, 30%, 80%), symmetric fitting reduced residual endpoint error from 1.817 mm unchanged to 0.576, 0.624 and 0.650 mm respectively, and was better than either asymmetric variant at each tested level. On the integration phantom, all three warps worsened segmentation under the artificial motion. Taken together these are exploratory results; do not add as a novelty claim or open a PR.
