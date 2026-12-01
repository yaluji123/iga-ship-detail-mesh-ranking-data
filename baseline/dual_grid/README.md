# Dual-grid signed-stress selection for ship bracket optimization

This candidate supplements the existing Paper 5 numerical dataset. It contains the completed 8 mm training archive, an outer geometry-fold report and two completed matched-budget studies of the side transition bracket. A broader campaign can be added after its decisions and independent checks are complete.

## Contents and computational scope

| Location | Contents |
|---|---|
| `data/secondary_8mm/` | All 44 original 8 mm signed stress rows, compact 336-standard-probe array, original acquisition protocol and manifest, and the earlier native regional peaks used for numerical checks |
| `data/fixed_load/` | 44 existing bracket geometries at two fixed load ratios with 72/18 mm standard probe features and native 9 mm target peaks |
| `data/held_geometry_folds/` | Five outer geometry folds, signs and pair counts, measured 9/8 mm peaks by load and maximum physical contour distances |
| `studies/matched_three_seeds/` | Seeds 12713, 13001 and 13309 for the dual-grid fine-promotion experiment. Twenty-four arms and 48 independent mesh results |
| `studies/joint_coarse_pilot_13621/` | The first joint coarse proposal experiment with seed 13621. Eight arms and 16 independent mesh results |
| `model/` | Provenance-checked research Python modules for the two reported variants and comparison tools |
| `BASE_DATA.csv` | Checksums and relative file paths of numerical inputs inherited from the prior base dataset |
| `SOURCE_FILES.csv` | Source identifiers, original SHA-256 checksums and any representation changes made during packaging |
| `SHA256SUMS` | Byte-exact checksums for every file in this candidate except the checksum list itself |

Coordinates in the archives are normalized CAD design variables. Stress components are signed plane stresses in MPa, ordered as xx, yy and xy at each physical probe. Each row contains the two elementary loads, hydrostatic pressure followed by equipment pressure. Superpose the two signed fields at each probe before reducing with von Mises. The two live tasks use coefficient pairs (1, 1) and (1, 0.5). The latter holds hydrostatic pressure constant and halves the equipment contribution. The reported force balance values are relative errors.

Each live arm has six coarse 72 mm and four fine 18 mm solves including its common starting shape, one shared 9 mm starting calculation and one 9 mm finalist. A finalist is returned according to the stated 9 mm acceptance rule. Independent stress records follow the actual returned CAD contours. The 8 mm field archive contributes to model training and its independent checks use new returned shapes. The 7 mm resolution remains outside selection and is the primary endpoint. The 13621 run serves as a one-seed witness, with its two load tasks sharing a training seed.

## Verify the package

Use Python 3.12, NumPy and SciPy. From the extracted supplement, run

~~~console
python -I -B scripts/verify_supplement.py
~~~

The check hashes the payload, recovers all 1,056 earlier R8 regional labels and 704 fixed-load R8 labels from raw signed fields, verifies the outer folds and measured order denominators, and reproduces the two sets of seed-paired comparisons. It uses only archived records and CAD formulas.

Pass `--base-data PATH` to check the inherited files against the previous release's `data/` directory. Those files provide the 72/18 mm fit data, the original 9 mm fields and the existing geometry and exclusion archives. All 44 R9 signed-field rows needed for refitting are listed in the checksum table.

## Refit the held-geometry predictor

The archived fold file preserves the splits and aggregate error statistics. It stores the measured native peaks separately as arrays. Numerical refitting is the way to reproduce forecast errors, using the snapshot specified in `MODEL_REVISIONS.json`. Use Python 3.12 with NumPy, SciPy and PyTorch. From `model/promotion`, supply the prior release's `data/` directory, this supplement's `data/secondary_8mm/` and an unused JSON output path to this module.

~~~console
python -B -m aitools.ship_shape_bench.validate_dual_archive --help
~~~

For rerunning online optimization, select the archived code revision for the desired method group and examine `dual_grid_campaign --help` under that same source tree. It accepts the base data directory, the packaged fixed-load and secondary archives and an explicit new output path. The shared start and current exclusion evidence are in the studies. Historical exclusions depend on the input directory, and the source records and packaged exact exclusions allow comparisons to be audited independently of reenacting search.

## Added studies

The core regional control comparison includes 108 arms over both ship details and 162 independent grid records. Its normal source-based verifier uses the five additional legacy hatch files recorded in BASE_DATA.csv. The 13621 fine-set mechanism study checks the four F geometries in each of two already frozen neural arms. These 16 post-search records measure the best point in the paid-for fine set and the loss of the selected return relative to that set.

Run the same verification command with the prior release data directory to recalculate all core results. The archive checksum covers every study when the previous release is unavailable. The fine-set check uses the packaged frozen and independent files.

The three-seed joint coarse proposal study adds all 48 final 8/7 mm results. Its paired scores compare the predeclared methods without removing any seed or load case.

The common-start appendix verifies the manuscript reductions from the independent stresses of the common feasible shapes at 10 and 7 mm. The checker matches each archived start to the six frozen task records per detail and recomputes start-minus-returned-stress medians over all 18 paired conditions. The archived generator is provided in the promotion source tree.
