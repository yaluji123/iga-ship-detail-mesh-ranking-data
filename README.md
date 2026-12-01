# Ship structural detail shape optimization and mesh ranking data

Version 1.0.0. Replication inputs and numerical records for *Mesh-sensitive stress ranking in isogeometric shape optimization of ship structural details*.

Numerical replication data and supporting code for a neural multifidelity isogeometric contour search and mesh-dependent stress ranking in a reinforced hatch corner and reconstructed side transition bracket. The archive includes baseline training fields and regional-kernel comparisons, matching-station IGA and Abaqus stress readouts, frozen equal-mass bracket searches, fixed-pool choice penalties, recovery-offset sensitivity and final figure artwork. The equal-mass coarse-target comparison changes only the proposed use of a second predicted grid, with the downstream decision rules shared. Reported comparisons are limited to the investigated contours, load settings, and discrete verification meshes.

## Contents

| Location | Content |
|---|---|
| baseline/ | Benchmark inputs, signed stress training fields, archived searches, independent checks, regional kernels and the associated research code |
| revision/ | Frozen hatch contour coordinates, 24 IGA and 16 Abaqus responses on common physical stations, controlled bracket search trajectories and 32 independent check records |
| postreview/ | Fixed-pool choices, rank reversals and matched offset sensitivity, with replay steps |
| figures/manuscript/ | Seven vector figure files, numbered as in the manuscript |
| SHA256SUMS | SHA-256 identity of every released repository file except the manifest itself |

## Research verification

Use a clean extracted copy with Python 3.12 and NumPy/SciPy for numerical replay.
From the repository root:

    python -I -B scripts/verify_release.py
    python -I -B baseline/base/scripts/verify_release.py
    python -I -B baseline/dual_grid/scripts/verify_supplement.py --base-data baseline/base/data
    python -I -B revision/replay.py
    python -I -B postreview/replay.py

The root verifier checks every released file and does not run finite element solvers.
The numerical scripts reproduce the archived comparisons. The model documentation
in baseline/base/model and baseline/dual_grid/model describes the training and
solver workflows separately. Live Abaqus databases remain with the analysis inputs.

## Interpreting the results

A negative neural-minus-kernel difference favours the complete neural search.
Its median peak difference against the full regional kernel was −0.57 MPa at the
10 mm hatch check and +0.31 MPa at the 7 mm bracket check. In the bracket,
23 of 26 native rank reversals persisted when the same 336 probes were used.
In the separate equal-mass pool, the 18 mm choice under half equipment load was
6.01 MPa above the lowest 7 mm peak in the pool.
Adding the second predicted grid only during coarse proposal scoring changed
five of eight returned contours and gave a zero median difference at 7 mm.

The comparative unit is a case, load and seed pair. The 7 mm analysis is the
withheld numerical check in the controlled bracket study. Shared online solve
counts and offline training costs are distinct. The hatch and bracket models are
numerical reconstructions based on published engineering benchmark descriptions.

## Citation and rights

See [CITATION.cff](CITATION.cff) and the [1.0.0 release](https://github.com/yaluji123/iga-ship-detail-mesh-ranking-data/releases/tag/v1.0.0)
for the version-specific archive. See [LICENSE](LICENSE) for the terms of reuse.
