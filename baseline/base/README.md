# Neural Bayesian shape optimization of ship details with regional isogeometric stress transfer

Replication data and research code for two local ship details, a hatch corner with a minimum opening area and a reconstructed side transition bracket with an upper limit on added mass. This archive records the shapes returned by competing optimizers, the stresses obtained by independent checks and the geometric cost of those changes.

## Start here

Extract the entire archive into an empty directory. From the directory containing this README, run the following command with Python 3.9 or newer. Verification uses the standard library and reads the files without modifying them.

~~~console
python -I -B scripts/verify_release.py
~~~

The checker verifies all listed SHA-256 hashes, matches records by case, seed, task and campaign, reconstructs the paper's main matched comparisons and checks the bracket selection tests in Appendix C. A successful run prints a JSON report. For a fresh neural model fit, a constrained shape search and an independent IGA solve, follow [the model instructions](model/README.md). Save new output outside the extracted archive to keep its inventory intact.

## Contents

| Directory or file | What it provides |
|---|---|
| data/ | Archived training observations, paired searches, geometry constraints, verification and sensitivity studies |
| figures/ | The manuscript's individual figure panels and their underlying plotting records |
| model/ | The neural optimizer, conditioned Kriging comparator, IGA solvers, dependencies and executable examples |
| scripts/verify_release.py | Record-level numerical checks and archive integrity verification |
| ARRAYS.csv | Fields, dimensions and storage types of the indexed numeric arrays |
| SOURCE_FILES.csv | Source-file catalogue |
| SHA256SUMS | SHA-256 digest for every file in this version except the checksum list itself |

## Reading the results

The main comparison has twelve paired training and search seeds and six load and geometry conditions per detail. Conditions under a seed share a model. Each online search uses six coarse and four fine IGA evaluations including the starting shape, a shared verified start and one finalist verification. Separate independent meshes assess the returned shapes. Offline training and derivative work and total elapsed time are distinct from the matched online solve counts.

A negative neural-minus-Kriging stress difference favors the neural search. On the hatch 10 mm mesh the median is −0.57 MPa and 69 of 72 pairs favor the neural method. The bracket medians are −1.11 MPa at 8 mm and −0.80 MPa at 7 mm, with 51 and 50 lower results. The two bracket checks reuse the same geometries. Eleven of the 72 pairs change order between them. The hatch retains at least as much clear opening in 62 stress-improving pairs. The bracket uses equal or less added mass while reducing stress on both checks in 22 pairs.

Appendix C asks a separate question about promotion from a fixed bracket candidate pool. The regional kernel selects the 7 mm minimum in eight of eight pool and load combinations. The regional neural model selects it in 20 of 24 choices with three fits on the same eight combinations. The four equal-mass one-round comparisons use the regional kernel and direct coarse screening. These comparisons identify the methods and populations to which each result applies.

All stress values are in MPa unless the indexed field specifies another unit. Openings are quarter-model areas in mm². Added bracket material is measured in kg. The studies concern the local geometry, constraints, loading and numerical models documented in the paper.

