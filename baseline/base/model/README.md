# Repeating an optimization with the IGA solvers

The example starts from the archived IGA training observations, fits a new neural model for the selected detail, searches for a feasible shape and solves for its stress on an independent mesh. The default comparison runs the regional neural optimizer and conditioned target Kriging. Each method receives six coarse and four fine evaluations, one shared verification start and a finalist allocation. The independent assessment takes place after each method has returned its shape.

## Run one comparison

Use Python 3.12 in a virtual environment. From the top of the dataset run the following commands. The output path must be new.

```console
python -m pip install -r model/requirements.txt
python -I -B model/replay.py --case bracket --output ../bracket_run.json
python -I -B model/replay.py --case hatch_flex --output ../hatch_run.json
```

All tensor operations in these two examples run on the CPU. The release was checked with Python 3.12.3, NumPy 1.26.4, SciPy 1.13.1 and PyTorch 2.11.0+cu128 on Windows. BLAS and PyTorch thread counts are set to one. The local build suffix of PyTorch identifies the installed wheel. Numerical optimization paths can depend on the linear algebra libraries and their versions.

The default seed is 8581. The launcher also accepts 8737 and 8923 from the same archived comparison. Select one of the six named tasks for that detail with `--task`. For the bracket, combine `light`, `nominal` or `high` with `_mass_0.95` or `_mass_1.05`. For the hatch, combine the same three load names with `_clearance` or `_larger_aperture`. To fit the local stress profile extension use `--arm profile`. That arm runs the neural optimizer alone and uses the original station coordinates in the profile archive.

## Inputs and model

| Item | Side transition bracket | Hatch corner |
|---|---|---|
| Geometry inputs | 4 normalized dimensions and shape ratios | 7 normalized opening and rational curve controls |
| Coarse signed field for each of two unit loads | 1,008 stress component values | 659 axial stress values |
| Regional responses | 8 locations on upper and lower arcs and toes | 5 opening edge, fillet and interface regions |
| Grids used in search, in mm | 72 coarse, 18 fine, 9 verification | 64 coarse, 26 fine, 12 verification |
| Independent assessment in the launcher | 7 mm, 33 points per knot span | 10 mm, 33 points per knot span |

Each case trains on 96 coarse geometries with field and shape derivative observations. A two-hidden-layer SiLU network predicts 12 coefficients that reconstruct the signed stress field for each geometry. A second network learns the fine-minus-coarse discrepancy from 20 paired geometries. The former uses 260 epochs and the latter 180 epochs. The fine model includes a pairwise ordering loss. For this comparison the regional model uses 44 verification-labeled geometries and 24 additional archived coarse observations support online conditioning. These labels overlap across stages; the counts describe their uses.

The regional model estimates correlated fine and verification errors for the physical regions. It combines stresses at each load vertex before taking the controlling regional peak. This preserves the possibility that another region governs as a contour changes. Samples from the updated distribution guide the search for candidate control points and selection for fine and verification solves. The archive-conditioned Kriging arm receives the same online solves. The search code checks the identities of the coarse, paired and verification input archives.

The geometry, IGA assembly and equilibrium checks are part of this example. Input arrays reside in `../data/bracket_span_20261129/archives` and `../data/flex_hatch_20261129/archives`. Verification labels, excluded geometries, regional fields and optional profile fields are read from `../data/support_search_20261130`, `../data/target_ranking_20261129`, `../data/regional_search_20261130` and `../data/profile_transfer_20261130`. Independent benchmark stresses are read only after returning and re-solving each shape.

## Outputs

The requested JSON contains the training settings, acquisition history, new IGA evaluations, selected shape and returned stress at the search verification spacing. A second file ending in `_independent.json` records the returned control parameters, independent IGA peak, archived peak for the same method and task, signed difference in MPa and relative equilibrium error. A difference can reflect a change of selected shape as well as a change in stress recovery. The independent mesh is separate from the verification mesh used to decide whether to retain the start. The release-wide numerical tables summarize all manuscript runs.

### Example results

These results were obtained by copying the model and required inputs to a separate temporary directory, clearing the project import path, training the models from the archived fields and issuing fresh IGA solves. Each of the four final peak values matched its stored reference at full reported precision in the tested environment. The example exercises one of the six tasks per case, using seed 8581.

| Case and condition | Independent spacing | Regional neural peak (MPa) | Kriging peak (MPa) |
|---|---:|---:|---:|
| Side transition bracket, light envelope, mass limit 0.95 | 7 mm | 170.850985 | 171.396091 |
| Hatch corner, light envelope, minimum opening ratio 1.00 | 10 mm | 196.813968 | 197.078985 |

## Source

The research modules come from revision `f86de591bc58899cda5bb05466f942c6b4a3484b`. The optimizer is in `aitools/ship_shape_bench/neural_shape.py`, the signed field models are in `neural_field.py` and the regional uncertainty model is in `regional_verification.py`. The two IGA models are in `bracket_iga.py` and `aitools/iga_hatch_opt/bm1.py`. Of the 31 project modules, 28 are copied in full. Three retain the original definitions needed for these cases: the Kriging routines in `iga_shape_opt/paired.py`, the hatch tasks and JSON writer in `iga_hatch_opt/__main__.py`, and the hatch geometry and task helpers in `iga_hatch_opt/search.py`. The launcher and independent comparison are release utilities. Abaqus verification inputs and archived results elsewhere in the package concern separate finite element comparisons.
