"""Freeze a same-budget dual-grid signed bracket campaign."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .dense_support import DenseSupportCorrection, native_support_gaps
from .equal_mass_regret_campaign import collect_exclusions
from .equal_mass_search import EqualMassBenchmark, design_pool, search_equal_mass
from .fixed_load_search import run_fixed_load, write_json
from .neural_shape import KERNEL_FULL, REGIONAL_POOL
from .signed_conditioning import SignedConditioning
from .signed_transfer_screen import digest, get_train

import torch


NEURAL_DUAL = "neural_dual_signed"
KERNEL_DUAL = "kernel_dual_signed_shared_coarse"
NEURAL_SINGLE = "neural_single_objective"
FULL_KERNEL = "kernel_dual_signed_full"
METHODS = (NEURAL_DUAL, KERNEL_DUAL, NEURAL_SINGLE, FULL_KERNEL)
JOINT_PROPOSAL = "neural_dual_joint_proposal"
KERNEL_PROPOSAL = "kernel_dual_joint_proposal_shared_coarse"
KERNEL_FULL_PROPOSAL = "kernel_dual_joint_proposal_full"
PROPOSAL_METHODS = (JOINT_PROPOSAL, NEURAL_DUAL, KERNEL_PROPOSAL, KERNEL_FULL_PROPOSAL)
STARTED_GRID = 9.
SECONDARY_GRID = 8.
DUAL_FORMULA = "observed R9 start + max(predicted R9 change from start, predicted R8 change from start)"
SINGLE_FORMULA = "observed R9 start + predicted R9 change from start"


def verified_secondary(path, data, expected_x, shape):
    source_files = {
        "bracket_coarse_archive.npz": data / "bracket_span_20261129/archives/bracket_coarse_archive.npz",
        "bracket_separated_regions.npz": data / "regional_search_20261130/bracket_separated_regions.npz",
        "bracket_mesh_pair.npz": data / "paired_verification_20261130/bracket_mesh_pair.npz",
    }
    manifest = path / "summary.json"
    protocol = path / "protocol.json"
    bank = path / "secondary_signed_standard.npz"
    if not manifest.is_file():
        raise ValueError("The physical 8 mm archive must finish before fitting.")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    setup = json.loads(protocol.read_text(encoding="utf-8"))
    if (setup["grid_mm"] != SECONDARY_GRID or setup["span_points"] != 33
            or setup["input_sha256"] != {name: digest(p) for name, p in source_files.items()}
            or digest(protocol) != meta["manifest_sha256"] or digest(bank) != meta["standard_file_sha256"]
            or meta["verified_rows"] != len(expected_x)):
        raise ValueError("The 8 mm bank does not bind to the frozen bracket archive and probes.")
    paths = tuple(path / f"row_{i:02}.npz" for i in range(len(expected_x)))
    if {p.name: digest(p) for p in paths} != meta["row_sha256"]:
        raise ValueError("A signed 8 mm source row differs from the completed manifest.")
    with np.load(bank, allow_pickle=False) as z:
        raw = z["signed_standard_MPa"]
        if (float(z["spacing_mm"]) != SECONDARY_GRID or not np.array_equal(z["x"], expected_x)
                or raw.shape != (len(expected_x), 2, shape[-2]*3) or not np.isfinite(raw).all()
                or not np.array_equal(z["fixed_loads"], np.array([[[1., 1.]], [[1., .5]]]))):
            raise ValueError("The secondary field does not match the primary geometries and probes.")
        arrays = raw.reshape(shape)
    # Row-to-bank equality is also established by native_support_gaps below.
    return arrays, paths, manifest


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fixed-archive", type=Path, required=True)
    p.add_argument("--secondary-archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, action="append", required=True)
    p.add_argument("--protocol-only", action="store_true")
    p.add_argument("--coarse-proposal-ablation", action="store_true",
                   help="Compare joint signed coarse proposals against inherited regional proposals.")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    x, fields, sizes, _ = get_train(args.data)
    second, native8, manifest = verified_secondary(args.secondary_archive, args.data, x, fields[2].shape)
    r9 = args.data / "design_value_review_20261130/vertices/fields"
    native9 = tuple(r9 / f"row_{i:02}.npz" for i in range(len(x)))
    gaps = (native_support_gaps(native9, x, fields[2], sizes), native_support_gaps(native8, x, second, sizes))
    exclusions = collect_exclusions(args.data, args.output.with_suffix(".excluded.npz"))
    methods = {}
    run_methods = PROPOSAL_METHODS if args.coarse_proposal_ablation else METHODS
    joint_proposal_methods = {JOINT_PROPOSAL, KERNEL_PROPOSAL, KERNEL_FULL_PROPOSAL}
    full_kernel_method = KERNEL_FULL_PROPOSAL if args.coarse_proposal_ablation else FULL_KERNEL
    sources = tuple(Path(__file__).with_name(name) for name in (
        "dual_grid_acquisition.py", "signed_conditioning.py", "signed_load_transfer.py", "dense_support.py",
        "signed_transfer_screen.py", "equal_mass_regret_campaign.py",
    ))
    if args.coarse_proposal_ablation:
        sources += tuple(Path(__file__).with_name(name) for name in (
            "dual_coarse_acquisition.py", "differentiable_dual_prediction.py",
        ))
    inputs = {"8mm_archive_manifest": manifest,
              **{f"9mm_dense_{f.name}": f for f in native9}}
    study = {
        "selection_objectives": {m: SINGLE_FORMULA if m == NEURAL_SINGLE else DUAL_FORMULA for m in run_methods},
        "primary_scoring_grid_mm": 7.,
        "target_prediction_grids_mm": [STARTED_GRID, SECONDARY_GRID],
        "held_out_observations": "actual 8 mm and 7 mm stresses of every new returned design; 8 mm appears only in archived training",
        "live_verification_grids_mm": [STARTED_GRID],
        "eight_mm_start": "prediction conditioned on actual start F, with no live 8 mm solve",
        "reference_budget": "six C including start; four F including start; shared actual R9 start; one R9 finalist per method",
        "draw_count": 128,
        "training_geometries": len(x),
        "training_targets": ["F18 signed", "R9 signed", "R8 signed", "9 and 8 mm dense regional corrections"],
        "training_dimensions": {"fine_and_verification_geometry_folds": 5, "minimum_holdout_buffer_mm": 9.},
        "preregistered_comparisons": (
            [[JOINT_PROPOSAL, m] for m in run_methods if m != JOINT_PROPOSAL]
            if args.coarse_proposal_ablation else [[NEURAL_DUAL, m] for m in METHODS if m != NEURAL_DUAL]),
        "same_budget_accounting": "match IGA calls by mesh. Offline recovery and training are recorded as distinct costs.",
    }
    if args.coarse_proposal_ablation:
        study["coarse_proposal_objectives"] = {
            m: ("joint signed prediction using common random draws over both prospective meshes"
                if m in joint_proposal_methods else "inherited regional predictor on the live verification grid")
            for m in run_methods
        }
        study["coarse_reparameterized_draws"] = 32

    def configure():
        from .dual_grid_acquisition import make_dual_grid_acquisition

        started = perf_counter()
        fit = {name: SignedConditioning.fit(x, *fields, secondary=second, method=name)
               for name in ("neural", "kernel")}
        train_input = fit["neural"].base.train_input
        if not np.allclose(train_input.numpy(), fit["kernel"].base.train_input.numpy(), rtol=0., atol=1.e-10):
            raise ValueError("Both signed predictors must use the same coarse stress coordinates.")
        gap9, gap8 = [DenseSupportCorrection(train_input, labels, fit_neural=False) for labels in gaps]
        for method in run_methods:
            name = "neural" if method.startswith("neural") else "kernel"
            if method in joint_proposal_methods:
                from .differentiable_dual_prediction import DifferentiableDualPrediction
                from .dual_coarse_acquisition import make_dual_coarse_acquisition

                proposal = DifferentiableDualPrediction(fit[name], gap9, gap8, sizes)
                methods[method] = make_dual_coarse_acquisition(fit[name], sizes, dual_grid=True,
                                                              support9=gap9, support8=gap8, draws=128,
                                                              coarse_with_joint_predictor=True, prediction=proposal)
            else:
                methods[method] = make_dual_grid_acquisition(fit[name], sizes, dual_grid=method != NEURAL_SINGLE,
                                                            support9=gap9, support8=gap8, draws=128)
        write_json(args.output / "signed_training.json", {
            "fit_and_calibration_seconds": perf_counter() - started,
            "source_geometry_count": len(x), "prospective_meshes_mm": [9., 8.],
            "geometrically_folded_residual_fit_sizes": {
                name: [{"training": len(a), "validation": len(b)} for a, b in model.calibration_folds]
                for name, model in fit.items()
            },
        })

    def search(benchmark, task, fields_, solvers, pool, reference_cache, seed, name, **kwargs):
        if not methods:
            configure()
        parent = KERNEL_FULL if name == full_kernel_method else REGIONAL_POOL
        result = search_equal_mass(benchmark, task, fields_, solvers, pool, reference_cache, seed, parent,
                                   regional_acquisition_type=methods[name], **kwargs)
        return {**result, "method": name}

    run_fixed_load(args.data, args.fixed_archive, args.output, seeds=args.seed, limits=(.95,),
                   benchmark_factory=EqualMassBenchmark, pool_factory=design_pool, search=search,
                   extra_exclusions=(exclusions,), methods=run_methods, protocol_only=args.protocol_only,
                   extra_sources=sources, extra_inputs=inputs, study=study,
                   ranker_aliases={full_kernel_method: KERNEL_FULL})


if __name__ == "__main__":
    main()
