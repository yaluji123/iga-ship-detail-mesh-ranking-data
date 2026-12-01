"""Compare fine-promotion rules on identical-mass bracket geometries."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .equal_mass_search import EqualMassBenchmark, design_pool, search_equal_mass
from .fixed_load_search import run_fixed_load
from .neural_shape import KERNEL_FULL, REGIONAL_POOL
from .regret_acquisition import FineDrawAcquisition, RegretPromotionAcquisition


NEURAL_EI = "neural_regional_ei128"
NEURAL_REGRET = "neural_regional_regret128"
METHODS = (NEURAL_EI, NEURAL_REGRET, KERNEL_FULL)
ACQUISITIONS = {NEURAL_EI: FineDrawAcquisition, NEURAL_REGRET: RegretPromotionAcquisition,
                KERNEL_FULL: FineDrawAcquisition}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def collect_exclusions(data, output):
    case = data / "equal_mass_followup_20261130"
    pool_file = case / "candidate_pool.json"
    saved = json.loads(pool_file.read_text(encoding="utf-8-sig"))
    history = [np.asarray(row["normalized"], dtype=float) for row in saved["pool"]]
    sources = [pool_file]
    for folder in (case / "matched_live", data / "promotion_followup_20261130"):
        for path in sorted(folder.glob("C_*.npz")):
            with np.load(path, allow_pickle=False) as z:
                history.append(z["x"])
            sources.append(path)
    if not history or any(x.shape != (4,) or not np.isfinite(x).all() for x in history):
        raise ValueError("Invalid historical bracket geometry.")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    x = np.unique(np.round(history, 10), axis=0)
    np.savez_compressed(output, x=x)
    output.with_suffix(".json").write_text(json.dumps(
        {"shape_count": len(x), "files": {p.relative_to(data).as_posix(): digest(p) for p in sources},
         "exclusion_sha256": digest(output)}, indent=2) + "\n", encoding="utf-8")
    return output


def search(benchmark, task, fields, solvers, pool, reference_cache, seed, method, **kwargs):
    parent = KERNEL_FULL if method == KERNEL_FULL else REGIONAL_POOL
    result = search_equal_mass(benchmark, task, fields, solvers, pool, reference_cache, seed, parent,
                               regional_acquisition_type=ACQUISITIONS[method], **kwargs)
    return {**result, "method": method}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fixed-archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, action="append", required=True)
    p.add_argument("--protocol-only", action="store_true")
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    excluded = collect_exclusions(args.data, args.output.with_suffix(".excluded.npz"))
    run_fixed_load(args.data, args.fixed_archive, args.output, seeds=args.seed, limits=(.95,),
                   benchmark_factory=EqualMassBenchmark, pool_factory=design_pool,
                   search=search, methods=METHODS, protocol_only=args.protocol_only,
                   extra_exclusions=(excluded,), extra_sources=tuple(
                       Path(__file__).with_name(n) for n in ("rank_regret.py", "regret_acquisition.py")))


if __name__ == "__main__":
    main()
