"""Recover signed 8 mm verification fields on the validated bracket archive."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .bracket_geometry import fillets, physical
from .multifidelity_data import evaluate, load_archive, solver
from .stress_regions import BRACKET_REGIONS, probe_sizes, recovered_region_peaks
from .target_data import TARGET_POINTS


FIXED_LOADS = np.array([[[1., 1.]], [[1., .5]]])


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    base = args.data / "bracket_span_20261129/archives/bracket_coarse_archive.npz"
    labels = args.data / "regional_search_20261130/bracket_separated_regions.npz"
    paired = args.data / "paired_verification_20261130/bracket_mesh_pair.npz"
    source = load_archive(base)
    r = load_archive(labels)
    p = load_archive(paired)
    if (digest(base) != str(r["source_sha256"]) or digest(labels) != str(p["regional_sha256"])
            or not np.array_equal(p["x"], r["x"]) or not np.array_equal(p["loads"], r["loads"])
            or not np.array_equal(p["grids_mm"], [9., 8.]) or tuple(p["names"]) != BRACKET_REGIONS):
        raise ValueError("Use the same bracket geometry and frozen paired grids.")
    paths = (base, labels, paired)
    code = tuple(Path(__file__).with_name(n) for n in
                 ("build_secondary_signed_archive.py", "bracket_iga.py", "bracket_geometry.py", "stress_regions.py",
                  "multifidelity_data.py", "target_data.py"))
    protocol = {"grid_mm": 8., "shape_count": len(r["x"]), "span_points": TARGET_POINTS,
                "static_load_basis_coefficients": FIXED_LOADS.tolist(),
                "input_sha256": {p.name: digest(p) for p in paths},
                "source_sha256": {p.name: digest(p) for p in code}}
    stamp = args.output / "protocol.json"
    if args.resume:
        if json.loads(stamp.read_text(encoding="utf-8")) != protocol:
            raise ValueError("The existing archive was made with a different protocol.")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(stamp, protocol)
    model = solver("bracket", source, 8., dense=True)
    regular = probe_sizes("bracket", source)
    ids = np.arange(len(BRACKET_REGIONS))
    summary = {}
    known, fixed = [], []
    for i, x in enumerate(r["x"]):
        path = args.output / f"row_{i:02}.npz"
        if not path.exists():
            response, equilibrium = evaluate(model, x, span_points=TARGET_POINTS)
            reference = recovered_region_peaks(model, x, response, TARGET_POINTS, r["loads"])
            sites = recovered_region_peaks(model, x, response, TARGET_POINTS, FIXED_LOADS)
            counts = list(map(len, model.span_paths(fillets(physical(x)), TARGET_POINTS).values()))
            region_id = np.r_[np.repeat(ids, regular), np.repeat(ids, counts)].astype(np.uint8)
            if response.recovered_stress.shape != (2, 3 * len(region_id)):
                raise ValueError("The archived signed field has an invalid regional path layout.")
            if not np.allclose(reference, p["secondary_region_MPa"][i], rtol=0., atol=1.e-7):
                raise ValueError("Re-evaluation differs from the archived secondary peak.")
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, row=i, x=x, n_regular=sum(regular), region_id=region_id,
                                    signed_probe_mpa=response.recovered_stress, stress=response.stress,
                                    fixed_region_MPa=sites, original_region_MPa=reference, equilibrium=equilibrium)
            temp.replace(path)
        row = load_archive(path)
        if (int(row["row"]) != i or not np.array_equal(row["x"], x)
                or not np.allclose(row["original_region_MPa"], p["secondary_region_MPa"][i], rtol=0., atol=1.e-7)
                or not np.array_equal(row["signed_probe_mpa"][:, :row["stress"].shape[-1]], row["stress"])):
            raise ValueError("Stored secondary fields do not match the supported grid or geometry.")
        known.append(row["stress"])
        fixed.append(row["fixed_region_MPa"])
        summary[path.name] = digest(path)
        print(i + 1, len(r["x"]), float(np.max(row["fixed_region_MPa"])), flush=True)
    target = args.output / "secondary_signed_standard.npz"
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, x=r["x"], names=r["names"], spacing_mm=8., fixed_loads=FIXED_LOADS,
                            fixed_region_MPa=np.stack(fixed), signed_standard_MPa=np.stack(known))
    tmp.replace(target)
    write_json(args.output / "summary.json", {"verified_rows": len(known), "row_sha256": summary,
                                             "manifest_sha256": digest(stamp), "standard_file_sha256": digest(target)})


if __name__ == "__main__":
    main()
