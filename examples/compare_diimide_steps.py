"""Run the PBE exploration or the paired electronic-step convergence probes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from radiant import CNOptions
from radiant.core.transport import lowdin

from run_diimide import load_initial_conditions, run_mash


PBE_IC = Path(__file__).resolve().parents[1] / "initial_conditions" / "wigner_pbe_100.npz"
HARTREE_TIME_FS = .024188843265857
CN_TOLERANCE = 1e-9
CN_OPTIONS = CNOptions(tolerance=CN_TOLERANCE, energy_shift=-.14190177086616806,
                       anderson_regularization=min(1e-5, CN_TOLERANCE)**2)
SETUPS = {
    "explore": (("alpha20_dt0.4_n1", 20., .4, 1),),
    "equal-step": (("alpha80_dt0.4_n4", 80., .4, 4), ("alpha80_dt0.1_n1", 80., .1, 1)),
    "fixed-kappa": (("alpha20_dt0.4_n1", 20., .4, 1), ("alpha40_dt0.2_n1", 40., .2, 1),
                    ("alpha80_dt0.1_n1", 80., .1, 1)),
    "dt-halving": (("alpha20_dt0.4_n1", 20., .4, 1), ("alpha20_dt0.2_n1", 20., .2, 1)),
}


def torsion(positions):
    n1, n2, h1, h2 = positions
    axis = n2 - n1
    axis /= np.linalg.norm(axis)
    by_bond = np.array([h1 - n1, h2 - n2])
    perpendicular = by_bond - (by_bond @ axis)[:, None] * axis
    a, b = perpendicular / np.linalg.norm(perpendicular, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip(a @ b, -1., 1.)))


def commutator_norms(execution):
    norms = []
    for provider, state in zip(execution.providers, execution.states):
        inverse, half = lowdin(provider.overlap)
        density = state.density()
        fock_orth = inverse @ provider.fock(density) @ inverse
        density_orth = half @ density @ half
        norms.append(np.linalg.norm(fock_orth @ density_orth - density_orth @ fock_orth))
    return norms


def run_case(args, sample, initial, setup, blocks):
    name, alpha, dt, substeps = setup
    steps = blocks * round(.4 / dt)
    output = args.output / args.mode / name / f"trajectory_{sample + 1:03d}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    positions, velocities, spin, masses = initial
    records = []
    paired = args.mode != "explore"

    def record(run):
        energies = run.energies
        records.append(dict(time=run.time, positions=run.nuclei.positions.copy(), sz=run.method.spin[2],
                            total_energy=energies[run.active_state] + run.nuclei.kinetic_energy,
                            gap=energies[1] - energies[0], torsion_degrees=torsion(run.nuclei.positions),
                            commutator_norm=commutator_norms(run.execution) if paired else []))

    start = perf_counter()
    failure = None
    try:
        run_mash(positions, velocities, spin, masses=masses, xc="pbe", alpha=alpha, dt=dt, steps=steps,
                 n_substeps=substeps, options=CN_OPTIONS,
                 hop_tolerance=1e-4, frustrated_hop=args.frustrated_hop, output=output,
                 observe=record, oracle_output=output.with_suffix(".oracle.npz"), coupling=args.coupling)
    except (RuntimeError, ValueError) as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
    elapsed = perf_counter() - start
    with np.load(output, allow_pickle=False) as trajectory:
        accepted = int(trajectory["completed_steps"])
        events = trajectory["hop_events"] if "hop_events" in trajectory else []
    report = dict(setup=name, sample=sample, alpha=alpha, dt_au=dt, n_substeps=substeps,
                  alpha_dt_per_substep=alpha * dt / substeps, requested_steps=steps, completed_steps=accepted,
                  failure=failure, wall_seconds=elapsed, hop_outcomes=dict(Counter(e["outcome"] for e in events)))
    data = {key: np.array([row[key] for row in records]) for key in records[0]} if records else {}
    np.savez(output.with_suffix(".diagnostics.npz"), **data)
    if data:
        drift = data["total_energy"] - data["total_energy"][0]
        report.update(max_energy_drift_Ha=float(np.max(abs(drift))),
                      torsion_range_degrees=[float(data["torsion_degrees"].min()), float(data["torsion_degrees"].max())],
                      min_abs_gap_Ha=float(np.min(abs(data["gap"]))))
        if paired:
            report["max_commutator_norm_Ha"] = data["commutator_norm"].max(axis=0).tolist()
    print(f"{output}: {accepted}/{steps} steps", flush=True)
    return report, data


def compare(left, right, blocks):
    a, x = left
    b, y = right
    result = dict(left=a["setup"], right=b["setup"], completed=False)
    if not x or not y:
        return result
    stride_a, stride_b = round(.4 / a["dt_au"]), round(.4 / b["dt_au"])
    shared = min(len(x["time"][::stride_a]), len(y["time"][::stride_b]))
    xa, yb = slice(0, shared * stride_a, stride_a), slice(0, shared * stride_b, stride_b)
    np.testing.assert_allclose(x["time"][xa], y["time"][yb], atol=1e-10, rtol=0)
    energy_difference = float(np.max(abs(x["total_energy"][xa] - y["total_energy"][yb])))
    result.update(completed=shared == blocks + 1 and a["failure"] is None and b["failure"] is None,
                  common_time_au=float(x["time"][xa][-1]), max_energy_difference_Ha=energy_difference,
                  above_0p1_mHa=energy_difference > 1e-4,
                  max_sz_difference=float(np.max(abs(x["sz"][xa] - y["sz"][yb]))),
                  max_torsion_difference_degrees=float(np.max(abs(x["torsion_degrees"][xa] - y["torsion_degrees"][yb]))),
                  max_position_rms_difference_bohr=float(np.max(np.sqrt(np.mean(
                      (x["positions"][xa] - y["positions"][yb])**2, axis=(1, 2))))),
                  max_commutator_difference_Ha=np.max(abs(
                      x["commutator_norm"][xa] - y["commutator_norm"][yb]), axis=0).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(SETUPS), default="explore")
    parser.add_argument("--sample", type=int, help="zero-based sample (default: 0-4 for explore, 0 for comparisons)")
    parser.add_argument("--duration-fs", type=float, help="150 fs for explore and 30 fs for comparisons by default")
    parser.add_argument("--ic", type=Path, default=PBE_IC)
    parser.add_argument("--coupling", choices=("overlap", "geometric"), default="overlap")
    parser.add_argument("--frustrated-hop", choices=("spin_flip", "reverse_momentum"), default="spin_flip")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    duration = args.duration_fs
    if duration is None:
        duration = 150. if args.mode == "explore" else 30.
    if not np.isfinite(duration) or duration < .4 * HARTREE_TIME_FS:
        parser.error("choose a duration of at least one 0.4 a.u. nuclear step")
    blocks = int(duration / (.4 * HARTREE_TIME_FS))
    coords, vel, spins, masses = load_initial_conditions(args.ic)
    samples = [args.sample] if args.sample is not None else range(5 if args.mode == "explore" else 1)
    if not all(0 <= index < len(coords) for index in samples):
        parser.error("choose a sample in the initial-condition archive")
    runs, comparisons = [], []
    for i in samples:
        cases = [run_case(args, i, (coords[i], vel[i], spins[i], masses), setup, blocks) for setup in SETUPS[args.mode]]
        runs.extend(report for report, _ in cases)
        comparisons.extend(compare(left, right, blocks) for left, right in zip(cases, cases[1:]))
    report = dict(mode=args.mode, requested_duration_fs=duration, duration_au=blocks * .4,
                  energy_shift_Ha=CN_OPTIONS.energy_shift, cn_tolerance=CN_OPTIONS.tolerance,
                  anderson_regularization=CN_OPTIONS.anderson_regularization, hop_tolerance=1e-4, small_rho_cutoff=0.,
                  frustrated_hop=args.frustrated_hop, coupling=args.coupling, runs=runs, comparisons=comparisons)
    tag = args.mode if args.sample is None else f"{args.mode}_{args.sample + 1:03d}"
    (args.output / f"{tag}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if any(run["failure"] is not None for run in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
