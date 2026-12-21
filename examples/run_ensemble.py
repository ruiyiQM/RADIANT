"""Run the frozen trans-diimide ensemble in atomic units."""

import argparse
from pathlib import Path

import numpy as np

from run_diimide import add_dynamics_arguments, dynamics_settings, hopping_settings, load_initial_conditions, run_mash


INITIAL_CONDITIONS = Path(__file__).resolve().parents[1] / "initial_conditions" / "ensemble_ic.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory for per-trajectory NPZ files")
    parser.add_argument("--start", type=int, default=0, help="first sample, zero-based")
    parser.add_argument("--stop", type=int, help="stop before this sample (default: end of archive)")
    add_dynamics_arguments(parser)
    args = parser.parse_args()
    coords, velocities, spins, masses = load_initial_conditions(args.ic or INITIAL_CONDITIONS)
    stop = len(coords) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(coords):
        parser.error("choose a nonempty sample range within the archive")
    if args.steps < 0 or args.n_substeps < 1 or not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("choose nonnegative steps, positive dt and positive n-substeps")
    settings = dynamics_settings(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(args.start, stop):
        output = args.output / f"trajectory_{i + 1:03d}.npz"
        run_mash(coords[i], velocities[i], spins[i], masses=masses, output=output,
                 **settings, **hopping_settings(args, output))
        print(output, flush=True)


if __name__ == "__main__":
    main()
