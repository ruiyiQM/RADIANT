"""Run the frozen trans-diimide ensemble in atomic units."""

import argparse
from pathlib import Path

import numpy as np

from radiant import PaperFD
from radiant.methods.mash import legacy_to_public_spin
from run_diimide import add_dynamics_arguments, run_mash


INITIAL_CONDITIONS = Path(__file__).resolve().parents[1] / "initial_conditions" / "ensemble_ic.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="directory for per-trajectory NPZ files")
    parser.add_argument("--start", type=int, default=0, help="first sample, zero-based")
    parser.add_argument("--stop", type=int, default=100, help="stop before this sample")
    add_dynamics_arguments(parser)
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= 100 or args.steps < 0:
        parser.error("choose 0 <= start < stop <= 100 and nonnegative steps")
    with np.load(INITIAL_CONDITIONS, allow_pickle=False) as archive:
        coords, velocities, spins = (archive[name] for name in ("coords", "vel", "spin"))
    args.output.mkdir(parents=True, exist_ok=True)
    nac = PaperFD(subtract_drift=False) if args.nac == "paper-fd" else None
    for i in range(args.start, args.stop):
        spin = legacy_to_public_spin(spins[i], legacy_state_order=("ground", "excited"))
        output = args.output / f"trajectory_{i + 1:03d}.npz"
        run_mash(coords[i], velocities[i], spin, alpha=args.alpha, dt=args.dt, steps=args.steps,
                 output=output, nac=nac, hop_tolerance=args.hop_tolerance, direction_mode=args.direction_mode)
        print(output, flush=True)


if __name__ == "__main__":
    main()
