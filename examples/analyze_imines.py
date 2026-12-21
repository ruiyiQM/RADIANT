"""Average completed imine trajectories on a common time grid."""

import argparse
from pathlib import Path

import numpy as np


AU_TO_FS = 0.024188843265857


def isomerized(positions):
    """Test cos(phi(t) - phi(0)) < 0 for H(2)-C(0)-N(1)-H(4)."""
    axis = positions[:, 1] - positions[:, 0]
    left = np.cross(positions[:, 0] - positions[:, 2], axis)
    right = np.cross(axis, positions[:, 4] - positions[:, 1])
    x = np.sum(left * right, axis=1)
    y = np.sum(np.cross(left, right) * axis, axis=1) / np.linalg.norm(axis, axis=1)
    if not np.isfinite(y).all() or np.any((x == 0) & (y == 0)):
        raise ValueError("Undefined HCNH dihedral")
    return x * x[0] + y * y[0] < 0


def analyze(directory):
    settings = None
    indices = set()
    count = 0
    max_drift = 0.
    for path in sorted(directory.glob("trajectory_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            current = tuple(data[k].item() for k in ("system", "alpha", "dt", "steps", "frustrated_hop"))
            if settings is None:
                settings = current
                system, alpha, dt, steps, policy = settings
                time = np.arange(steps + 1) * dt
                excitation = np.zeros_like(time)
                population = np.zeros_like(time)
                fraction = np.zeros_like(time)
            index = data["index"].item()
            if current != settings or index in indices:
                raise ValueError(f"Mixed settings or duplicate sample in {path}")
            indices.add(index)
            if not data["completed"].item():
                continue
            if data["time"].shape != time.shape or not np.allclose(data["time"], time, rtol=1e-10):
                raise ValueError(f"Inconsistent time grid in {path}")
            total = data["total_energy"]
            potential = data["energies"][:, -1] - data["ground_energy"]
            if total.shape != time.shape or potential.shape != time.shape or not np.isfinite([total, potential]).all():
                raise ValueError(f"Invalid energies in {path}")
            max_drift = max(max_drift, np.max(np.abs(total - total[0])))
            excitation += potential
            if system == "ch2nh":
                spin = data["spin"]
                if spin.shape != (steps + 1, 3) or not np.allclose(np.linalg.norm(spin, axis=1), 1., rtol=1e-10):
                    raise ValueError(f"Invalid spin in {path}")
                # The archive already samples spins in proportion to |Sz(0)|.
                population += spin[:, 2] > 0
                fraction += isomerized(data["positions"])
            count += 1

    if not count:
        raise ValueError(f"No completed trajectories among {len(indices)} files")
    print(f"{system} alpha={alpha:g} dt={dt:g} policy={policy} completed={count}/{len(indices)}")
    print(f"Maximum absolute total energy drift = {max_drift:.6g} Ha")
    columns = {"time_fs": time * AU_TO_FS, "mean_excited_energy_relative_to_initial_ground_Ha": excitation / count}
    if system == "ch2nh":
        columns.update(P_plus=population / count, Y_iso=fraction / count)
        print(f"Final P_plus = {population[-1] / count:.6f}, Y_iso = {fraction[-1] / count:.6f}")
        if time[-1] >= 413.4:
            window = time >= time[-1] - 413.4 - 1e-9
            print(f"Last 10 fs mean Y_iso = {fraction[window].mean() / count:.6f}")
    return columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--csv", type=Path, help="write ensemble curves, including time zero")
    args = parser.parse_args()
    columns = analyze(args.directory)
    if args.csv:
        np.savetxt(args.csv, np.column_stack(list(columns.values())), header=",".join(columns),
                   delimiter=",", comments="", fmt="%.12g")


if __name__ == "__main__":
    main()
