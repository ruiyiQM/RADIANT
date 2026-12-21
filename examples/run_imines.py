"""Run PBE/6-31G* methanimine photodynamics or protonated methanimine S2 dynamics."""

import argparse
from pathlib import Path

import numpy as np
from pyscf import gto

from radiant import CNOptions, LocalExecution, MASH, NuclearState, PySCFProvider, Trajectory, ZVectorNAC
from run_diimide import install_occupation_tracking, make_rks, projected_density, promoted_occupation


INPUTS = Path(__file__).resolve().parents[1] / "initial_conditions"
ARCHIVES = {"ch2nh": "wigner_ch2nh_100.npz", "ch2nh2p": "wigner_ch2nh2p_10.npz"}
AMU_TO_AU = 1822.888486209


def pbe(mol):
    field = make_rks(mol, "pbe")
    field.conv_tol = 1e-11
    field.conv_tol_grad = 1e-7
    return field


def prepare(data, index, alpha, policy):
    positions = data["coords"][index]
    masses = data["mass_amu"] * AMU_TO_AU
    nuclei = NuclearState(positions, masses[:, None] * data["vel"][index], masses)
    cation = "ref_mo_occ" in data

    def molecule(coords):
        return gto.M(atom=list(zip(data["symbols"].tolist(), coords)), basis="6-31g*",
                     unit="Bohr", charge=int(cation), verbose=0)

    mol = molecule(positions)
    ground = pbe(mol)
    ground.kernel()
    if not ground.converged:
        raise RuntimeError("Initial ground state did not converge")

    excited = pbe(mol)
    if cation:
        # Project the equilibrium sigma-hole and pi-star occupation onto this sample.
        reference = molecule(data["coords_eq"]), data["ref_mo_coeff"], data["ref_mo_occ"]
        density = projected_density(excited, reference)
    else:
        occ = promoted_occupation(ground.mo_occ)
        reference = mol, ground.mo_coeff, occ
        density = (ground.mo_coeff * occ) @ ground.mo_coeff.T
    install_occupation_tracking(excited, reference, update=False)
    excited.kernel(density)
    del excited.get_occ, excited.get_grad
    if not excited.converged or np.count_nonzero(excited.mo_occ == 1) != 2:
        raise RuntimeError("Initial excited state did not converge to the target occupation")

    fields = (excited,) if cation else (ground, excited)
    options = CNOptions(tolerance=1e-9, max_iterations=80, energy_shift=data["energy_shift_ha"].item(),
                        anderson_regularization=1e-18)
    execution = LocalExecution([PySCFProvider(field) for field in fields],
                               alphas=[alpha] * len(fields), options=options)
    if cation:
        return Trajectory(execution, nuclei), ground.e_tot
    method = MASH(data["spin"][index], frustrated_hop=policy)
    if method.active_state != 1 or excited.e_tot <= ground.e_tot:
        raise RuntimeError("Expected initial excitation to S1")
    return Trajectory(execution, nuclei, method=method, nac=ZVectorNAC(),
                      coupling="geometric", hop_tolerance=1e-4), ground.e_tot


def simulate(data, index, path, settings):
    """Keep the initial frame and accepted steps, including partial trajectories."""
    run = None
    arrays = {}
    try:
        run, ground_energy = prepare(data, index, settings["alpha"], settings["frustrated_hop"])
        initial = dict(time=0., positions=run.nuclei.positions.copy(), energies=run.initial_energies,
                       total_energy=run.initial_energies[run.active_state] + run.nuclei.kinetic_energy,
                       spin=run.method.spin if run.method else np.empty(0))
        run.run(settings["steps"], settings["dt"])
    finally:
        if run is not None:
            frames = [initial, *run.frames]
            arrays = {key: np.array([frame[key] for frame in frames]) for key in initial}
            arrays["ground_energy"] = ground_energy
        completed = run is not None and len(run.frames) == settings["steps"]
        np.savez(path, **settings, index=index, completed=completed, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=ARCHIVES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0, help="first sample, zero-based")
    parser.add_argument("--stop", type=int, help="exclusive end, default entire archive")
    parser.add_argument("--alpha", type=float, default=20.)
    parser.add_argument("--dt", type=float, help="step in atomic units (default 0.4)")
    parser.add_argument("--steps", type=int, help="default 100 fs for ch2nh, 50 fs for ch2nh2p")
    parser.add_argument("--frustrated-hop", choices=("spin_flip", "reverse_momentum"), default="spin_flip")
    args = parser.parse_args()
    cation = args.system == "ch2nh2p"
    if cation and args.frustrated_hop != "spin_flip":
        parser.error("single-state dynamics has no hopping policy")
    dt = .4 if args.dt is None else args.dt
    if not np.isfinite([args.alpha, dt]).all() or min(args.alpha, dt) <= 0:
        parser.error("alpha and dt must be finite and positive")
    steps = round((2067.2 if cation else 4134.) / dt) if args.steps is None else args.steps
    with np.load(INPUTS / ARCHIVES[args.system], allow_pickle=False) as archive:
        data = dict(archive)
    size = len(data["coords"])
    stop = size if args.stop is None else args.stop
    if steps < 1 or not 0 <= args.start < stop <= size:
        parser.error("choose a positive step count and a nonempty sample range within the archive")
    settings = dict(system=args.system, alpha=args.alpha, dt=dt, steps=steps,
                    frustrated_hop="none" if cation else args.frustrated_hop)
    args.output.mkdir(parents=True, exist_ok=True)
    failures = 0
    for index in range(args.start, stop):
        path = args.output / f"trajectory_{index + 1:03d}.npz"
        print(path, flush=True)
        try:
            simulate(data, index, path, settings)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            failures += 1
            print(f"Sample {index} failed: {exc}", flush=True)
    if failures:
        raise SystemExit(f"{failures} trajectories failed")


if __name__ == "__main__":
    main()
