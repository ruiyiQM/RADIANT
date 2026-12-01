"""Run an exchange-only LDA trans-diimide trajectory."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from pyscf import dft, gto

from radiant import CNOptions, LocalExecution, MASH, NuclearState, PaperFD, PySCFProvider, Trajectory, follow_path


SYMBOLS = ("N", "N", "H", "H")
# The single-trajectory input from TDMASH v0.1.1, in atomic units.
POSITIONS = np.array([
    [-7.84651, 1.28271, -.25720],
    [-5.30782, 3.39826, -.51257],
    [-8.45063, 2.38905, -2.53646],
    [-4.55615, 2.29563, 1.14696],
])
VELOCITIES = np.array([
    [-1.13505183e-05, 2.47249587e-04, -4.42711954e-04],
    [-1.49838229e-04, 3.89535031e-04, 1.68332456e-04],
    [2.58394889e-03, 5.01774265e-05, 2.90318782e-03],
    [2.06828037e-03, -3.75446805e-04, -1.87823386e-03],
])


def prepare(positions, velocities, alpha):
    """Prepare the closed-shell and 2/1 restricted states for Algorithm 1."""
    mol = gto.M(atom=list(zip(SYMBOLS, positions)), basis="6-31g*", unit="Bohr", verbose=0)

    def model():
        # PySCF's 'lda' alias selects LDA exchange, as in the paper.
        mf = dft.RKS(mol, xc="lda")
        mf.chkfile = None
        mf.conv_tol = 1e-12
        mf.max_cycle = 500
        mf.max_memory = 1000
        return mf

    ground = model()
    ground.kernel()
    ground_provider = PySCFProvider(ground, density_convention="paper_real")
    occupied = np.flatnonzero(ground.mo_occ == 2)
    lumo = np.flatnonzero(ground.mo_occ == 0)[0]
    promoted = np.r_[occupied[:-1], lumo]
    reference = ground.mo_coeff[:, occupied].T @ ground.get_ovlp()
    reference_promoted = ground.mo_coeff[:, promoted].T @ ground.get_ovlp()

    def occupations(coefficients):
        occ = np.zeros(coefficients.shape[1])
        for orbitals in (reference, reference_promoted):
            projection = np.sum(abs(orbitals @ coefficients)**2, axis=0)
            occ[np.argsort(projection)[-len(occupied):]] += 1.
        return occ

    excited = model()
    excited.get_occ = lambda mo_energy, mo_coeff: occupations(mo_coeff)
    excited.kernel(dm0=excited.make_rdm1(ground.mo_coeff, occupations(ground.mo_coeff)))
    del excited.get_occ
    if not excited.converged or np.count_nonzero(excited.mo_occ == 1) != 2:
        raise RuntimeError("The trans-diimide MOM singlet did not converge to a 2/1 occupation")
    excited_provider = PySCFProvider(excited, density_convention="paper_real")
    options = CNOptions(tolerance=1e-5)
    execution = LocalExecution([ground_provider, excited_provider], alphas=[alpha, alpha], options=options)
    masses = 1822.88839 * np.asarray(mol.atom_mass_list())
    return execution, NuclearState(positions, masses[:, None] * velocities, masses)


def run_mash(positions, velocities, spin, *, alpha, dt, steps, output, nac=None, hop_tolerance=None,
             direction_mode="coherence"):
    execution, nuclei = prepare(positions, velocities, alpha)
    method = MASH(spin, direction_mode=direction_mode)
    run = Trajectory(execution, nuclei, method=method, nac=nac, hop_tolerance=hop_tolerance)
    try:
        run.run(steps, dt)
    finally:
        run.save(output, requested_steps=steps)


def run_fixed_path(positions, velocities, *, alpha, dt, steps, output):
    execution, nuclei = prepare(positions, velocities, alpha)
    excited = LocalExecution([deepcopy(execution.providers[1])], [execution.states[1]],
                             alphas=[alpha], options=execution.options)
    nuclear = Trajectory(excited, nuclei)
    nuclear.run(steps, dt)
    path = np.array([nuclei.positions] + [f["positions"] for f in nuclear.frames])
    times = np.array([0.] + [f["time"] for f in nuclear.frames])
    initial = execution.observe(forces=False)
    results = follow_path(execution, path, times)
    energies = np.array([initial.energies] + [result.observation.energies for result in results])
    method = MASH([0., 0., 1.])
    spins = [method.spin]
    for i, result in enumerate(results):
        method.propagate(energies[i], energies[i + 1], result.overlap_raw, times[i + 1] - times[i])
        spins.append(method.spin)
    np.savez(output, time=times, positions=path, energies=energies, spin=np.array(spins))


def add_dynamics_arguments(parser, *, hopping=True):
    parser.add_argument("--alpha", type=float, default=80.)
    parser.add_argument("--dt", type=float, default=.4, help="nuclear step in atomic units")
    if not hopping:
        return
    parser.add_argument("--nac", choices=("zvector", "paper-fd"), default="zvector")
    parser.add_argument("--hop-tolerance", type=float, help="resolve spin crossings within this tolerance")
    parser.add_argument("--direction-mode", choices=("coherence", "principal_axis"), default="coherence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("fixed-path", "mash"):
        command = modes.add_parser(mode)
        command.add_argument("--steps", type=int, default=2000)
        command.add_argument("--output", type=Path, required=True)
        add_dynamics_arguments(command, hopping=mode == "mash")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("steps must be nonnegative")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "fixed-path":
        run_fixed_path(POSITIONS, VELOCITIES, alpha=args.alpha, dt=args.dt, steps=args.steps, output=args.output)
    else:
        nac = PaperFD(subtract_drift=False) if args.nac == "paper-fd" else None
        run_mash(POSITIONS, VELOCITIES, [0., 0., 1.], alpha=args.alpha, dt=args.dt, steps=args.steps,
                 output=args.output, nac=nac, hop_tolerance=args.hop_tolerance, direction_mode=args.direction_mode)


if __name__ == "__main__":
    main()
