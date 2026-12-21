"""Run a trans-diimide trajectory with real-time electronic propagation."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from pyscf import dft, gto
from pyscf.data import nist
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from radiant import (CNOptions, LocalExecution, MASH, NuclearState, PaperFD, PySCFProvider, Trajectory,
                     ZVectorNAC, follow_path)
from radiant.methods.mash import legacy_to_public_spin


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


def make_mol(positions):
    return gto.M(atom=list(zip(SYMBOLS, positions)), basis="6-31g*", unit="Bohr", verbose=0)


def make_rks(mol, xc):
    mf = dft.RKS(mol, xc=xc)
    mf.chkfile = None
    mf.conv_tol = 1e-12
    mf.max_cycle = 500
    mf.max_memory = 1000
    if xc.lower() == "pbe":
        mf.grids.level = 3
        mf.small_rho_cutoff = 0.
        mf.conv_tol_grad = 3e-7
        mf.max_cycle = 120
    return mf


def promoted_occupation(occupation):
    occupation = occupation.copy()
    occupation[np.flatnonzero(occupation == 2)[-1]] = 1.
    occupation[np.flatnonzero(occupation == 0)[0]] = 1.
    return occupation


def orbital_gradient(coeff, occ, fock):
    # Fractional occupations also allow rotations into and out of the singles.
    a, i = np.where(occ[:, None] < occ[None, :])
    return 2 * (occ[i] - occ[a]) * (coeff.T @ fock @ coeff)[a, i]


def install_occupation_tracking(mf, reference, *, update):
    ref_mol, ref_coeff, ref_occ = reference
    same_metric = mf.get_ovlp()
    link = PySCFProvider.cross_overlap(ref_mol, mf.mol)

    def get_occ(mo_energy=None, mo_coeff=None):
        nonlocal ref_coeff, ref_occ, link
        weights = abs(ref_coeff.T @ link @ mo_coeff)**2
        occupied = ref_occ > 0
        occupations = ref_occ[occupied]
        scores = np.empty((len(occupations), mo_coeff.shape[1]))
        for value in np.unique(occupations):
            scores[occupations == value] = weights[ref_occ == value].sum(axis=0)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        result = np.zeros(mo_coeff.shape[1])
        result[cols] = occupations[rows]
        if update:
            ref_coeff, ref_occ, link = mo_coeff, result, same_metric
        return result

    mf.get_occ = get_occ
    mf.get_grad = orbital_gradient


def projected_density(mf, reference):
    ref_mol, coeff, occ = reference
    metric = mf.get_ovlp()
    cross = PySCFProvider.cross_overlap(ref_mol, mf.mol)
    occupied = occ > 0
    projected = np.linalg.solve(metric, cross.T @ coeff[:, occupied])
    values, vectors = eigh(projected.T @ metric @ projected)
    if min(values) < 1e-9:
        raise ValueError("Projected occupied orbitals lost rank")
    projected = (projected @ (vectors / np.sqrt(values))) @ vectors.T
    return (projected * occ[occupied]) @ projected.T


def prepare(positions, velocities, alpha, *, xc="lda", options=CNOptions(tolerance=1e-5), masses=None):
    """Prepare the closed-shell and 2/1 restricted states for Algorithm 1."""
    mol = make_mol(positions)
    ground = make_rks(mol, xc)
    ground.kernel()
    ground_provider = PySCFProvider(ground, density_convention="paper_real")
    excited = make_rks(mol, xc)
    promotion = promoted_occupation(ground.mo_occ)
    if xc.lower() == "lda":
        # The exchange-only LDA input uses the original two-projector occupations.
        occupied = np.flatnonzero(ground.mo_occ == 2)
        promoted = np.r_[occupied[:-1], np.flatnonzero(ground.mo_occ == 0)[0]]
        reference = ground.mo_coeff[:, occupied].T @ ground.get_ovlp()
        reference_promoted = ground.mo_coeff[:, promoted].T @ ground.get_ovlp()

        def occupations(mo_energy, mo_coeff):
            occ = np.zeros(mo_coeff.shape[1])
            for orbitals in (reference, reference_promoted):
                projection = np.sum(abs(orbitals @ mo_coeff)**2, axis=0)
                occ[np.argsort(projection)[-len(occupied):]] += 1.
            return occ

        excited.get_occ = occupations
        promotion = occupations(None, ground.mo_coeff)
    else:
        install_occupation_tracking(excited, (mol, ground.mo_coeff, promotion), update=True)
        excited.conv_tol_grad = 1e-7
    excited.kernel(dm0=excited.make_rdm1(ground.mo_coeff, promotion))
    del excited.get_occ
    if "get_grad" in vars(excited):
        del excited.get_grad
    if not excited.converged or np.count_nonzero(excited.mo_occ == 1) != 2:
        raise RuntimeError("The trans-diimide MOM singlet did not converge to a 2/1 occupation")
    excited_provider = PySCFProvider(excited, density_convention="paper_real")
    execution = LocalExecution([ground_provider, excited_provider], alphas=[alpha, alpha], options=options)
    if masses is None:
        masses = 1822.88839 * np.asarray(mol.atom_mass_list())
    masses = np.asarray(masses)
    return execution, NuclearState(positions, masses[:, None] * velocities, masses)


def load_initial_conditions(path):
    """Load a Wigner archive and convert its legacy spins to public state order."""
    with np.load(path, allow_pickle=False) as archive:
        coords, velocities = archive["coords"], archive["vel"]
        if coords.ndim != 3 or coords.shape[1:] != (4, 3) or not len(coords) or velocities.shape != coords.shape:
            raise ValueError("Expected matching (samples, 4, 3) coordinates and velocities")
        if not np.isfinite(coords).all() or not np.isfinite(velocities).all():
            raise ValueError("Initial coordinates and velocities must be finite")
        if "spin" in archive:
            raw_spins = archive["spin"]
            if raw_spins.shape != (len(coords), 3):
                raise ValueError("Expected one mapping spin per sample")
            spins = np.array([legacy_to_public_spin(s, legacy_state_order=("ground", "excited")) for s in raw_spins])
        else:
            spins = np.tile([0., 0., 1.], (len(coords), 1))
        masses = None
        if "mass_amu" in archive:
            masses = archive["mass_amu"] * nist.ATOMIC_MASS / nist.E_MASS
            if masses.shape != (4,) or not np.isfinite(masses).all() or np.any(masses <= 0):
                raise ValueError("Expected four finite positive atomic masses")
    return coords, velocities, spins, masses


class OracleFrames:
    """Save the accepted RT frame at the minimum gap and after each hop attempt."""

    def __init__(self):
        self.closest = None
        self.hops = []

    def record(self, run):
        step = len(run.frames)
        hopped = step > 0 and bool(run.hop_events) and run.hop_events[-1][0] == step
        gap = float(np.diff(run.energies)[0])
        closest = self.closest is None or abs(gap) < abs(self.closest["gap"])
        if closest or hopped:
            frame = dict(step=step, time=run.time, gap=gap, hop=hopped, positions=run.nuclei.positions.copy(),
                         densities=np.array([s.density() for s in run.execution.states]))
            if closest:
                self.closest = frame
            if hopped:
                self.hops.append(frame)

    def save(self, output):
        frames = {frame["step"]: frame for frame in [self.closest, *self.hops]}
        ordered = [frames[step] for step in sorted(frames)]
        np.savez(output, **{key: np.array([frame[key] for frame in ordered]) for key in self.closest})


def save_initial_failure(output, steps, exc):
    np.savez(output, time=np.empty(0), completed=False, completed_steps=0, requested_steps=steps,
             failed_step=0, failure_reason=type(exc).__name__, failure_message=str(exc))


def run_mash(positions, velocities, spin, *, alpha, dt, steps, output, nac=None, hop_tolerance=None,
             direction_mode="coherence", frustrated_hop="spin_flip", xc="lda", n_substeps=1,
             options=CNOptions(tolerance=1e-5), masses=None, oracle_output=None, observe=None,
             coupling="overlap"):
    method = MASH(spin, direction_mode=direction_mode, frustrated_hop=frustrated_hop)
    if coupling == "geometric" and nac is None:
        nac = ZVectorNAC()
    try:
        execution, nuclei = prepare(positions, velocities, alpha, xc=xc, options=options, masses=masses)
        run = Trajectory(execution, nuclei, method=method, nac=nac, hop_tolerance=hop_tolerance, coupling=coupling)
    except (RuntimeError, ValueError) as exc:
        save_initial_failure(output, steps, exc)
        if oracle_output is not None:
            np.savez(oracle_output, time=np.empty(0))
        raise
    oracle = OracleFrames() if oracle_output is not None else None
    try:
        if oracle is None and observe is None:
            run.run(steps, dt, n_substeps=n_substeps)
        else:
            for step in range(steps + 1):
                if step:
                    run.step(dt, n_substeps=n_substeps)
                if oracle is not None:
                    oracle.record(run)
                if observe is not None:
                    observe(run)
    finally:
        run.save(output, requested_steps=steps)
        if oracle is not None:
            oracle.save(oracle_output)


def run_fixed_path(positions, velocities, *, alpha, dt, steps, output, xc="lda", n_substeps=1,
                   options=CNOptions(tolerance=1e-5), masses=None, spin=(0., 0., 1.)):
    execution, nuclei = prepare(positions, velocities, alpha, xc=xc, options=options, masses=masses)
    excited = LocalExecution([deepcopy(execution.providers[1])], [execution.states[1]],
                             alphas=[alpha], options=execution.options)
    nuclear = Trajectory(excited, nuclei)
    nuclear.run(steps, dt, n_substeps=n_substeps)
    path = np.array([nuclei.positions] + [f["positions"] for f in nuclear.frames])
    times = np.array([0.] + [f["time"] for f in nuclear.frames])
    initial = execution.observe(forces=False)
    results = follow_path(execution, path, times, n_substeps=n_substeps)
    energies = np.array([initial.energies] + [result.observation.energies for result in results])
    method = MASH(spin)
    spins = [method.spin]
    for i, result in enumerate(results):
        method.propagate(energies[i], energies[i + 1], result.overlap_raw, times[i + 1] - times[i])
        spins.append(method.spin)
    np.savez(output, time=times, positions=path, energies=energies, spin=np.array(spins))


def add_dynamics_arguments(parser, *, hopping=True):
    parser.add_argument("--alpha", type=float, default=80.)
    parser.add_argument("--dt", type=float, default=.4, help="nuclear step in atomic units")
    parser.add_argument("--xc", default="lda", help="PySCF exchange-correlation functional")
    parser.add_argument("--energy-shift", type=float, default=0., help="constant CN reference energy in hartree")
    parser.add_argument("--cn-tol", type=float, default=1e-5, help="CN tolerance for the trajectory")
    parser.add_argument("--ic", type=Path, help="initial-condition NPZ archive")
    parser.add_argument("--n-substeps", type=int, default=1, help="CN steps at each nuclear midpoint")
    if not hopping:
        return
    parser.add_argument("--nac", choices=("zvector", "paper-fd"), default="zvector")
    parser.add_argument("--coupling", choices=("overlap", "geometric"), default="overlap")
    parser.add_argument("--hop-tolerance", type=float, help="resolve spin crossings within this tolerance")
    parser.add_argument("--direction-mode", choices=("coherence", "principal_axis"), default="coherence")
    parser.add_argument("--frustrated-hop", choices=("spin_flip", "reverse_momentum"), default="spin_flip")
    parser.add_argument("--oracle", action="store_true", help="write a companion NPZ with selected RT densities")


def dynamics_settings(args):
    regularization = args.cn_tol**2 if args.cn_tol < 1e-5 else 1e-10
    return dict(alpha=args.alpha, dt=args.dt, steps=args.steps, xc=args.xc, n_substeps=args.n_substeps,
                options=CNOptions(tolerance=args.cn_tol, energy_shift=args.energy_shift,
                                  anderson_regularization=regularization))


def hopping_settings(args, output):
    if args.coupling == "geometric" and args.nac != "zvector":
        raise SystemExit("geometric coupling requires analytic ZVectorNAC (--nac zvector)")
    nac = None
    if args.nac == "paper-fd":
        nac = PaperFD(options=CNOptions(tolerance=1e-6, energy_shift=args.energy_shift), subtract_drift=False)
    return dict(nac=nac, coupling=args.coupling, hop_tolerance=args.hop_tolerance, direction_mode=args.direction_mode,
                frustrated_hop=args.frustrated_hop, oracle_output=output.with_suffix(".oracle.npz") if args.oracle else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("fixed-path", "mash"):
        command = modes.add_parser(mode)
        command.add_argument("--steps", type=int, default=2000)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--index", type=int, default=0, help="zero-based sample in --ic")
        add_dynamics_arguments(command, hopping=mode == "mash")
    args = parser.parse_args()
    if args.steps < 0 or args.n_substeps < 1 or not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("choose nonnegative steps, positive dt and positive n-substeps")
    positions, velocities, spin, masses = POSITIONS, VELOCITIES, [0., 0., 1.], None
    if args.ic is not None:
        xyz, vel, spins, masses = load_initial_conditions(args.ic)
        if not 0 <= args.index < len(xyz):
            parser.error("index is outside the initial-condition archive")
        positions, velocities, spin = xyz[args.index], vel[args.index], spins[args.index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = dynamics_settings(args)
    if args.mode == "fixed-path":
        run_fixed_path(positions, velocities, spin=spin, masses=masses, output=args.output, **settings)
    else:
        run_mash(positions, velocities, spin, masses=masses, output=args.output,
                 **settings, **hopping_settings(args, args.output))


if __name__ == "__main__":
    main()
