"""Run a stationary Delta-SCF/MASH ensemble and compare paired RT outcomes."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from scipy.stats import binomtest

from radiant import MASH, PySCFProvider, Trajectory
from radiant.core.execution import Observation, StepResult
from radiant.core.overlap import dto_pair, pair_overlap, polar_overlap
from radiant.methods.mash import coefficients_to_spin

from run_diimide import (install_occupation_tracking, load_initial_conditions, make_mol, make_rks,
                         orbital_gradient, prepare, projected_density, promoted_occupation, save_initial_failure)


PBE_IC = Path(__file__).resolve().parents[1] / "initial_conditions" / "wigner_pbe_100.npz"


class SCFFailure(RuntimeError):
    """No converged state with the target occupation survived the ladder."""


def reference(field):
    return field.mol, field.mo_coeff, field.mo_occ


def occupation_overlap(field, target):
    if target is None:
        return 1.
    old_mol, orbitals, occ = target
    cross = PySCFProvider.cross_overlap(old_mol, field.mol)
    return min(float(np.linalg.svd(orbitals[:, occ == f].T @ cross @ field.mo_coeff[:, field.mo_occ == f],
                                  compute_uv=False)[-1]**2) for f in np.unique(occ[occ > 0]))


def newton(field, guess):
    fractional = np.any(guess.mo_occ == 1)
    if not fractional:
        # Match the keyframe gradient to PySCF's closed-shell CIAH Hessian.
        field.__dict__.pop("get_grad", None)
    solver = field.newton()
    solver.max_cycle, solver.max_stepsize = 70, .05
    if fractional:
        # Include double/single and single/virtual rotation channels in CIAH.
        def gradient_hessian(coeff, occ, fock_ao):
            a, i = np.where(occ[:, None] < occ[None, :])
            df = occ[i] - occ[a]
            fock = coeff.T @ fock_ao @ coeff
            response = field.gen_response(coeff, occ, hermi=1, with_nlc=False)

            def action(delta):
                rotation = np.zeros_like(fock)
                rotation[a, i], rotation[i, a] = delta, -delta
                density = rotation * (occ[None, :] - occ[:, None])
                induced = coeff.T @ response(coeff @ density @ coeff.T) @ coeff
                return (df * (fock @ rotation - rotation @ fock)[a, i]
                        + (fock @ density - density @ fock)[a, i] + 2 * df * induced[a, i])

            energies = fock.diagonal()
            return 2 * df * fock[a, i], action, 2 * df * (energies[a] - energies[i])

        def rotate(delta, occ, u0=1, mo_coeff=None):
            a, i = np.where(occ[:, None] < occ[None, :])
            rotation = np.zeros((len(occ), len(occ)))
            rotation[a, i], rotation[i, a] = delta, -delta
            return np.dot(u0, expm(rotation))

        solver.gen_g_hop = gradient_hessian
        solver.update_rotate_matrix = rotate
    solver.kernel(guess.mo_coeff, guess.mo_occ)
    for name in ("converged", "e_tot", "mo_coeff", "mo_occ", "mo_energy"):
        setattr(field, name, getattr(solver, name))


def solve_field(mol, xc, target, density, *, mode, stats, branch):
    best, best_overlap = None, -1.
    for name, shift, damping in (("diis", 0., 0.), ("shift_0.1", .1, 0.), ("shift_0.3", .3, 0.),
                                 ("damping", 0., .5), ("ciah", 0., 0.)):
        if name == "ciah" and best is None:
            stats[f"{branch}/{name}/no_seed"] += 1
            break
        field = make_rks(mol, xc)
        field.conv_tol_grad = 1e-7
        field.level_shift, field.damp = shift, damping
        if damping:
            field.diis_start_cycle = 4
        if target is not None:
            install_occupation_tracking(field, target, update=mode == "mom")
        try:
            if name == "ciah":
                newton(field, best)
            else:
                field.kernel(dm0=density)
        except (RuntimeError, np.linalg.LinAlgError) as exc:
            status = type(exc).__name__
            stats[f"{branch}/{name}/{status}"] += 1
            continue
        finally:
            if target is not None:
                del field.get_occ
                field.__dict__.pop("get_grad", None)
        status = "unconverged"
        matched = 0.
        if field.mo_coeff is not None and np.isfinite(field.mo_coeff).all():
            matched = occupation_overlap(field, target)
            if matched > best_overlap:
                best, best_overlap = field, matched
        if field.converged and np.isfinite(field.e_tot):
            gradient = orbital_gradient(field.mo_coeff, field.mo_occ, field.get_fock(dm=field.make_rdm1()))
            if np.linalg.norm(gradient) > 1e-6 or not np.isfinite(gradient).all():
                status = "nonstationary"
            elif matched < .5:
                status = "root_change"
            else:
                stats[f"{branch}/{name}/converged"] += 1
                return field
        stats[f"{branch}/{name}/{status}"] += 1
    raise SCFFailure(f"{branch} exhausted the {mode.upper()} SCF ladder ({status})")


def solve_pair(positions, xc, mode, stats, *, warm=None, anchors=None, densities=None):
    mol = make_mol(positions)
    fields = []
    for i, branch in enumerate(("S0", "S1")):
        seed = warm[i] if warm is not None else None
        if seed is None and i == 1:
            ground = fields[0]
            seed = mol, ground.mo_coeff, promoted_occupation(ground.mo_occ)
        target = seed if anchors is None else anchors[i]
        density = densities[i].real if densities is not None else (
            projected_density(make_rks(mol, xc), seed) if seed is not None else None)
        fields.append(solve_field(mol, xc, target, density, mode=mode, stats=stats, branch=branch))
    return tuple(fields)


class StaticExecution:
    """Solve both stationary states at each attempted Verlet endpoint."""

    def __init__(self, initial, xc, mode, stats, *, restart=False):
        self.restore((initial.providers, initial.states, initial.gauge, initial.time))
        self.xc, self.mode, self.stats = xc, mode, stats
        self.anchors = self.references() if restart else None

    @property
    def positions(self):
        return self.providers[0].positions

    def references(self):
        return tuple(reference(provider.mf) for provider in self.providers)

    def snapshot(self):
        return self.providers, self.states, self.gauge, self.time

    def restore(self, snapshot):
        self.providers, self.states, self.gauge, self.time = snapshot

    def observe(self, *, forces=True):
        energies = np.array([p.energy(s) for p, s in zip(self.providers, self.states)])
        force = np.array([p.forces(s) for p, s in zip(self.providers, self.states)]) if forces else None
        if not np.isfinite(energies).all() or (force is not None and not np.isfinite(force).all()):
            raise ValueError("Non-finite static endpoint observation")
        return Observation(self.time, energies, force)

    def advance(self, end, dt, *, midpoint=None, n_substeps=1, forces=True):
        fields = solve_pair(end, self.xc, self.mode, self.stats, warm=self.references(), anchors=self.anchors)
        providers = tuple(PySCFProvider(field, density_convention="paper_real") for field in fields)
        states = tuple(provider.initial_state() for provider in providers)
        metric = providers[0].overlap
        cross = PySCFProvider.cross_overlap(self.providers[0].mf.mol, fields[0].mol)
        gauge = dto_pair(states, metric, reference=self.gauge, cross=cross)
        raw = pair_overlap(self.gauge, gauge, cross)
        unitary, singular = polar_overlap(raw)
        left = self.time
        self.restore((providers, states, gauge, left + dt))
        return StepResult(left, self.observe(forces=forces), (), raw, unitary, singular)


class InterpolatedMASH(MASH):
    """Integrate linearly interpolated Hamiltonians in the left LD frame."""

    def __init__(self, spin, *, n_substeps, frustrated_hop):
        super().__init__(spin, frustrated_hop=frustrated_hop)
        self.n_substeps = n_substeps

    def propagate(self, energy_left, energy_right, overlap, dt):
        count = self.n_substeps
        if count == 1:
            return super().propagate(energy_left, energy_right, overlap, dt)
        q, _ = polar_overlap(overlap)
        left = np.diag(np.asarray(energy_left) - energy_left[0])
        right = q @ np.diag(np.asarray(energy_right) - energy_right[0]) @ q.conj().T
        candidate = self.coefficients
        for i in range(count):
            fraction = (i + .5) / count
            hamiltonian = (1 - fraction) * left + fraction * right
            candidate = expm((-1j * dt / count) * hamiltonian) @ candidate
        candidate = q.conj().T @ candidate
        coefficients_to_spin(candidate)
        self.coefficients = candidate


def attempt(initial, nuclei, spin, args, output, oracle_times, *, restart=False):
    mode = "imom" if restart else args.occupation
    stats = Counter()
    start = perf_counter()
    try:
        run = Trajectory(StaticExecution(initial, args.xc, mode, stats, restart=restart), nuclei,
                         method=InterpolatedMASH(spin, n_substeps=args.n_substeps, frustrated_hop=args.frustrated_hop),
                         hop_tolerance=args.hop_tolerance)
    except (RuntimeError, ValueError) as exc:
        save_initial_failure(output, args.steps, exc)
        return dict(completed_steps=0, failure=(0, type(exc).__name__, str(exc))), False, [(None, None)] * len(oracle_times)
    energy0 = run.initial_energies[run.active_state] + nuclei.kinetic_energy
    warm = []
    retry = False
    try:
        for step in range(args.steps):
            while len(warm) < len(oracle_times) and oracle_times[len(warm)] < (step + 1) * args.dt - 1e-10:
                warm.append((run.time, run.execution.references()))
            run.step(args.dt)
    except (RuntimeError, ValueError) as exc:
        if run.failure is None:
            raise
        retry = isinstance(exc, SCFFailure)
    finally:
        warm.extend([(run.time, run.execution.references())] * (len(oracle_times) - len(warm)))
        run.save(output, requested_steps=args.steps)
    record = dict(mode=mode, initial_imom_reference=restart, completed_steps=len(run.frames), failure=run.failure,
                  wall_seconds=perf_counter() - start, scf_attempts=dict(stats),
                  max_energy_drift_Ha=max((abs(f["total_energy"] - energy0) for f in run.frames), default=0.),
                  inverted_frames=sum(int(f["energies"][1] < f["energies"][0]) for f in run.frames))
    return record, retry, warm


def diagnose(oracle_frames, warm, args):
    results = []
    for i, (time, positions, densities) in enumerate(zip(oracle_frames["time"], oracle_frames["positions"],
                                                         oracle_frames["densities"])):
        warm_time, refs = warm[i]
        record = dict(time_au=float(time), rt_gap_Ha=float(oracle_frames["gap"][i]),
                      hop_step=bool(oracle_frames["hop"][i]), warm_time_au=warm_time, starts={})
        for name, seed, density in (("cold", None, None), ("warm", refs, None), ("rt_density", refs, densities)):
            if name == "warm" and seed is None:
                record["starts"][name] = {"status": "missing"}
                continue
            stats = Counter()
            try:
                fields = solve_pair(positions, args.xc, "imom", stats, warm=seed, densities=density)
                entry = dict(status="converged", energies_Ha=[float(field.e_tot) for field in fields],
                             gap_Ha=float(fields[1].e_tot - fields[0].e_tot),
                             matches_warm_root=all(occupation_overlap(f, r) >= .5 for f, r in zip(fields, refs))
                             if refs is not None else None)
            except (RuntimeError, ValueError) as exc:
                entry = dict(status="failed", failure=type(exc).__name__, message=str(exc))
            record["starts"][name] = dict(entry, scf_attempts=dict(stats))
        results.append(record)
    return results


def outcome(path, horizon):
    if path is None or not path.is_file():
        return "missing"
    with np.load(path, allow_pickle=False) as data:
        time = data["time"]
        if (len(time) and time[-1] >= horizon - 1e-10) or (horizon == 0 and data["completed"].item()):
            return "completed"
        return "failed" if data["failed_step"].item() >= 0 else "partial"


def failure_rates(samples):
    rates = {}
    for method in ("static", "rt"):
        counts = Counter(row[method] for row in samples)
        failures, known = counts["failed"], counts["failed"] + counts["completed"]
        ci = binomtest(failures, known).proportion_ci() if known else None
        rates[method] = dict(counts=dict(counts), failure_rate=failures / known if known else None,
                             ci95=[ci.low, ci.high] if known else None)
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ic", type=Path, default=PBE_IC)
    parser.add_argument("--xc", default="pbe")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, help="stop before this sample (default: end of archive)")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--dt", type=float, default=10., help="BOMD step in atomic units")
    parser.add_argument("--n-substeps", type=int, help="substeps per BOMD step (default: widths at most 0.4 a.u.)")
    parser.add_argument("--occupation", choices=("mom", "imom"), default="mom")
    parser.add_argument("--hop-tolerance", type=float, default=1e-4)
    parser.add_argument("--frustrated-hop", choices=("spin_flip", "reverse_momentum"), default="spin_flip")
    parser.add_argument("--rt-directory", type=Path, help="paired RT trajectories and optional .oracle.npz files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coords, vel, spins, masses = load_initial_conditions(args.ic)
    stop = len(coords) if args.stop is None else args.stop
    if (not 0 <= args.start < stop <= len(coords) or args.steps < 0 or not np.isfinite(args.dt) or args.dt <= 0
            or (args.n_substeps is not None and args.n_substeps < 1) or not 0 < args.hop_tolerance < 1):
        parser.error("choose a valid sample range, positive stepsizes and a hop tolerance between zero and one")
    if args.n_substeps is None:
        args.n_substeps = ceil(args.dt / .4)
    args.output.mkdir(parents=True, exist_ok=True)
    samples = []
    horizon = args.steps * args.dt
    for i in range(args.start, stop):
        output = args.output / f"trajectory_{i + 1:03d}.npz"
        rt = None if args.rt_directory is None else args.rt_directory / output.name
        oracle_path = rt.with_suffix(".oracle.npz") if rt is not None else None
        oracle = {"time": []}
        if oracle_path is not None and oracle_path.is_file():
            with np.load(oracle_path, allow_pickle=False) as data:
                oracle = {key: data[key][data["time"] <= horizon + 1e-10] for key in data.files}
        attempts, warm = [], [(None, None)] * len(oracle["time"])
        try:
            initial, nuclei = prepare(coords[i], vel[i], 1., xc=args.xc, masses=masses)
        except (RuntimeError, ValueError) as exc:
            attempts.append(dict(completed_steps=0, failure=(0, type(exc).__name__, str(exc))))
            save_initial_failure(output, args.steps, exc)
        else:
            record, retry, warm = attempt(initial, nuclei, spins[i], args, output, oracle["time"])
            attempts.append(record)
            if retry:
                output.replace(output.with_suffix(".primary.npz"))
                record, _, warm = attempt(initial, nuclei, spins[i], args, output, oracle["time"], restart=True)
                attempts.append(record)
        samples.append(dict(index=i, static=outcome(output, horizon), rt=outcome(rt, horizon), attempts=attempts,
                            oracle=diagnose(oracle, warm, args) if len(oracle["time"]) else []))
        print(output, flush=True)
    paired = Counter(f"{row['static']}/{row['rt']}" for row in samples)
    oracle_counts = Counter(f"{name}/{result['status']}" for row in samples for frame in row["oracle"]
                            for name, result in frame["starts"].items())
    report = dict(horizon_au=horizon, dt_au=args.dt, xc=args.xc, occupation=args.occupation,
                  frustrated_hop=args.frustrated_hop, n_substeps=args.n_substeps, failure_rates=failure_rates(samples),
                  paired_outcomes=dict(paired), oracle_outcomes=dict(oracle_counts), samples=samples)
    (args.output / "statistics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
