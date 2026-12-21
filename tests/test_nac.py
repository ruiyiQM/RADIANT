"""Molecular analytic and signed-probe nonadiabatic couplings."""

from copy import deepcopy
import json
from itertools import product
from pathlib import Path
from runpy import run_path
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf
from pyscf.data import nist
from scipy.linalg import expm

from radiant import LocalExecution, MASH, NuclearState, OrbitalState, PaperFD, PySCFProvider, Trajectory, ZVectorNAC
from radiant import driver
from radiant.backends import pyscf_nac
from radiant.core.coupling import ZeroNACError, geometric_overlap
from radiant.core.overlap import dto_pair, overlap_coupling, pair_overlap, polar_overlap, singlet_overlap
from radiant.core.propagation import CNOptions
from radiant.core.transport import lowdin_decomposition, transport
from toy_provider import ToyProvider


class FDTests(unittest.TestCase):
    def test_selected_recomputed_table1_direction_benchmark(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "data" / "table1_recomputed.npz"
        with np.load(path, allow_pickle=False) as fixture:
            mol=gto.M(atom=list(zip(("N","N","H","H"),fixture["positions_bohr"])),
                      basis="6-31g*",unit="Bohr",verbose=0)
            mf=scf.RHF(mol);mf.chkfile=None;mf.kernel()
            assert_allclose(mf.get_ovlp(),fixture["overlap"],atol=1e-12,rtol=0)
            states=tuple(OrbitalState((fixture[name+"_coeff"],),(fixture[name+"_occ"],))
                         for name in ("ground","excited"))
            execution=LocalExecution([PySCFProvider(mf,density_convention="paper_real") for _ in states],states)
            analytic = ZVectorNAC().compute(execution)
            self.assertGreater(abs(np.sum(analytic.real_direction * fixture["static_direction"])), 1 - 1e-7)
            for dt,expected in zip(fixture["dt_au"],fixture["absolute_dot"]):
                result=PaperFD(dt=float(dt),subtract_drift=False,options=CNOptions(tolerance=1e-6,max_iterations=40)).compute(execution)
                dot=np.sum(result.real_direction*fixture["static_direction"])
                self.assertGreater(dot,0.)
                assert_allclose(dot,expected,atol=1e-12,rtol=0)
                self.assertEqual(execution.time,0.)

    def test_native_pyscf_signed_probe_matches_frozen_paper_axis(self):
        fixture=json.loads((Path(__file__).parent/"fixtures/paper_signed_fd.json").read_text())
        mol=gto.M(atom=fixture["atom"],basis=fixture["basis"],unit=fixture["unit"],
                  charge=fixture["charge"],verbose=0)
        mf=scf.RHF(mol);mf.chkfile=None;mf.kernel()
        states=tuple(OrbitalState((np.array(c,dtype=complex),),(f,)) for c,f in
                     zip(fixture["coefficients_real"],fixture["occupations"]))
        execution=LocalExecution([PySCFProvider(mf,density_convention="paper_real"),
                                  PySCFProvider(mf,density_convention="paper_real")],states)
        probe=PaperFD(displacement=fixture["displacement"],dt=fixture["dt"],alpha=fixture["alpha"],subtract_drift=False,
                      options=CNOptions(tolerance=fixture["tolerance"],max_iterations=fixture["max_iterations"]))
        result=probe.compute(execution)
        assert_allclose(result.real_direction,fixture["expected_direction"],atol=1e-12,rtol=0)
        self.assertEqual(execution.time,0.)
        nuclei=NuclearState(mol.atom_coords(),np.zeros((2,3)),[7294.,1836.])
        run=Trajectory(execution,nuclei,method=MASH([0.,0.,1.]))
        self.assertIsInstance(run.nac, ZVectorNAC)
        run.run(3,.05,n_substeps=2)
        assert_allclose([f["time"] for f in run.frames],np.arange(1,4)*.05,atol=0,rtol=0)
        self.assertTrue(np.isfinite(run.frames[-1]["total_energy"]))

    def test_signed_independent_probe_and_central_state_restore(self):
        ToyProvider.trace=[]
        run=LocalExecution([ToyProvider(0),ToyProvider(1)],alphas=[80.,40.],time=2.)
        before=run.snapshot()
        result=PaperFD(subtract_drift=False).compute(run)
        assert_allclose(np.linalg.norm(result.real_direction),1.,atol=1e-12)
        self.assertTrue(np.iscomplexobj(result.raw))
        self.assertEqual(run.time,2.)
        self.assertEqual({round(t,12) for _,t,_,_ in ToyProvider.trace},{-2.,2.,6.})
        for provider in run.providers:
            self.assertIsNone(provider.cache)
        for a,b in zip(run.states,before.states):
            assert_allclose(a.density(),b.density(),atol=0)
        baseline=LocalExecution([ToyProvider(0),ToyProvider(1)],alphas=[1.,1.],time=2.)
        assert_allclose(PaperFD(subtract_drift=False).compute(baseline).raw,result.raw,atol=1e-12,rtol=0)
        with self.assertRaises(ValueError):
            PaperFD(steps=2)
        with self.assertRaises(ZeroNACError):
            PaperFD().compute(run)
        self.assertEqual(run.time, 2.)

    def test_drift_subtraction_rejects_overlap_scaling_noise(self):
        run = LocalExecution([ToyProvider(0), ToyProvider(1)], alphas=[80., 40.], time=2.)
        eps = np.finfo(float).eps
        for scale in (1. - 2 * eps, 1., 1. + 2 * eps, .99992):
            def scaled_overlap(left, right):
                overlap = pair_overlap(left.gauge, right.gauge, np.eye(2))
                if not np.array_equal(left.providers[0].positions, right.providers[0].positions):
                    # Positive scaling leaves the polar factor unchanged.
                    overlap *= scale
                return overlap

            with self.subTest(scale=scale), patch.object(run, "overlap", side_effect=scaled_overlap):
                with self.assertRaises(ZeroNACError):
                    PaperFD().compute(run)
            self.assertEqual(run.time, 2.)

    def test_drift_subtraction_retains_small_physical_couplings(self):
        run = LocalExecution([ToyProvider(0), ToyProvider(1)])
        for displacement, coupling, phase in product((.01, .001), (1e-10, 1e-9, 1e-8), (1., 1j)):
            def rotating_overlap(left, right):
                dx = right.providers[0].positions[0, 0] - left.providers[0].positions[0, 0]
                # The signed-time rotation is common drift. The x slope is the NAC.
                angle = .125 * (right.time - left.time) + coupling * dx
                c, s = np.cos(angle), np.sin(angle)
                return np.array([[c, phase * s], [-np.conj(phase) * s, c]])

            with (
                self.subTest(displacement=displacement, coupling=coupling, phase=phase),
                patch.object(run, "overlap", side_effect=rotating_overlap),
            ):
                result = PaperFD(displacement=displacement).compute(run)
                assert_allclose(result.raw, [[phase * coupling, 0., 0.]], atol=5e-13, rtol=.01)
                assert_allclose(abs(result.real_direction), [[1., 0., 0.]], atol=1e-12, rtol=0)
                assert_allclose(result.real_norm, coupling, atol=5e-13, rtol=.01)

    def test_zero_axis_and_failed_branch_restore_all_states(self):
        run=LocalExecution([ToyProvider(0,rate=0.),ToyProvider(1,rate=0.)])
        with self.assertRaises(ZeroNACError):
            PaperFD().compute(run)
        self.assertEqual(run.time,0.)
        run=LocalExecution([ToyProvider(0),ToyProvider(1)])
        run.providers[1].failure_time=1.
        with self.assertRaisesRegex(RuntimeError,"Injected"):
            PaperFD().compute(run)
        self.assertEqual(run.time,0.)
        assert_allclose(run.positions,[[0,0,0]],atol=0)
        self.assertTrue(all(p.cache is None for p in run.providers))


class ZVectorTests(unittest.TestCase):
    def test_geometric_short_pbe_trajectory_matches_full_probes_and_forces(self):
        root = Path(__file__).resolve().parents[1]
        example = run_path(str(root / "examples" / "run_diimide.py"))
        coords, velocity, _, masses = example["load_initial_conditions"](root / "initial_conditions/wigner_pbe_100.npz")
        options = CNOptions(tolerance=1e-9, energy_shift=-.14190177086616806, anderson_regularization=1e-18)
        electronic, _ = example["prepare"](coords[3], velocity[3], 20., xc="pbe", options=options, masses=masses)
        nac = ZVectorNAC().compute(electronic)
        dt = .4
        velocity = .006 * nac.real_direction
        rate = np.sum(velocity * nac.raw)
        z = .2 * dt * abs(rate)
        transverse = -np.sqrt(1 - z*z) * np.array([rate.real, rate.imag]) / abs(rate)
        spin = [*transverse, z]
        nuclei = NuclearState(electronic.positions, masses[:, None] * velocity, masses)

        def make_run():
            return Trajectory(deepcopy(electronic), nuclei, method=MASH(spin, frustrated_hop="reverse_momentum"),
                              nac=ZVectorNAC(), coupling="geometric", hop_tolerance=1e-4)

        baseline, optimized = make_run(), make_run()
        baseline._selective_forces = False
        with patch.object(driver, "_midpoint_stays_on_surface", return_value=False):
            baseline.run(3, dt)
        optimized.run(3, dt)
        self.assertEqual([event[4] for event in baseline.hop_events], ["accepted"])
        self.assertLess(baseline.hop_events[0][1], dt)
        self.assertEqual(baseline.hop_events, optimized.hop_events)
        for key in ("positions", "momenta", "energies", "spin", "overlap", "total_energy"):
            assert_allclose([f[key] for f in baseline.frames], [f[key] for f in optimized.frames], atol=1e-13, rtol=0)

    def test_cached_and_uncached_hopping_trajectories_agree(self):
        execution = self.pair("pbe")
        for provider in execution.providers:
            provider.mf.small_rho_cutoff = 0.
            self.assertTrue(provider._standard_ks())
        nac = ZVectorNAC().compute(execution)
        velocity = .006 * nac.real_direction
        rate = np.sum(velocity * nac.raw)
        dt = .4
        z = .2 * dt * abs(rate)
        transverse = -np.sqrt(1 - z*z) * np.array([rate.real, rate.imag]) / abs(rate)
        masses = np.array([10., 10.])
        nuclei = NuclearState(execution.positions, masses[:, None] * velocity, masses)

        def run():
            trajectory = Trajectory(deepcopy(execution), nuclei, method=MASH([*transverse, z]),
                                    nac=ZVectorNAC(), coupling="geometric", hop_tolerance=1e-4)
            trajectory.run(3, dt)
            return trajectory

        cached = run()
        with patch.object(PySCFProvider, "_standard_ks", return_value=False):
            uncached = run()
        self.assertEqual([event[4] for event in cached.hop_events], ["accepted"])
        self.assertEqual(cached.hop_events, uncached.hop_events)
        self.assertEqual(len(cached.frames), 3)
        self.assertEqual(len(uncached.frames), 3)
        tolerances = dict(positions=1e-13, momenta=1e-13, spin=5e-13, overlap=5e-13,
                          energies=1e-12, total_energy=1e-12)
        for key, tolerance in tolerances.items():
            assert_allclose([f[key] for f in cached.frames], [f[key] for f in uncached.frames],
                            atol=tolerance, rtol=0)

    def pair(self, model, *, promote_ground=False):
        mol = gto.M(atom="He 0 0 0; H .25 0 1.5", basis="6-31g", unit="Bohr", charge=1, verbose=0)
        mf = scf.RHF(mol) if model == "hf" else dft.RKS(mol, xc=model)
        if model != "hf":
            mf.grids.level = 2
        mf.chkfile = None
        mf.max_memory = 1000
        mf.conv_tol = 1e-14
        mf.conv_tol_grad = 1e-11
        mf.kernel()
        c = mf.mo_coeff
        ground = OrbitalState((c[:, 1:2] if promote_ground else c[:, :1],), ([2],))
        excited = OrbitalState((c[:, [1, 0]] if promote_ground else c[:, :2],), ([1, 1],))
        return LocalExecution([PySCFProvider(mf) for _ in range(2)], (ground, excited))

    def test_direct_response_matches_static_displaced_overlaps(self):
        for model, tolerance in (("hf", 2e-7), ("lda", 1e-4), ("b3lyp", 1e-4)):
            with self.subTest(model=model):
                execution = self.pair(model)
                provider = execution.providers[0]
                analytic = ZVectorNAC(tolerance=1e-11).compute(execution).raw
                endpoints = []
                h = 1e-4
                for sign in (-1, 1):
                    positions = execution.positions
                    positions[1, 2] += sign * h
                    mf = provider.mf.copy().reset(provider.mf.mol.set_geom_(positions, unit="Bohr", inplace=False))
                    mf.kernel(dm0=execution.states[0].density().real)
                    displaced = PySCFProvider(mf)
                    excited = transport(execution.states[1], provider.overlap, displaced.overlap)
                    gauge = dto_pair((displaced.initial_state(), excited), displaced.overlap,
                                     reference=execution.gauge, align_all=True,
                                     cross=provider.cross_overlap(provider.mf.mol, mf.mol))
                    endpoints.append((mf.mol, gauge))
                (left_mol, left), (right_mol, right) = endpoints
                raw = pair_overlap(left, right, provider.cross_overlap(left_mol, right_mol))
                finite_difference = overlap_coupling(raw, 2 * h)[2][0, 1]
                assert_allclose(analytic[1, 2], finite_difference, atol=tolerance, rtol=0)

    def test_state_rephasing_preserves_complex_dto_coupling(self):
        probe = ZVectorNAC(tolerance=1e-11)
        for model in ("lda", "hf"):
            execution = self.pair(model)
            reference = probe.compute(execution).raw
            gauge = execution.gauge
            for phi, chi in ((.25 * np.pi, 0.), (0., .4), (.25 * np.pi, .4)):
                with self.subTest(model=model, ground_phase=phi, excited_phase=chi):
                    execution.gauge = tuple(
                        OrbitalState((state.coefficients[0] * np.exp(1j * phase),), state.occupations)
                        for state, phase in zip(gauge, (phi, chi))
                    )
                    expected = np.exp(2j * (chi - phi)) * reference
                    assert_allclose(probe.compute(execution).raw, expected, atol=1e-10, rtol=0)

    def test_negative_curvature_uses_minres(self):
        execution = self.pair("lda", promote_ground=True)
        probe = ZVectorNAC(tolerance=1e-10)
        with patch.object(probe, "_solve_indefinite_restricted",
                          wraps=probe._solve_indefinite_restricted) as fallback:
            result = probe.compute(execution)
        fallback.assert_called_once()
        hessian, delta, targets = fallback.call_args.args
        with patch.object(pyscf_nac, "minres", wraps=pyscf_nac.minres) as solver:
            solutions = probe._solve_indefinite_restricted(hessian, delta, targets)
        self.assertEqual(solver.call_count, len(targets))
        self.assertTrue(all(call.kwargs["rtol"] == probe.tolerance and "x0" not in call.kwargs
                            for call in solver.call_args_list))
        assert_allclose(hessian(solutions), targets, atol=1e-9, rtol=0)
        self.assertTrue(np.isfinite(result.raw).all())

    def test_minres_warm_restart_retry_converges_tight_residual(self):
        execution = self.pair("lda", promote_ground=True)
        probe = ZVectorNAC(tolerance=1e-10)
        minres = pyscf_nac.minres
        initial, retries = [], []

        def imprecise_first_solve(operator, rhs, **kwargs):
            solution, status = minres(operator, rhs, **kwargs)
            if not initial:
                self.assertNotIn("x0", kwargs)
                solution *= .99
                initial.append(solution)
                limit = 10 * probe.tolerance * max(1., np.max(abs(rhs)))
                self.assertGreater(np.linalg.norm(operator @ solution - rhs, ord=np.inf), limit)
            elif "x0" in kwargs:
                self.assertIs(kwargs["x0"], initial[0])
                self.assertEqual(kwargs["rtol"], min(1e-12, probe.tolerance))
                retries.append(np.linalg.norm(operator @ solution - rhs, ord=np.inf))
            return solution, status

        with patch.object(pyscf_nac, "minres", side_effect=imprecise_first_solve) as solver:
            probe.compute(execution)
        self.assertEqual(solver.call_count, 3)
        self.assertEqual(len(retries), 1)
        self.assertLess(retries[0], 1e-9)

    def test_geometric_overlap_matches_real_ground_diimide_and_complex_phase(self):
        example = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "run_diimide.py"))
        torsion = np.deg2rad(145.)
        positions = np.array([[-1.19, 0., 0.], [1.19, 0., 0.], [-1.7, 1.92, 0.],
                              [1.7, 1.92 * np.cos(torsion), 1.92 * np.sin(torsion)]])
        velocity = np.array([[.001, -.001, .002], [-.001, .002, .003],
                             [.001, .003, -.002], [.001, -.002, .004]])
        dt = .4
        left, _ = example["prepare"](positions, velocity, 20., xc="pbe")
        old = left.providers[0]
        field = example["make_rks"](example["make_mol"](positions + dt * velocity), "pbe")
        field.kernel(dm0=left.states[0].density().real)
        self.assertTrue(field.converged)
        provider = PySCFProvider(field)
        excited = transport(left.states[1], old.overlap, provider.overlap)
        right = LocalExecution((provider, provider), (provider.initial_state(), excited))
        cross = provider.cross_overlap(old.mf.mol, field.mol)
        ground, excited = dto_pair(right.states, provider.overlap, reference=left.gauge, cross=cross,
                                   align_all=True)
        # Impose unequal many-electron phases on the otherwise real endpoints.
        cg, ce = (state.coefficients[0].astype(complex) for state in (ground, excited))
        cg[:, 0] *= np.exp(.1j)
        ce[:, np.flatnonzero(excited.occupations[0] == 1)[0]] *= np.exp(.95j)
        right.gauge = (OrbitalState((cg,), ground.occupations), OrbitalState((ce,), excited.occupations))

        probe = ZVectorNAC(tolerance=1e-12)
        raw = pair_overlap(left.gauge, right.gauge, cross)
        reference, _ = polar_overlap(raw)
        geometric = geometric_overlap(raw, velocity, probe.compute(left).raw, probe.compute(right).raw, dt)
        assert_allclose(geometric.diagonal(), reference.diagonal(), atol=1e-8, rtol=0)
        for i, j in ((0, 1), (1, 0)):
            self.assertGreater(abs(reference[i, j]), 1e-6)
            ratio = geometric[i, j] / reference[i, j]
            assert_allclose(abs(ratio), 1., atol=.02, rtol=0)
            self.assertGreater(np.cos(np.angle(ratio)), .9)

    def inverted_pbe_fields(self):
        example = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "run_diimide.py"))
        make_mol, make_rks = example["make_mol"], example["make_rks"]

        def reconverge(mol, previous):
            field = make_rks(mol, "pbe")
            field.conv_tol_grad = 1e-8
            reference = previous.mol, previous.mo_coeff, previous.mo_occ
            example["install_occupation_tracking"](field, reference, update=False)
            field.kernel(dm0=example["projected_density"](field, reference))
            self.assertTrue(field.converged)
            del field.get_occ, field.get_grad
            return field

        def geometry(torsion, nn, nh, angle):
            phi = np.deg2rad(torsion)
            along, across = nh * np.cos(angle), nh * np.sin(angle)
            return np.array([[-nn / 2, 0., 0.], [nn / 2, 0., 0.], [-nn / 2 + along, across, 0.],
                             [nn / 2 - along, across * np.cos(phi), across * np.sin(phi)]])

        origin = geometry(180, 2.37489189, 1.98664614, 1.84152957)
        initial, _ = example["prepare"](origin, np.zeros_like(origin), 1., xc="pbe")
        fields = [p.mf for p in initial.providers]
        # Follow the closed-shell occupation through the frontier inversion.
        for torsion, nn, nh, angle in (
                (150, 2.38347058, 1.98806949, 1.84973986), (120, 2.40652919, 1.99053191, 1.87692230),
                (110, 2.41566128, 1.99053853, 1.89271808), (100, 2.42375721, 1.98932129, 1.91500849),
                (95, 2.42665818, 1.98796322, 1.93006759)):
            positions = geometry(torsion, nn, nh, angle)
            if torsion == 95:
                positions[3] += (.05 / (nist.BOHR * nh)) * (positions[3] - positions[1])
            mol = make_mol(positions)
            fields = [reconverge(mol, field) for field in fields]
        self.assertLess(min(fields[0].mo_energy[fields[0].mo_occ == 0]),
                        max(fields[0].mo_energy[fields[0].mo_occ == 2]))
        return fields, make_mol, reconverge

    def test_twisted_diimide_pbe_avoids_imaginary_pole_and_matches_static_fd(self):
        fields, make_mol, reconverge = self.inverted_pbe_fields()
        mol, cross = fields[0].mol, PySCFProvider.cross_overlap
        positions = mol.atom_coords()
        execution = LocalExecution([PySCFProvider(field) for field in fields])
        probe = ZVectorNAC()
        with patch.object(pyscf_nac, "minres", wraps=pyscf_nac.minres) as solver:
            analytic = probe.compute(execution).raw
        solver.assert_not_called()
        metric = mol.intor_symmetric("int1e_ovlp")
        density = pyscf_nac._transition_density(*execution.gauge, metric)
        derivative = mol.intor("int1e_ipovlp", comp=3).transpose(0, 2, 1)
        electronic = np.einsum("xij,ji->x", derivative, density)
        norm = np.linalg.norm(analytic)
        self.assertLess(np.linalg.norm(analytic.sum(axis=0) + electronic) / norm, 1e-4)

        h = 1e-4
        finite_difference = np.empty_like(analytic)
        for index in np.ndindex(positions.shape):
            offset = np.zeros_like(positions)
            offset[index] = h
            endpoints = []
            for sign in (-1, 1):
                displaced = make_mol(positions + sign * offset)
                states = tuple(PySCFProvider(reconverge(displaced, f)).initial_state() for f in fields)
                gauge = dto_pair(states, displaced.intor_symmetric("int1e_ovlp"), reference=execution.gauge,
                                 cross=cross(mol, displaced), align_all=True)
                endpoints.append((displaced, gauge))
            (left_mol, left), (right_mol, right) = endpoints
            raw = pair_overlap(left, right, cross(left_mol, right_mol))
            finite_difference[index] = ((raw - raw.conj().T) / (4 * h))[0, 1]
        cosine = abs(np.vdot(analytic, finite_difference)) / (norm * np.linalg.norm(finite_difference))
        self.assertGreater(cosine, .9999)

    def test_nonstationary_complex_crks_funnel_avoids_imaginary_pole_and_matches_orbital_fd(self):
        fields, _, _ = self.inverted_pbe_fields()
        mf = fields[0]
        nocc = np.count_nonzero(mf.mo_occ == 2)
        homo = mf.mo_coeff[:, np.flatnonzero(mf.mo_occ == 2)[-1]]
        lumo, next_virtual = mf.mo_coeff[:, np.flatnonzero(mf.mo_occ == 0)[:2]].T
        core = mf.mo_coeff[:, np.flatnonzero(mf.mo_occ == 2)[:-1]]
        a, b = np.cos(.4), 1j * np.exp(.3j) * np.sin(.4)
        occupied, virtual = a * homo + b * lumo, -b.conj() * homo + a * lumo
        ground = OrbitalState((np.column_stack([core, occupied]),), (np.full(nocc, 2.),))
        active = np.cos(.3) * virtual + np.sin(.3) * next_virtual
        excited = OrbitalState((np.column_stack([core, occupied, active]),),
                               (np.r_[np.full(nocc - 1, 2.), 1., 1.],))
        execution = LocalExecution([PySCFProvider(mf) for _ in range(2)], (ground, excited))
        provider = execution.providers[0]
        overlap = provider.overlap
        inverse, half, _, _ = lowdin_decomposition(overlap)
        density = ground.density()
        self.assertGreater(np.linalg.norm(half @ density.imag @ half), .8)

        probe = ZVectorNAC(tolerance=1e-10)
        with (
            patch.object(pyscf_nac, "minres", wraps=pyscf_nac.minres) as solver,
            patch.object(probe, "_solve", wraps=probe._solve) as cg,
        ):
            raw = probe.compute(execution).raw
        solver.assert_not_called()
        cg.assert_called_once()
        targets = cg.call_args.args[2]
        self.assertTrue(np.isrealobj(targets))

        _, natural = np.linalg.eigh(half @ density.real @ half)
        c, _ = pyscf_nac._canonical(inverse @ natural[:, -nocc:], provider.fock(density.real).real, inverse, half)
        canonical = OrbitalState((c[:, :nocc],), ground.occupations)
        gauge_ground, gauge_excited = execution.gauge
        pair = dto_pair((canonical, excited), overlap, reference=(canonical, gauge_excited), cross=overlap)
        phase0 = singlet_overlap(gauge_ground, canonical, overlap)
        phase1 = singlet_overlap(pair[1], gauge_excited, overlap)
        lock = (phase0 / abs(phase0)) * (phase1 / abs(phase1))
        transition = pyscf_nac._transition_density(*pair, overlap)
        derivative = mf.mol.intor("int1e_ipovlp", comp=3).transpose(0, 2, 1)
        electronic = lock * np.einsum("xij,ji->x", derivative, transition)
        self.assertLess(np.linalg.norm(raw.sum(axis=0) + electronic) / np.linalg.norm(raw), 1e-4)

        direction = np.cos(np.arange(targets[0].size)).reshape(targets[0].shape)
        direction /= np.linalg.norm(direction)
        generator = np.zeros((c.shape[1], c.shape[1]))
        generator[nocc:, :nocc], generator[:nocc, nocc:] = direction, -direction.T
        h = 1e-4
        endpoints = []
        for sign in (-1, 1):
            rotated = OrbitalState(((c @ expm(sign * h * generator))[:, :nocc],), ground.occupations)
            endpoints.append(dto_pair((rotated, excited), overlap, reference=pair, cross=overlap, align_all=True))
        raw_overlap = pair_overlap(*endpoints, overlap)
        finite_difference = ((raw_overlap - raw_overlap.conj().T) / (4 * h))[0, 1]
        expected = np.sum(direction * (targets[0] + 1j * targets[1]))
        assert_allclose(finite_difference, expected, atol=1e-8, rtol=0)

    def test_nac_rejects_solvent_on_either_provider(self):
        from pyscf.solvent import ddCOSMO
        from test_backend_validation import SOLVENT_ERROR

        execution = self.pair("hf")
        for provider in execution.providers:
            mf = provider.mf
            provider.mf = ddCOSMO(mf)
            with self.assertRaisesRegex(ValueError, SOLVENT_ERROR):
                ZVectorNAC().compute(execution)
            provider.mf = mf

    def test_split_step_computes_analytic_nac_at_the_crossing_geometry(self):
        execution = self.pair("lda")
        momentum = np.zeros_like(execution.positions)
        momentum[1, 2] = 5.
        nuclei = NuclearState(execution.positions, momentum, [10., 10.])
        spin = [np.sqrt(1 - .01**2), 0., .01]
        run = Trajectory(execution, nuclei, method=MASH(spin), hop_tolerance=1e-8)
        calls = []
        analytic = run.nac.compute

        def at_crossing(endpoint):
            calls.append((endpoint.time, endpoint.positions, run.method.spin[2]))
            return analytic(endpoint)

        with patch.object(run.nac, "compute", at_crossing):
            run.step(.2)
        self.assertEqual(len(calls), 1)
        time, positions, sz = calls[0]
        self.assertTrue(0. < time < .2)
        self.assertTrue(-1e-8 < sz < 0.)
        self.assertGreater(positions[1, 2], nuclei.positions[1, 2])
        self.assertLess(positions[1, 2], run.nuclei.positions[1, 2])
        self.assertEqual(run.hop_events[0][1:5], (time, 1, 0, "accepted"))
        self.assertEqual(run.time, .2)
