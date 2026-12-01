"""Molecular analytic and signed-probe nonadiabatic couplings."""

import json
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf

from radiant import LocalExecution, MASH, NuclearState, OrbitalState, PaperFD, PySCFProvider, Trajectory, ZVectorNAC
from radiant.core.coupling import ZeroNACError
from radiant.core.overlap import dto_pair, overlap_coupling, pair_overlap
from radiant.core.propagation import CNOptions
from radiant.core.transport import transport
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
        execution = self.pair("lda")
        probe = ZVectorNAC(tolerance=1e-11)
        reference = probe.compute(execution)
        phi = .25 * np.pi
        ground, excited = execution.gauge
        execution.gauge = (OrbitalState((ground.coefficients[0] * np.exp(1j * phi),), ground.occupations),
                           excited)
        assert_allclose(probe.compute(execution).raw, -1j * reference.raw, atol=1e-10, rtol=0)

    def test_negative_curvature_uses_minres(self):
        execution = self.pair("lda", promote_ground=True)
        probe = ZVectorNAC(tolerance=1e-10)
        with patch.object(probe, "_solve_indefinite_restricted",
                          wraps=probe._solve_indefinite_restricted) as fallback:
            result = probe.compute(execution)
        fallback.assert_called_once()
        hessian, delta, targets = fallback.call_args.args
        solutions = probe._solve_indefinite_restricted(hessian, delta, targets)
        assert_allclose(hessian(solutions), targets, atol=1e-9, rtol=0)
        self.assertTrue(np.isfinite(result.raw).all())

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
