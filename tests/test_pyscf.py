"""Native PySCF and independent fixed-X energy differences; PySCF is required."""

from copy import deepcopy
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf import dft, gto, lib, scf

from radiant import LocalExecution, MASH, NuclearState, Trajectory, ZVectorNAC, load_checkpoint, save_checkpoint
from radiant.backends.pyscf import PySCFProvider, _GEOM_CACHE
from radiant.core.propagation import CNOptions, crank_nicolson
from radiant.core.state import OrbitalState
from radiant.core.transport import lowdin, transport
from test_backend_validation import SOLVENT_ERROR


def mean_field(kind, *, open_shell=False, xc="b3lyp"):
    mol = gto.M(atom="H 0 0 0" if open_shell else "H 0 0 0; H .2 0 1.4",
                basis="6-31g", unit="Bohr", spin=int(open_shell), verbose=0)
    mf = {"rhf":scf.RHF,"rks":dft.RKS,"uhf":scf.UHF,"uks":dft.UKS}[kind](mol)
    if kind.endswith("ks"):
        mf.xc = xc
        mf.grids.level = 1
        mf.grids.prune = None
    mf.chkfile = None
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.kernel()
    return mf


def fixed_x_force(mf, state):
    """Differentiate native energies on freshly built grids."""
    origin, overlap = mf.mol.atom_coords(), mf.get_ovlp()
    force = np.empty_like(origin)
    h = 1e-4
    for index in np.ndindex(origin.shape):
        energies = []
        for sign in (1, -1):
            positions = origin.copy()
            positions[index] += sign * h
            mol = mf.mol.set_geom_(positions, unit="Bohr", inplace=False)
            trial = deepcopy(mf).reset(mol)
            density = transport(state, overlap, trial.get_ovlp()).density()
            energies.append(trial.energy_tot(dm=density))
        force[index] = -(energies[0] - energies[1]) / (2 * h)
    return force


class PySCFTests(unittest.TestCase):
    def test_native_complex_fock_energy_and_fixed_x_forces(self):
        for kind in ("rhf", "rks", "uhf", "uks"):
            with self.subTest(kind=kind):
                provider = PySCFProvider(mean_field(kind))
                inverse, _ = lowdin(provider.overlap)
                rng = np.random.default_rng(42)
                q = np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))[0]
                c = inverse@q[:, :1]
                state = OrbitalState((c, c.conj()) if provider.unrestricted else (c,),
                    ([1], [1]) if provider.unrestricted else ([2],))
                dm = state.density()
                native = provider.mf.get_hcore()+provider.mf.get_veff(dm=dm)
                assert_allclose(provider.fock(dm),native,atol=1e-12,rtol=0)
                self.assertAlmostEqual(provider.energy(state),provider.mf.energy_tot(dm=dm),places=12)
                assert_allclose(provider.forces(state), fixed_x_force(provider.mf, state), atol=2e-7, rtol=0)

    def test_paper_real_is_explicit_and_differs_for_complex_density(self):
        mf=mean_field("rhf")
        native=PySCFProvider(mf)
        paper=PySCFProvider(mf,density_convention="paper_real")
        inv,_=lowdin(native.overlap)
        c=inv@np.array([[1.],[.5j],[.2],[.1j]])
        c/=np.linalg.norm(lowdin(native.overlap)[1]@c)
        state=OrbitalState((c,),([2],))
        dm=state.density()
        assert_allclose(paper.fock(dm),mf.get_hcore()+mf.get_veff(dm=dm.real),atol=1e-12,rtol=0)
        self.assertGreater(np.linalg.norm(native.fock(dm)-paper.fock(dm)),1e-3)
        origin, overlap = paper.positions, paper.overlap
        energies=[]
        for sign in (1,-1):
            trial=deepcopy(paper)
            positions=origin.copy(); positions[0,2]+=sign*1e-4
            trial.prepare_geometry(positions)
            energies.append(trial.energy(transport(state,overlap,trial.overlap)))
        self.assertAlmostEqual(paper.forces(state)[0,2],-(energies[0]-energies[1])/2e-4,places=7)

    def test_stationary_gradient_and_empty_spin(self):
        for kind in ("rhf", "rks", "uhf", "uks"):
            mf=mean_field(kind,open_shell=kind.startswith("u"))
            provider=PySCFProvider(mf)
            state=provider.initial_state()
            grad=mf.nuc_grad_method()
            if kind.endswith("ks"):
                grad.grid_response=True
            assert_allclose(provider.forces(state),-grad.kernel(),atol=2e-7,rtol=0)
            if provider.unrestricted:
                self.assertEqual(state.coefficients[1].shape[1],0)
            result, diagnostics=crank_nicolson(state,provider.overlap,provider.fock,0.,.1,
                                               options=CNOptions(tolerance=1e-11))
            assert_allclose(result.density(),state.density(),atol=1e-9,rtol=0)
            self.assertLess(diagnostics.residual,1e-11)

    def test_geometry_preserves_settings_and_unsupported_models_fail(self):
        mf=mean_field("rks")
        provider=PySCFProvider(mf)
        positions=provider.positions.copy(); positions[1,2]+=.01
        provider.prepare_geometry(positions)
        self.assertEqual(provider.mf.xc,mf.xc)
        self.assertEqual(provider.mf.grids.level,1)
        self.assertIsNone(provider.mf.grids.prune)
        assert_allclose(mf.mol.atom_coords(),[[0,0,0],[.2,0,1.4]],atol=1e-15)
        mf.converged=False
        with self.assertRaises(ValueError):
            PySCFProvider(mf)

    def test_implicit_solvent_is_rejected_before_provider_setup(self):
        from pyscf.solvent import PCM, ddCOSMO

        mf = mean_field("rhf")
        for wrap in (ddCOSMO, PCM):
            with self.subTest(model=wrap.__name__):
                with self.assertRaisesRegex(ValueError, SOLVENT_ERROR):
                    PySCFProvider(wrap(mf))

    def test_range_separated_complex_forces_and_unequal_spins(self):
        for unrestricted in (False,True):
            mol=gto.M(atom="He 0 0 0; H .2 0 1.4",basis="6-31g",unit="Bohr",
                      charge=0 if unrestricted else 1,spin=int(unrestricted),verbose=0)
            mf=(dft.UKS if unrestricted else dft.RKS)(mol,xc="wb97x")
            mf.grids.level=1;mf.grids.prune=None;mf.chkfile=None;mf.kernel()
            provider=PySCFProvider(mf)
            inverse,_=lowdin(provider.overlap)
            rng=np.random.default_rng(23)
            q=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))[0]
            state=OrbitalState((inverse@q[:,:2],inverse@q[:,2:3]) if unrestricted else (inverse@q[:,:1],),
                               ([1,1],[1]) if unrestricted else ([2],))
            force=provider.forces(state)
            original,overlap=provider.positions,provider.overlap
            for axis in (0,2):
                energies=[]
                for sign in (1,-1):
                    trial=deepcopy(provider);positions=original.copy();positions[0,axis]+=sign*1e-4
                    trial.prepare_geometry(positions)
                    energies.append(trial.energy(transport(state,overlap,trial.overlap)))
                assert_allclose(force[0,axis],-(energies[0]-energies[1])/2e-4,atol=2e-7,rtol=0)

    def test_fock_and_nac_share_ao_blocks_under_fluctuating_rss(self):
        mf = mean_field("rks", xc="pbe")
        mf.small_rho_cutoff = 0.
        mf.max_memory = 1000
        first, second = (PySCFProvider(mf) for _ in range(2))
        ground = first.initial_state()
        excited = OrbitalState((mf.mo_coeff[:, :2],), ([1, 1],))
        positions = first.positions
        positions[1, 2] += .031
        overlap = mf.get_ovlp()
        first.forces(first.initial_state())
        with patch.dict(_GEOM_CACHE, clear=True):
            new_overlap = first.prepare_geometry(positions)
            second.prepare_geometry(positions)
        self.assertIs(first._blocks, second._blocks)
        execution = LocalExecution((first, second), tuple(transport(s, overlap, new_overlap) for s in (ground, excited)))
        dm = execution.states[0].density()
        rss = cycle((50., 989., 999.9, 500., 998.))
        ni_type = dft.numint.NumInt
        with (
            patch.object(lib, "current_memory", side_effect=lambda: (next(rss), 0)),
            patch.object(ni_type, "eval_ao", wraps=ni_type.eval_ao) as eval_ao,
        ):
            with patch.object(first.mf, "get_veff", wraps=first.mf.get_veff) as evaluate:
                execution.observe(forces=False)
                cached = first._veff_cache
                ZVectorNAC().compute(execution)
                evaluate.assert_called_once()
                self.assertIs(first._veff_cache, cached)
            slots = set(first._blocks)
            self.assertEqual(slots, {(mf.mol.nao, 1), (mf.mol.nao, 2)})
            for scale in (1.001, .999, 1.002):
                for provider in execution.providers:
                    provider.fock(scale * dm)
                ZVectorNAC().compute(execution)
                self.assertEqual(set(first._blocks), slots)
            self.assertCountEqual([call.kwargs["deriv"] for call in eval_ao.call_args_list], [1, 2])
        self.assertIs(type(first.mf._numint), ni_type)
        self.assertIs(type(second.mf._numint), ni_type)

    def test_semilocal_checkpoint_roundtrip_with_shared_geometry(self):
        mf = mean_field("rks", xc="pbe")
        mf.small_rho_cutoff = 0.
        templates = tuple(PySCFProvider(mf) for _ in range(2))
        ground = templates[0].initial_state()
        excited = OrbitalState((mf.mo_coeff[:, :2],), ([1, 1],))
        execution = LocalExecution(deepcopy(templates), (ground, excited))
        momentum = np.zeros_like(execution.positions)
        momentum[1, 2] = .5
        nuclei = NuclearState(execution.positions, momentum, [1836., 1836.])
        original = Trajectory(execution, nuclei, method=MASH([.6, 0., .8]), nac=ZVectorNAC(),
                              coupling="geometric")
        with patch.dict(_GEOM_CACHE, clear=True), TemporaryDirectory() as folder:
            original.run(2, .02)
            path = Path(folder) / "restart.npz"
            save_checkpoint(original, path)
            resumed = load_checkpoint(path, templates)
            first, second = resumed.execution.providers
            self.assertTrue(first._standard_ks() and second._standard_ks())
            self.assertTrue(_GEOM_CACHE)
            self.assertIs(first._blocks, second._blocks)
            original.run(2, .02)
            resumed.run(2, .02)
        self.assertEqual(original.hop_events, resumed.hop_events)
        self.assertEqual(len(original.frames), 4)
        self.assertEqual(len(resumed.frames), 4)
        for expected, actual in zip(original.frames, resumed.frames):
            for key in expected:
                assert_allclose(actual[key], expected[key], atol=1e-13, rtol=0, err_msg=key)

    def test_range_separated_complex_density_on_shared_geometry(self):
        for kind in ("rks", "uks"):
            with self.subTest(kind=kind):
                mf = mean_field(kind, xc="wb97x")
                mf.small_rho_cutoff = 0.
                first, second = (PySCFProvider(mf) for _ in range(2))
                positions = first.positions
                positions[1, 2] += .021
                with patch.dict(_GEOM_CACHE, clear=True):
                    first.prepare_geometry(positions)
                    second.prepare_geometry(positions)
                    self.assertEqual(len(_GEOM_CACHE), 1)
                self.assertIs(first._blocks, second._blocks)
                self.assertIs(first.mf.grids.coords, second.mf.grids.coords)
                self.assertIsNot(first.mf.mol, second.mf.mol)
                self.assertIsNotNone(second.mf._opt)
                self.assertIsNone(second.mf._eri)

                inverse, _ = lowdin(first.overlap)
                c = inverse @ np.array([[1.], [.5j], [.2], [.1j]]) / np.sqrt(1.3)
                state = (OrbitalState((c, c.conj()), ([1], [1])) if first.unrestricted
                         else OrbitalState((c,), ([2],)))
                dm = state.density()
                native = mf.reset(mf.mol.set_geom_(positions, unit="Bohr", inplace=False))
                fock = native.get_hcore() + native.get_veff(dm=dm)
                energy, force = native.energy_tot(dm=dm), fixed_x_force(native, state)
                for provider in (first, second):
                    assert_allclose(provider.fock(dm), fock, atol=1e-12, rtol=0)
                    assert_allclose(provider.energy(state), energy, atol=1e-12, rtol=0)
                    assert_allclose(provider.forces(state), force, atol=2e-7, rtol=0)

                second.mf._numint.omega = native._numint.omega = .45
                updated = second.fock(dm)
                self.assertGreater(np.max(abs(updated - fock)), 1e-4)
                assert_allclose(updated, native.get_hcore() + native.get_veff(dm=dm), atol=1e-12, rtol=0)

    def test_semilocal_complex_density_and_cache_invalidation(self):
        for xc, other_xc in (("pbe", "lda"), ("lda", "pbe")):
            with self.subTest(xc=xc):
                mf = mean_field("rks", xc=xc)
                mf.small_rho_cutoff = 0.
                provider = PySCFProvider(mf)
                inverse, _ = lowdin(provider.overlap)
                state = OrbitalState((inverse @ np.array([[1.], [.5j], [.2], [.1j]]) / np.sqrt(1.3),), ([2],))
                dm = state.density()
                ni_type = dft.numint.NumInt
                with patch.object(provider.mf, "get_veff", wraps=provider.mf.get_veff) as evaluate:
                    assert_allclose(provider.fock(dm), mf.get_hcore() + mf.get_veff(dm=dm), atol=1e-12, rtol=0)
                    assert_allclose(provider.energy(state), mf.energy_tot(dm=dm), atol=1e-12, rtol=0)
                    assert_allclose(provider.forces(state), fixed_x_force(mf, state), atol=2e-7, rtol=0)
                    evaluate.assert_called_once()
                    supplied = evaluate.call_args.args[1]
                    self.assertEqual(supplied.dtype, np.dtype("float64"))
                    assert_allclose(supplied, dm.real, atol=0., rtol=0.)
                    self.assertIs(type(provider.mf._numint), ni_type)

                    slot, = provider._blocks
                    cached = provider._blocks[slot]
                    provider.mf.grids.coords = provider.mf.grids.coords.copy()
                    provider.fock(dm)
                    self.assertEqual(evaluate.call_count, 2)
                    self.assertIsNot(provider._blocks[slot], cached)
                    self.assertIs(provider._blocks[slot][0], provider.mf.grids.coords)
                    provider.mf.xc = mf.xc = other_xc
                    expected = mf.get_hcore() + mf.get_veff(dm=dm)
                    assert_allclose(provider.fock(dm), expected, atol=1e-12, rtol=0)
                    self.assertEqual(evaluate.call_count, 3)
                    provider.mf._numint.omega = 0.
                    assert_allclose(provider.fock(dm), expected, atol=1e-12, rtol=0)
                    self.assertEqual(evaluate.call_count, 4)
                    self.assertIs(type(provider.mf._numint), ni_type)
                    assert_allclose(provider.fock(dm.real), expected, atol=1e-12, rtol=0)
                    self.assertEqual(evaluate.call_count, 4)

                clone = deepcopy(provider)
                self.assertEqual(clone._blocks, {})
                self.assertIsNone(clone._veff_cache)
                self.assertIsNot(clone.mf._opt, provider.mf._opt)
                assert_allclose(clone.fock(dm), expected, atol=1e-12, rtol=0)

                def fail(*args):
                    self.assertIsNot(type(provider.mf._numint), ni_type)
                    raise RuntimeError("Potential evaluation failed")

                with (
                    patch.object(provider.mf, "get_veff", side_effect=fail),
                    self.assertRaisesRegex(RuntimeError, "Potential evaluation failed"),
                ):
                    provider.fock(1.01 * dm)
                self.assertIs(type(provider.mf._numint), ni_type)

                provider.mf.small_rho_cutoff = mf.small_rho_cutoff = 1e-4
                self.assertFalse(provider._standard_ks())
                positions = provider.positions
                positions[1, 2] += .01
                with patch.dict(_GEOM_CACHE, clear=True):
                    provider.prepare_geometry(positions)
                    self.assertEqual(len(_GEOM_CACHE), 0)
                self.assertIsNone(provider.mf.grids.coords)
                self.assertEqual(provider._blocks, {})
                self.assertIsNone(provider._veff_cache)
                mf.reset(mf.mol.set_geom_(positions, unit="Bohr", inplace=False))
                assert_allclose(provider.fock(dm), mf.get_hcore() + mf.get_veff(dm=dm.real), atol=1e-12, rtol=0)
                self.assertIs(type(provider.mf._numint), ni_type)


if __name__ == "__main__":
    unittest.main()
