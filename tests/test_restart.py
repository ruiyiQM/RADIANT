"""Numeric restart equivalence, malformed inputs and atomic-write regressions."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from radiant import PaperFD, PySCFProvider, ZVectorNAC
from radiant.core.execution import LocalExecution
from radiant.core.propagation import CNOptions
from radiant.core.state import NuclearState, OrbitalState
from radiant.driver import Trajectory
from radiant.methods.mash import MASH
from radiant.restart import load_checkpoint, save_checkpoint
from test_pyscf import mean_field


def make_run(mf, *, pair=True, nac=None, direction_mode="coherence", energy_shift=0.,
             anderson_regularization=1e-10, frustrated_hop="spin_flip", coupling="overlap"):
    provider = PySCFProvider(mf)
    states = [provider.initial_state()]
    if pair:
        states.append(OrbitalState((mf.mo_coeff[:, :2],), ([1., 1.],)))
    execution = LocalExecution([deepcopy(provider) for _ in states], states,
                               options=CNOptions(tolerance=1e-11, max_iterations=120, energy_shift=energy_shift,
                                                 anderson_regularization=anderson_regularization))
    momentum = np.zeros_like(provider.positions)
    momentum[-1, 2] = .5
    nuclei = NuclearState(provider.positions, momentum, [1836., 1836.])
    method = MASH([.6, 0., .8], direction_mode=direction_mode, frustrated_hop=frustrated_hop) if pair else None
    return Trajectory(execution, nuclei, method=method, nac=nac, hop_tolerance=1e-4 if pair else None,
                      coupling=coupling)


class RestartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields = (mean_field("rks"), mean_field("uks"))

    def compare(self, left, right):
        self.assertEqual(left.time, right.time)
        self.assertEqual(left.initial_time, right.initial_time)
        self.assertEqual(left.nuclear_dt, right.nuclear_dt)
        self.assertEqual(len(left.frames), len(right.frames))
        self.assertEqual(left.coupling, right.coupling)
        self.assertEqual(left.hop_tolerance, right.hop_tolerance)
        self.assertEqual(left.execution.options, right.execution.options)
        self.assertEqual(left.execution.alphas, right.execution.alphas)
        if left.nac is not None:
            self.assertIs(type(left.nac), type(right.nac))
            self.assertEqual(vars(left.nac), vars(right.nac))
        assert_allclose(left.nuclei.positions, right.nuclei.positions, atol=2e-12, rtol=0)
        assert_allclose(left.nuclei.momenta, right.nuclei.momenta, atol=2e-12, rtol=0)
        for a, b in zip(left.execution.states, right.execution.states):
            assert_allclose(a.density(), b.density(), atol=2e-12, rtol=0)
        if left.method is not None:
            self.assertEqual(left.method.direction_mode, right.method.direction_mode)
            self.assertEqual(left.method.frustrated_hop, right.method.frustrated_hop)
            assert_allclose(left.method.coefficients, right.method.coefficients, atol=2e-12, rtol=0)
            for a, b in zip(left.execution.gauge, right.execution.gauge):
                for ca, cb in zip(a.coefficients, b.coefficients):
                    assert_allclose(ca, cb, atol=2e-12, rtol=0)
        for a, b in zip(left.frames, right.frames):
            for key in a:
                assert_allclose(a[key], b[key], atol=2e-12, rtol=0)
        self.assertEqual(left.hop_events, right.hop_events)

    def test_resumed_molecular_runs_match_uninterrupted_without_scf(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "restart.npz"
            for mf, pair, nac, mode in (
                (self.fields[0], False, None, "coherence"),
                (self.fields[0], True, ZVectorNAC(tolerance=1e-10), "coherence"),
                (self.fields[0], True, PaperFD(subtract_drift=False), "principal_axis"),
                (self.fields[1], False, None, "coherence"),
            ):
                with self.subTest(model=type(mf).__name__, pair=pair, nac=type(nac).__name__):
                    full = make_run(mf, pair=pair, nac=nac, direction_mode=mode)
                    split = make_run(mf, pair=pair, nac=nac, direction_mode=mode)
                    full.run(4, .02)
                    split.run(2, .02)
                    save_checkpoint(split, path)
                    templates = make_run(mf, pair=pair).execution.providers
                    with patch.object(type(mf), "kernel", side_effect=AssertionError("SCF during restart")):
                        resumed = load_checkpoint(path, templates)
                    self.compare(split, resumed)
                    assert_allclose(resumed.observation.forces, split.observation.forces, atol=0, rtol=0)
                    for loaded, saved in zip(resumed.execution.states, split.execution.states):
                        for lc, sc in zip(loaded.coefficients, saved.coefficients):
                            assert_allclose(lc, sc, atol=0, rtol=0)
                    resumed.run(2, .02)
                    self.compare(full, resumed)

    def test_geometric_checkpoint_resumes_with_the_same_raw_overlap_and_spin(self):
        original = make_run(self.fields[0], nac=ZVectorNAC(), coupling="geometric")
        original.run(2, .02)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "geometric.npz"
            save_checkpoint(original, path)
            resumed = load_checkpoint(path, make_run(self.fields[0]).execution.providers)
            self.compare(original, resumed)
            original.run(2, .02)
            resumed.run(2, .02)
            self.compare(original, resumed)

    def test_cn_options_and_momentum_policy_roundtrip_and_legacy_defaults(self):
        mf = self.fields[0]
        nac = PaperFD(options=CNOptions(energy_shift=-.2, anderson_regularization=1e-18))
        run = make_run(mf, nac=nac, energy_shift=-.3, anderson_regularization=2e-18,
                       frustrated_hop="reverse_momentum")
        run.run(1, .02)
        templates = make_run(mf).execution.providers
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "restart.npz"
            save_checkpoint(run, path)
            resumed = load_checkpoint(path, templates)
            self.compare(run, resumed)
            resumed.run(1, .02)
            run.run(1, .02)
            self.compare(run, resumed)

            legacy = make_run(mf, nac=PaperFD(), direction_mode="principal_axis")
            legacy.run(1, .02)
            save_checkpoint(legacy, path)
            with np.load(path, allow_pickle=False) as source:
                arrays = dict(source)
            metadata = json.loads(arrays["metadata"].item())
            for options in (metadata["options"], metadata["nac"]["options"]["options"]):
                del options["energy_shift"], options["anderson_regularization"]
            del metadata["frustrated_hop"], metadata["direction_mode"], metadata["coupling"]
            arrays["metadata"] = np.array(json.dumps(metadata))
            np.savez(path, **arrays)
            resumed = load_checkpoint(path, templates)
            self.compare(legacy, resumed)
            legacy.run(1, .02)
            resumed.run(1, .02)
            self.compare(legacy, resumed)

            metadata["coupling"] = "geometric"
            arrays["metadata"] = np.array(json.dumps(metadata))
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "requires analytic ZVectorNAC"):
                load_checkpoint(path, templates)

    def test_empty_and_failed_step_checkpoints_keep_accepted_state(self):
        mf = self.fields[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"restart.npz"
            run = make_run(mf)
            save_checkpoint(run, path)
            self.compare(run, load_checkpoint(path, run.execution.providers))
            run.run(1, .02)
            saved = deepcopy(run.nuclei)
            with patch.object(PySCFProvider, "fock", side_effect=RuntimeError("Injected backend failure")):
                with self.assertRaisesRegex(RuntimeError, "Injected"):
                    run.run(1, .02)
            save_checkpoint(run, path)
            loaded = load_checkpoint(path, make_run(mf).execution.providers)
            self.assertEqual(len(loaded.frames), 1)
            self.assertEqual(loaded.failure[0], 2)
            assert_allclose(loaded.nuclei.positions, saved.positions, atol=0, rtol=0)
            loaded.run(1, .02)
            full = make_run(mf); full.run(2, .02)
            self.compare(full, loaded)

    def test_invalid_data_and_changed_model_are_rejected_without_mutating_templates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"restart.npz"
            run = make_run(self.fields[0]); run.run(1, .02)
            save_checkpoint(run, path)
            with np.load(path, allow_pickle=False) as source:
                original = {k: source[k] for k in source.files}
            templates = make_run(self.fields[0]).execution.providers
            positions = [p.positions.copy() for p in templates]
            for key in ("state0_c0", "gauge1_c0", "positions", "forces", "frame_time"):
                values = {k: v.copy() for k, v in original.items()}
                values[key].flat[0] = np.nan
                np.savez(path, **values)
                with self.subTest(field=key), self.assertRaises(ValueError):
                    load_checkpoint(path, templates)
            for key in ("frame_energies", "frame_active_state", "frame_spin", "frame_kinetic_energy", "frame_total_energy"):
                values = {k: v.copy() for k, v in original.items()}
                values[key].flat[0] += 1
                np.savez(path, **values)
                with self.subTest(inconsistent_history=key), self.assertRaisesRegex(ValueError, 'accepted state'):
                    load_checkpoint(path, templates)
            values = original.copy(); info = json.loads(str(values['metadata'].item())); info['format'] = 2
            values['metadata'] = np.array(json.dumps(info)); np.savez(path, **values)
            with self.assertRaises(ValueError):
                load_checkpoint(path, templates)
            np.savez(path, **original)
            changed = deepcopy(templates); changed[0].mf.xc = 'lda,vwn'
            with self.assertRaisesRegex(ValueError, 'settings'):
                load_checkpoint(path, changed)
            for provider, saved in zip(templates, positions):
                assert_allclose(provider.positions, saved, atol=0, rtol=0)

    def test_failed_atomic_replace_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"restart.npz"
            run = make_run(self.fields[0]); save_checkpoint(run, path)
            original = path.read_bytes()
            run.run(1, .02)
            with patch('radiant.restart.os.replace', side_effect=OSError('disk failure')):
                with self.assertRaisesRegex(OSError, 'disk failure'):
                    save_checkpoint(run, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(folder).iterdir()), [path])
            self.assertEqual(load_checkpoint(path, run.execution.providers).time, 0.)

    def test_hop_history_keeps_native_scalar_types_after_restart(self):
        run = make_run(self.fields[0]); run.run(1, .02)
        run.hop_events.append((1, .01, 0, 1, 'accepted', .2, .03))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'state.npz'
            save_checkpoint(run, path)
            loaded = load_checkpoint(path, run.execution.providers)
            self.assertEqual(loaded.hop_events, run.hop_events)
            self.assertIs(type(loaded.hop_events[0][0]), int)
            self.assertEqual(json.loads(json.dumps(loaded.hop_events))[0][4], 'accepted')
