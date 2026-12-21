# MIT License
#
# Copyright (c) 2026 Ruiyi Zhou and Jeremy O. Richardson
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Paper overlap, public spin, signed FD and hop/failure regressions."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm, logm

from radiant.core.coupling import NACResult, ZeroNACError, select_hop_axis
from radiant.core.execution import LocalExecution
from radiant.core.overlap import GaugeFailure, dto_pair, overlap_coupling, pair_overlap, polar_overlap
from radiant.core.propagation import StepFailure
from radiant.core.state import NuclearState, OrbitalState
from radiant.driver import Trajectory
from radiant.methods.mash import MASH, coefficients_to_spin, legacy_to_public_spin, spin_to_coefficients
from toy_provider import ToyProvider


class OverlapTests(unittest.TestCase):
    def test_frozen_paper_singlet_fixture_including_all_open_closed_cases(self):
        fixture=json.loads((Path(__file__).parent/"fixtures/paper_overlap.json").read_text())
        def decode(a):
            return np.array(a["real"])+1j*np.array(a["imag"])
        left=tuple(OrbitalState((decode(c),),(f,)) for c,f in zip(fixture["left"],fixture["occupations"]))
        right=tuple(OrbitalState((decode(c),),(f,)) for c,f in zip(fixture["right"],fixture["occupations"]))
        assert_allclose(pair_overlap(left,right,decode(fixture["cross"])),decode(fixture["expected"]),atol=1e-12,rtol=0)

    def test_dto_phases_and_central_reference_are_invariant(self):
        execution=LocalExecution([ToyProvider(0),ToyProvider(1)])
        central=deepcopy(execution.gauge)
        rng=np.random.default_rng(57)
        original=np.linalg.eigh
        def phased_eigh(matrix):
            values,vectors=original(matrix)
            return values,vectors*np.exp(1j*rng.uniform(-np.pi,np.pi,len(values)))
        for _ in range(8):
            states=tuple(OrbitalState((s.coefficients[0]*np.exp(1j*rng.uniform(-np.pi,np.pi,len(s.occupations[0]))),),s.occupations) for s in execution.states)
            with patch("radiant.core.overlap.np.linalg.eigh",side_effect=phased_eigh):
                result=dto_pair(states,np.eye(2),reference=central,cross=np.eye(2),align_all=True)
            for a,b in zip(result,central):
                assert_allclose(a.coefficients[0],b.coefficients[0],atol=1e-12,rtol=0)

    def test_time_overlap_is_distinct_from_same_time_gram(self):
        run=LocalExecution([ToyProvider(0),ToyProvider(1)])
        before=run.snapshot()
        result=run.advance([[.1,0,0]],.4)
        after=run.snapshot()
        gram=run.overlap(after,after)
        assert_allclose(gram,gram.conj().T,atol=1e-12,rtol=0)
        assert_allclose(overlap_coupling(gram,.4)[2],0,atol=1e-12,rtol=0)
        self.assertGreater(np.linalg.norm(overlap_coupling(result.overlap_raw,.4)[2]),1e-3)
        cross=ToyProvider.cross_overlap(before.providers[0].mf.mol,after.providers[0].mf.mol)
        assert_allclose(result.overlap_raw,pair_overlap(before.gauge,after.gauge,cross),atol=1e-12,rtol=0)

    def test_complex_diagonal_terms_and_gauge_covariance(self):
        raw=np.array([[.9+.1j,.1+.2j],[-.15+.2j,.8-.3j]])
        c=np.array([np.sqrt(.3),np.exp(.8j)*np.sqrt(.7)])
        first=MASH(coefficients_to_spin(c));second=MASH(coefficients_to_spin(c))
        gl=np.diag(np.exp(1j*np.array([.2,-.7])))
        gr=np.diag(np.exp(1j*np.array([-.8,.1])))
        second.coefficients=gl.conj().T@first.coefficients
        first.propagate([0,.3],[.1,.5],raw,.4)
        second.propagate([0,.3],[.1,.5],gl.conj().T@raw@gr,.4)
        assert_allclose(second.coefficients,gr.conj().T@first.coefficients,atol=1e-12,rtol=0)
        _,_,coupling=overlap_coupling(np.diag(np.exp(1j*np.array([.1,.3]))),.4)
        assert_allclose(np.diag(coupling),[.25j,.75j],atol=1e-12,rtol=0)
        with self.assertRaises(GaugeFailure):
            overlap_coupling(np.diag([1.,0.]),.4)
        with self.assertRaises(GaugeFailure):
            overlap_coupling(np.diag([-1.,1.]),.4)
        with self.assertRaises(GaugeFailure):
            dto_pair((OrbitalState((np.array([[1.],[0.],[0.]],complex),),([2],)),
                      OrbitalState((np.eye(3,dtype=complex)[:,1:],),([1,1],))),np.eye(3))


class SpinTests(unittest.TestCase):
    def test_global_pi_phase_does_not_change_local_diabatization(self):
        plus = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
        overlap = plus @ np.diag([1., .9 * np.exp(.3j)]) @ plus.T
        q, singular = polar_overlap(-overlap)
        assert_allclose(q, -plus @ np.diag([1., np.exp(.3j)]) @ plus.T, atol=1e-15, rtol=0)
        assert_allclose(singular, [1., .9], atol=1e-15, rtol=0)
        with self.assertRaisesRegex(GaugeFailure, "branch cut"):
            overlap_coupling(-overlap, .4)
        spins = []
        for phase in (1., -1., -np.exp(1e-10j), -np.exp(-1e-10j)):
            method = MASH([.6, 0., .8])
            method.propagate([0., .4], [.1, .3], phase * overlap, .4)
            spins.append(method.spin)
        assert_allclose(spins[1:], np.repeat([spins[0]], 3, axis=0), atol=1e-14, rtol=0)

    def test_frustrated_momentum_reflection_preserves_transverse_spin_and_energy(self):
        masses = np.array([2., 5.])
        momentum = np.array([[.2, -.1, .2], [.1, .1, -.2]])
        raw = np.array([[1 + 1j, -.2j, 0.], [.4j, -2., 0.]])
        spin = np.array([.48, .64, .6])
        method = MASH(spin, frustrated_hop="reverse_momentum")
        before = method.spin
        axis = ((spin[0] - 1j * spin[1]) * raw / np.sqrt(masses[:, None])).real
        axis /= np.linalg.norm(axis)
        weighted = momentum / np.sqrt(masses[:, None])
        reflected, outcome, kinetic = method.resolve_hop(momentum, raw, [.1, .5], masses, initial_state=0)
        self.assertEqual(outcome, "frustrated")
        self.assertEqual(method.active_state, 0)
        assert_allclose(reflected / np.sqrt(masses[:, None]), weighted - 2 * np.sum(weighted * axis) * axis,
                        atol=1e-15, rtol=0)
        assert_allclose(kinetic, .5 * np.sum(weighted * axis)**2, atol=1e-15, rtol=0)
        assert_allclose(np.sum(reflected**2 / masses[:, None]), np.sum(weighted**2), atol=1e-15, rtol=0)
        self.assertEqual(method.spin.tobytes(), (before * [1, 1, -1]).tobytes())
        for settings in ({"frustrated_hop": "unknown"},
                         {"frustrated_hop": "reverse_momentum", "direction_mode": "principal_axis"}):
            with self.assertRaises(ValueError):
                MASH(spin, **settings)

    def test_frustrated_equator_tie_leaves_the_coefficients_intact(self):
        method = MASH([1., 0., 0.], frustrated_hop="reverse_momentum")
        tie = np.full(2, 1 / np.sqrt(2), dtype=complex)
        method.coefficients = tie.copy()
        self.assertEqual(method.spin[2], 0.)
        with self.assertRaisesRegex(ValueError, "exact spin equator tie"):
            method.resolve_hop([[.2, 0., 0.]], [[1., 0., 0.]], [.5, .1], [2.], initial_state=1)
        self.assertEqual(method.coefficients.tobytes(), tie.tobytes())

    def test_coherence_axis_and_hop_are_gauge_invariant(self):
        raw = np.array([[1. + 2j, -2. + 3j, 1j], [2., 1. + 4j, -3j]])
        masses = np.array([2., 3.])
        momentum = np.array([[4., 3., -2.], [5., 4., 6.]])
        spin = np.array([.3, .4, np.sqrt(.75)])
        coefficients = spin_to_coefficients(spin)
        weighted = raw / np.sqrt(masses[:, None])
        axis = (weighted * (spin[0] - 1j * spin[1])).real
        axis /= np.linalg.norm(axis)
        reference = MASH(spin).resolve_hop(momentum, raw, [0., .3], masses, initial_state=0)
        self.assertEqual(reference[1], "accepted")
        for phase in (0., .2, np.pi / 2, np.pi):
            phase_raw = np.exp(1j * phase) * raw
            c0, c1 = coefficients * [1, np.exp(-1j * phase)]
            actual = select_hop_axis(phase_raw / np.sqrt(masses[:, None]), c_initial=c0, c_target=c1)
            assert_allclose(actual, axis, atol=1e-14, rtol=0)
            method = MASH(coefficients_to_spin([c0, c1]))
            result = method.resolve_hop(momentum, phase_raw, [0., .3], masses, initial_state=0)
            assert_allclose(result[0], reference[0], atol=1e-14, rtol=0)
            self.assertEqual(result[1], reference[1])
            self.assertAlmostEqual(result[2], reference[2])

    def test_principal_axis_at_coherence_node_and_by_choice(self):
        raw = np.array([[2., 1j, 0.]])
        expected = [[1., 0., 0.]]
        assert_allclose(abs(select_hop_axis(raw, c_initial=0., c_target=1.)), expected)
        assert_allclose(abs(select_hop_axis(raw, c_initial=1., c_target=1j,
                                           direction_mode="principal_axis")), expected)
        assert_allclose(select_hop_axis(raw, c_initial=1., c_target=1j), [[0., -1., 0.]])
        with self.assertRaises(ZeroNACError):
            select_hop_axis(raw.real, c_initial=1., c_target=1j)
        with self.assertRaises(ValueError):
            MASH([0., 0., 1.], direction_mode="undefined")

    def test_public_populations_and_legacy_order_conversion(self):
        for spin in ([0,0,1],[0,0,-1],[.3,.4,np.sqrt(.75)]):
            c=spin_to_coefficients(spin)
            assert_allclose(coefficients_to_spin(c),spin,atol=1e-12,rtol=0)
            assert_allclose(abs(c[1])**2,(1+spin[2])/2,atol=1e-12,rtol=0)
            method=MASH(np.array(spin))
            self.assertEqual(method.active_state,int(spin[2]>0))
        old=np.array([.6,0.,.8])
        public=legacy_to_public_spin(old,legacy_state_order=("ground","excited"))
        assert_allclose(public,[.6,0,-.8])
        self.assertEqual(MASH(public).active_state,0)
        with self.assertRaises(ValueError):
            legacy_to_public_spin(old,legacy_state_order=("unknown","unknown"))
        for c in (np.array([1e-9, np.sqrt(1-1e-18)*np.exp(.7j)]),
                  np.array([np.sqrt(1-1e-18), 1e-9*np.exp(-.4j)])):
            spin=coefficients_to_spin(c)
            assert_allclose(coefficients_to_spin(spin_to_coefficients(spin)),spin,atol=1e-12,rtol=0)

    def test_paper_generator_coefficients_and_first_crossing(self):
        c=np.array([np.sqrt(.9),1j*np.sqrt(.1)])
        method=MASH(coefficients_to_spin(c))
        reference=method.coefficients.copy()
        generator=np.array([[.03j,-1+.25j],[1+.25j,-.02j]])
        overlap=expm(.2*generator)@np.diag([.94,.98])
        crossings=[]
        for step in range(1,21):
            old=method.active_state
            method.propagate([0.,.3],[0.,.3],overlap,.4)
            u,_,vh=np.linalg.svd(overlap)
            reference=(expm(-.2j*np.diag([0.,.3]))@expm(-logm(u@vh))
                       @expm(-.2j*np.diag([0.,.3]))@reference)
            assert_allclose(method.coefficients,reference,atol=1e-12,rtol=0)
            cross=np.conj(reference[0])*reference[1]
            legacy_spin=np.array([2*cross.real,2*cross.imag,abs(reference[0])**2-abs(reference[1])**2])
            assert_allclose(method.spin,legacy_spin*[1,-1,-1],atol=1e-12,rtol=0)
            self.assertEqual(method.active_state,int(abs(reference[1])**2>abs(reference[0])**2))
            if method.active_state!=old:
                crossings.append(step)
        self.assertTrue(crossings)

    def test_allowed_frustrated_zero_projection_and_direction_sign(self):
        masses=np.array([2.,5.]);axis=np.array([[1.,0,0],[0,0,0]])
        for initial,p,expected in ((0,[[2.,0,0],[0,1,0]],"accepted"),
                                   (1,[[-2.,0,0],[0,1,0]],"accepted"),
                                   (1,[[0.,1,0],[0,2,0]],"accepted"),
                                   (0,[[0.,1,0],[0,2,0]],"frustrated")):
            results=[]
            for sign in (1,-1):
                method=MASH([.6,0.,.8 if initial==0 else -.8])
                before=method.spin.copy()
                momentum,outcome,_=method.resolve_hop(p,sign*axis,[0.,.3],masses,initial_state=initial)
                self.assertEqual(outcome,expected)
                final=1-initial if expected=="accepted" else initial
                self.assertEqual(method.active_state,final)
                assert_allclose(np.sum(momentum**2/masses[:,None])/2+[0.,.3][final],
                                np.sum(np.array(p)**2/masses[:,None])/2+[0.,.3][initial],atol=2e-15)
                assert_allclose(method.spin,before if expected=="accepted" else -before,atol=1e-12)
                results.append(momentum)
            assert_allclose(*results,atol=2e-15,rtol=0)


class DriverTests(unittest.TestCase):
    def hopping_run(self, initial=1, momentum=0.):
        method=MASH([.6,0.,.8 if initial else -.8])
        def propagate(*args):
            method.coefficients=spin_to_coefficients([.6,0.,-.8 if initial else .8])
        method.propagate=propagate
        axis = np.array([[1., 0., 0.]])
        nac = type("Axis", (), {"compute": lambda self, run: NACResult(axis, axis, 1.)})()
        run=Trajectory(LocalExecution([ToyProvider(0,force=.1),ToyProvider(1,force=.2)]),
                       NuclearState([[0,0,0]],[[momentum,0,0]],[2.]),method=method,nac=nac)
        return run

    def test_hop_events_active_forces_and_second_half_kick_order(self):
        for initial,p,outcome in ((1,0.,"accepted"),(0,2.,"accepted"),(0,0.,"frustrated")):
            run=self.hopping_run(initial,p)
            frame=run.step(.4)
            event=run.hop_events[0]
            self.assertEqual(event[:5],(1,.4,initial,1-initial,outcome))
            force=.2 if initial else .1
            endpoint_p=p+.4*force
            assert_allclose(event[5],endpoint_p**2/4,atol=1e-15)
            self.assertEqual(run.active_state,1-initial if outcome=="accepted" else initial)
            self.assertAlmostEqual(frame["positions"][0,0],(p+.2*force)*.4/2)

    def test_output_error_after_accepted_hop_rolls_back_the_step(self):
        run = self.hopping_run()
        before = run.execution.snapshot()
        nuclei = deepcopy(run.nuclei)
        coefficients = run.method.coefficients.copy()
        observation = run.observation

        def fail_save(*args, **kwargs):
            self.assertEqual([event[4] for event in run.hop_events], ["accepted"])
            self.assertEqual(len(run.frames), 1)
            raise OSError("disk full")

        with tempfile.TemporaryDirectory() as folder, patch.object(run, "save", side_effect=fail_save):
            with self.assertRaisesRegex(OSError, "disk full"):
                run.step(.4, output=Path(folder) / "trajectory.npz")

        self.assertEqual(run.frames, [])
        self.assertEqual(run.time, before.time)
        self.assertIsNone(run.nuclear_dt)
        self.assertIs(run.observation, observation)
        assert_allclose(run.nuclei.positions, nuclei.positions, atol=0, rtol=0)
        assert_allclose(run.nuclei.momenta, nuclei.momenta, atol=0, rtol=0)
        assert_allclose(run.method.coefficients, coefficients, atol=0, rtol=0)
        self.assertEqual(run.active_state, 1)
        self.assertEqual(run.execution.time, before.time)
        assert_allclose(run.execution.positions, nuclei.positions, atol=0, rtol=0)
        for state, saved in zip(run.execution.states + run.execution.gauge, before.states + before.gauge):
            assert_allclose(state.coefficients, saved.coefficients, atol=0, rtol=0)
        self.assertEqual(run.hop_events, [])

    def test_zero_nac_saves_failure_and_rolls_back_spin_nuclei_and_electrons(self):
        for accepted in (0,1):
            run=self.hopping_run()
            if accepted:
                run.method.propagate=lambda *args:None
                run.step(.4)
                initial=run.method.active_state
                def cross(*args):
                    run.method.coefficients=spin_to_coefficients([.6,0.,-.8 if initial else .8])
                run.method.propagate=cross
            saved_nuclei=deepcopy(run.nuclei)
            saved_spin=run.method.spin.copy()
            saved_states=tuple(s.copy() for s in run.execution.states)
            def zero(*args):
                raise ZeroNACError("The NACV is zero")
            run.nac.compute=zero
            with tempfile.TemporaryDirectory() as folder:
                output=Path(folder)/"failed.npz"
                with self.assertRaises(ZeroNACError):
                    run.run(1,.4,output=output)
                with np.load(output,allow_pickle=False) as data:
                    self.assertFalse(data["completed"])
                    self.assertEqual(data["completed_steps"],accepted)
                    self.assertEqual(data["failed_step"],accepted+1)
                    self.assertEqual(len(data["time"]),accepted)
                    self.assertEqual(len(data["spin"]),accepted)
                    self.assertEqual(data["hop_events"][-1]["outcome"],"zero_nac")
                    self.assertEqual(data["hop_events"][-1]["time"],(accepted+1)*.4)
            assert_allclose(run.nuclei.positions,saved_nuclei.positions,atol=0)
            assert_allclose(run.nuclei.momenta,saved_nuclei.momenta,atol=0)
            assert_allclose(run.method.spin,saved_spin,atol=0)
            for state,saved in zip(run.execution.states,saved_states):
                assert_allclose(state.density(),saved.density(),atol=0)
            self.assertEqual(run.time,accepted*.4)
            self.assertEqual(run.execution.time,run.time)


class TullyExecution:
    """Adiabatic double of an execution: Tully's simple avoided crossing along x (mass 2000)."""

    def __init__(self, x):
        self.x, self.time = float(x), 0.

    @staticmethod
    def adiabatic(x):
        a, b, c, d = .01, 1.6, .005, 1.
        v11, d11 = np.sign(x)*a*(1-np.exp(-b*abs(x))), a*b*np.exp(-b*abs(x))
        v12 = c*np.exp(-d*x*x)
        w = np.hypot(v11, v12)
        dw = (v11*d11 - 2*d*x*v12*v12)/w
        theta = .5*np.arctan2(v12, v11)
        forces = np.zeros((2, 1, 3))
        forces[:, 0, 0] = [dw, -dw]
        return np.array([-w, w]), forces, np.array([[-np.sin(theta), np.cos(theta)], [np.cos(theta), np.sin(theta)]])

    @property
    def positions(self):
        return np.array([[self.x, 0., 0.]])

    def observe(self, *, forces=True):
        energies, force, _ = self.adiabatic(self.x)
        return SimpleNamespace(time=self.time, energies=energies, forces=force)

    def snapshot(self):
        return (self.x, self.time)

    def restore(self, snapshot):
        self.x, self.time = snapshot

    def advance(self, end, dt, *, midpoint=None, n_substeps=1, forces=True):
        old = self.adiabatic(self.x)[2]
        self.x, self.time = float(end[0][0]), self.time + dt
        return SimpleNamespace(observation=self.observe(), overlap_raw=old.T @ self.adiabatic(self.x)[2])


class RotatingExecution(TullyExecution):
    """Two flat surfaces in a basis that rotates with x."""

    @staticmethod
    def adiabatic(x):
        c, s = np.cos(x), np.sin(x)
        return np.zeros(2), np.zeros((2, 1, 3)), np.array([[c, -s], [s, c]])


class ReversibleHopTests(unittest.TestCase):
    axis = SimpleNamespace(compute=lambda execution: SimpleNamespace(raw=np.array([[1., 0, 0]])))

    def tully(self, dt, steps, tolerance, x=-1.5, p=16.16, spin=(.6, .2, -.77)):
        spin = np.asarray(spin)/np.linalg.norm(spin)
        run = Trajectory(TullyExecution(x), NuclearState([[x, 0, 0]], [[p, 0, 0]], [2000.]), method=MASH(spin),
                         nac=self.axis, hop_tolerance=tolerance)
        run.run(steps, dt)
        return run

    def retrace_error(self, forward, dt, steps, tolerance, x, p, spin):
        back = self.tully(dt, steps, tolerance, forward.nuclei.positions[0, 0], -forward.nuclei.momenta[0, 0],
                          forward.method.spin*[1, -1, 1])
        return max(abs(back.nuclei.positions[0, 0]-x), abs(back.nuclei.momenta[0, 0]+p),
                   np.abs(back.method.spin*[1, -1, 1]-np.asarray(spin)/np.linalg.norm(spin)).max())

    def test_accepted_hop_is_located_inside_the_step_and_retraced(self):
        for tolerance in (1e-8, None):
            forward = self.tully(20., 20, tolerance)
            self.assertEqual([e[4] for e in forward.hop_events], ["accepted"])
            error = self.retrace_error(forward, 20., 20, tolerance, -1.5, 16.16, (.6, .2, -.77))
            if tolerance is None:
                self.assertEqual(forward.hop_events[0][1] % 20., 0.)
                self.assertGreater(error, 1e-3)
            else:
                self.assertGreater(abs(forward.hop_events[0][1]/20.-round(forward.hop_events[0][1]/20.)), 1e-3)
                self.assertLess(error, 1e-8)

    def test_split_hop_is_second_order_through_an_accepted_hop(self):
        reference = self.tully(.25, 1600, 1e-10)
        errors = []
        for dt in (10., 5., 2.5):
            run = self.tully(dt, int(400/dt), 1e-8)
            self.assertEqual(len(run.hop_events), 1)
            errors.append(max(abs(run.nuclei.positions[0, 0]-reference.nuclei.positions[0, 0]),
                              np.abs(run.method.spin-reference.method.spin).max()))
        self.assertTrue(all(ratio > 3.5 for ratio in np.array(errors[:-1])/errors[1:]), errors)

    def test_frustrated_pi_hops_retrace_and_tolerance_is_validated(self):
        forward = self.tully(20., 30, 1e-8, p=6., spin=(.3, .95, -.1))
        self.assertEqual({e[4] for e in forward.hop_events}, {"frustrated"})
        self.assertLess(self.retrace_error(forward, 20., 30, 1e-8, -1.5, 6., (.3, .95, -.1)), 1e-8)
        nuclei = NuclearState([[0, 0, 0]], [[0, 0, 0]], [2000.])
        for method, tolerance in ((None, 1e-4), (MASH([0, 0, 1.]), 0.), (MASH([0, 0, 1.]), 1.), (MASH([0, 0, 1.]), np.nan)):
            with self.assertRaises(ValueError):
                Trajectory(TullyExecution(0.), nuclei, method=method, nac=self.axis, hop_tolerance=tolerance)

    def test_frustrated_momentum_reversal_continues_on_the_incident_surface(self):
        class GappedRotation(RotatingExecution):
            @staticmethod
            def adiabatic(x):
                _, forces, basis = RotatingExecution.adiabatic(x)
                return np.array([.1, 1.]), forces, basis

        nuclei = NuclearState([[0., 0., 0.]], [[1., 0., 0.]], [1.])
        method = MASH([0., 0., -1.], frustrated_hop="reverse_momentum")
        run = Trajectory(GappedRotation(0.), nuclei, method=method, nac=self.axis, hop_tolerance=1e-8)
        frame = run.step(1.2)
        event, = run.hop_events
        self.assertEqual(event[2:5], (0, 1, "frustrated"))
        self.assertTrue(0 < event[1] < frame["time"])
        self.assertEqual(frame["active_state"], 0)
        assert_allclose(frame["momenta"], -nuclei.momenta, atol=1e-14, rtol=0)
        assert_allclose(frame["positions"], [[2 * event[1] - 1.2, 0., 0.]], atol=1e-14, rtol=0)
        self.assertAlmostEqual(frame["kinetic_energy"], nuclei.kinetic_energy, places=14)
        self.assertAlmostEqual(frame["total_energy"], .1 + nuclei.kinetic_energy, places=14)

    def test_two_crossings_with_equal_endpoint_hemispheres(self):
        nuclei = NuclearState([[0, 0, 0]], [[1, 0, 0]], [1.])
        run = Trajectory(RotatingExecution(0.), nuclei, method=MASH([0., 0., -1.]),
                         nac=self.axis, hop_tolerance=1e-10)
        run.step(3.)
        self.assertEqual([event[2:5] for event in run.hop_events],
                         [(0, 1, "accepted"), (1, 0, "accepted")])
        assert_allclose([event[1] for event in run.hop_events], [np.pi / 4, 3 * np.pi / 4],
                        atol=1e-10, rtol=0)
        self.assertEqual(run.active_state, 0)
        self.assertEqual(run.time, 3.)
        assert_allclose(run.nuclei.momenta, nuclei.momenta, atol=1e-12, rtol=0)

    def test_failure_at_second_crossing_rolls_back_the_entire_step(self):
        nuclei = NuclearState([[0, 0, 0]], [[1, 0, 0]], [1.])
        axis = self.axis.compute(None)
        nac = SimpleNamespace(compute=lambda execution: axis)
        run = Trajectory(RotatingExecution(0.), nuclei, method=MASH([0., 0., -1.]),
                         nac=nac, hop_tolerance=1e-10)
        with patch.object(nac, "compute", side_effect=[axis, ZeroNACError("zero at second crossing")]):
            with self.assertRaisesRegex(ZeroNACError, "second crossing"):
                run.step(3.)
        self.assertEqual(run.time, 0.)
        self.assertEqual(run.execution.snapshot(), (0., 0.))
        self.assertEqual(run.frames, [])
        self.assertEqual([event[4] for event in run.hop_events], ["zero_nac"])
        assert_allclose(run.method.spin, [0., 0., -1.], atol=0, rtol=0)
        assert_allclose(run.nuclei.momenta, nuclei.momenta, atol=0, rtol=0)

    def test_segment_failure_after_first_hop_leaves_no_event(self):
        nuclei = NuclearState([[0, 0, 0]], [[1, 0, 0]], [1.])
        execution = RotatingExecution(0.)
        run = Trajectory(execution, nuclei, method=MASH([0., 0., -1.]),
                         nac=self.axis, hop_tolerance=1e-10)
        advance = execution.advance

        def fail_after_hop(end, dt, **kwargs):
            if execution.time > 0.:
                self.assertEqual(run.active_state, 1)
                assert_allclose(execution.time, np.pi / 4, atol=1e-10, rtol=0)
                raise StepFailure("subsequent electronic segment failed")
            return advance(end, dt, **kwargs)

        with tempfile.TemporaryDirectory() as folder, patch.object(execution, "advance", side_effect=fail_after_hop):
            output = Path(folder) / "failed.npz"
            with self.assertRaisesRegex(StepFailure, "subsequent electronic segment failed"):
                run.run(1, 3., output=output)
            with np.load(output, allow_pickle=False) as data:
                self.assertEqual(data["failure_reason"].item(), "StepFailure")
                self.assertEqual(data["completed_steps"].item(), 0)
                self.assertEqual(data["hop_events"].size, len(run.hop_events))

        self.assertEqual(execution.snapshot(), (0., 0.))
        self.assertEqual(run.hop_events, [])


if __name__ == "__main__":
    unittest.main()
