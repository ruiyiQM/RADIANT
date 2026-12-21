"""Geometric MASH coupling, gauge covariance and per-segment NAC reuse."""

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.linalg import expm

from radiant import LocalExecution, MASH, NuclearState, PaperFD, Trajectory
from radiant.core.coupling import geometric_overlap
from radiant.core.overlap import GaugeFailure
from test_mash import RotatingExecution
from toy_provider import ToyProvider


def test_geometric_overlap_unitarity_gauge_covariance_and_time_reversal():
    dt = .6
    velocity = np.array([[.1, -.2, .3]])
    d0 = np.array([[.2j, .5, -.4j]])
    d1_aligned = np.array([[.3j, .2, -.4 + .1j]])
    phase = np.exp(1j * np.array([.4, -.8]))
    d1 = phase[0].conj() * phase[1] * d1_aligned
    raw = np.diag([.98, .99] * phase)

    rate = np.sum(velocity * (d0 + d1_aligned)) / 2
    expected = expm(dt * np.array([[0., rate], [-rate.conj(), 0.]])) * phase
    geometric = geometric_overlap(raw, velocity, d0, d1, dt)
    assert_allclose(geometric, expected, atol=1e-15, rtol=0)
    assert_allclose(geometric.conj().T @ geometric, np.eye(2), atol=1e-15, rtol=0)
    reverse = geometric_overlap(raw.conj().T, -velocity, d1, d0, dt)
    assert_allclose(reverse, geometric.conj().T, atol=1e-15, rtol=0)

    left, right = np.exp(1j * np.array([[.17, .37], [.81, -.23]]))
    transformed = geometric_overlap(left.conj()[:, None] * raw * right, velocity,
                                   left[0].conj() * left[1] * d0, right[0].conj() * right[1] * d1, dt)
    assert_allclose(transformed, left.conj()[:, None] * geometric * right, atol=1e-15, rtol=0)
    assert_allclose(geometric_overlap(.5 * np.eye(2), velocity * 0, d0, d1, dt), np.eye(2))


def test_geometric_overlap_rejects_collapsed_diagonal():
    nac = np.array([[1., 0., 0.]])
    with pytest.raises(GaugeFailure, match="magnitude at least 0.5"):
        geometric_overlap(np.diag([.49, 1.]), nac, nac, nac, .4)


class MeasuredExecution(LocalExecution):
    def __init__(self, providers):
        super().__init__(providers)
        self.trials, self.force_calls = [], []

    def advance(self, end, dt, *, forces=True, **kwargs):
        self.trials.append((self.time + dt, forces))
        return super().advance(end, dt, forces=forces, **kwargs)

    def force(self, state):
        self.force_calls.append((self.time, state))
        return super().force(state)


def test_far_from_equator_skips_midpoint_and_computes_only_active_force():
    execution = MeasuredExecution([ToyProvider(0, force=.1), ToyProvider(1, force=.2)])
    nuclei = NuclearState([[0., 0., 0.]], [[1., 0., 0.]], [1.])
    nac = SimpleNamespace(compute=lambda _: SimpleNamespace(raw=np.array([[-1., 0., 0.]])))
    run = Trajectory(execution, nuclei, method=MASH([0., 0., -1.]), nac=nac, coupling="geometric",
                     hop_tolerance=1e-4)
    frame = run.step(.2)
    assert execution.trials == [(.2, False)]
    assert_allclose(run.energies, frame["energies"], atol=0, rtol=0)
    assert execution.force_calls == [(0., 0), (.2, 0)]
    assert_allclose(run.observation.forces, [[[.1, 0., 0.]], [[.2, 0., 0.]]], atol=0, rtol=0)
    assert execution.force_calls == [(0., 0), (.2, 0), (.2, 1)]


def test_near_equator_brackets_two_crossings_without_forces_on_discarded_trials():
    class FlatProvider(ToyProvider):
        def energy(self, state):
            return 0.

    execution = MeasuredExecution([FlatProvider(i, rate=0.) for i in (0, 1)])
    nuclei = NuclearState([[0., 0., 0.]], [[1., 0., 0.]], [1.])
    dt, z = .8, -.05
    nac = SimpleNamespace(compute=lambda _: SimpleNamespace(raw=np.array([[-np.pi / dt, 0., 0.]])))
    run = Trajectory(execution, nuclei, method=MASH([-np.sqrt(1-z*z), 0., z]), nac=nac,
                     coupling="geometric", hop_tolerance=1e-8)
    run.step(dt)
    first, second = run.hop_events
    assert first[2:5] == (0, 1, "accepted")
    assert second[2:5] == (1, 0, "accepted")
    assert execution.trials[:2] == [(dt, False), (.5 * dt, False)]
    assert all(not forces for _, forces in execution.trials)
    assert execution.force_calls == [(0., 0), (first[1], 0), (first[1], 1),
                                     (second[1], 1), (second[1], 0), (dt, 0)]


class FlatGapExecution(RotatingExecution):
    def __init__(self, x, gap):
        super().__init__(x)
        self.gap = gap

    def adiabatic(self, x):
        _, forces, basis = super().adiabatic(x)
        return np.array([0., self.gap]), forces, basis


def make_run(gap, x=0., p=1., spin=(0., 0., -1.), tolerance=1e-4):
    calls = []

    def compute(execution):
        calls.append(execution.time)
        return SimpleNamespace(raw=np.array([[-1., 0., 0.]]))

    nuclei = NuclearState([[x, 0., 0.]], [[p, 0., 0.]], [1.])
    method = MASH(spin, frustrated_hop="reverse_momentum")
    run = Trajectory(FlatGapExecution(x, gap), nuclei, method=method, nac=SimpleNamespace(compute=compute),
                     hop_tolerance=tolerance, coupling="geometric")
    return run, calls


@pytest.mark.parametrize("gap,dt,outcomes", [(0., .2, []), (.1, .95, ["accepted"]), (.9, .95, ["frustrated"])])
def test_geometric_trajectory_retraces_and_reuses_the_crossing_nac(gap, dt, outcomes):
    forward, nac_times = make_run(gap)
    original = forward.execution.snapshot()
    frame = forward.step(dt)
    assert [event[4] for event in forward.hop_events] == outcomes
    assert nac_times == [0., dt] + ([forward.hop_events[0][1], dt] if outcomes else [])
    if outcomes:
        assert 0 < nac_times[2] < dt
    final_segment_x = forward.frames[0]["positions"][0, 0]
    first_segment_x = nac_times[2] if outcomes else original[0]
    assert_allclose(frame["overlap"], forward.execution.adiabatic(first_segment_x)[2].T
                    @ forward.execution.adiabatic(final_segment_x)[2], atol=1e-15, rtol=0)

    reversal = np.array([1., -1., 1.])
    reverse, _ = make_run(gap, final_segment_x, -frame["momenta"][0, 0], frame["spin"] * reversal)
    retraced = reverse.step(dt)
    assert [event[4] for event in reverse.hop_events] == outcomes
    bound = 2e-4 if outcomes else 1e-14
    assert_allclose(retraced["positions"], [[0., 0., 0.]], atol=bound, rtol=0)
    assert_allclose(retraced["momenta"], [[-1., 0., 0.]], atol=bound, rtol=0)
    assert_allclose(retraced["spin"] * reversal, [0., 0., -1.], atol=bound, rtol=0)


def test_endpoint_hop_reuses_full_trial_nac_and_failed_step_keeps_accepted_nac(monkeypatch):
    run, calls = make_run(0., tolerance=None)
    dt = .8
    run.step(dt)
    assert [event[4] for event in run.hop_events] == ["accepted"]
    assert calls == [0., dt]
    accepted = run._current_nac

    def fail_save(*args, **kwargs):
        raise OSError("save failed")

    monkeypatch.setattr(run, "save", fail_save)
    with pytest.raises(OSError, match="save failed"):
        run.step(dt, output="unused.npz")
    assert calls == [0., dt, 2 * dt]
    assert run._current_nac is accepted
    assert run.time == dt
    assert run.execution.time == dt


def test_midpoint_trial_interpolates_in_start_gauge_at_its_own_verlet_velocity(monkeypatch):
    phase_rates = np.array([3., -7.])

    class PhasedExecution(FlatGapExecution):
        def adiabatic(self, x):
            energies, forces, basis = super().adiabatic(x)
            forces[:, 0, 0] = .5
            return energies, forces, basis

        def advance(self, end, dt, **kwargs):
            left = np.exp(1j * phase_rates * self.x)
            result = super().advance(end, dt, **kwargs)
            right = np.exp(1j * phase_rates * self.x)
            result.overlap_raw = left.conj()[:, None] * result.overlap_raw * right
            return result

    phases_seen, nac_times = [], []
    propagate = MASH.propagate

    def record(self, left, right, overlap, dt):
        phases_seen.append(overlap.copy())
        return propagate(self, left, right, overlap, dt)

    def compute(execution):
        nac_times.append(execution.time)
        value = (-1.5 - 2 * execution.x) * np.exp(1j * (phase_rates[1] - phase_rates[0]) * execution.x)
        return SimpleNamespace(raw=np.array([[value, 0., 0.]]))

    monkeypatch.setattr(MASH, "propagate", record)
    nuclei = NuclearState([[0., 0., 0.]], [[.2, 0., 0.]], [1.])
    run = Trajectory(PhasedExecution(0., .1), nuclei, method=MASH([np.sqrt(1 - .05**2), 0., -.05]),
                     nac=SimpleNamespace(compute=compute), coupling="geometric", hop_tolerance=1e-4)
    dt = .24
    run.step(dt)
    assert nac_times == [0., dt]
    assert not run.hop_events
    full_x = dt * (.2 + .25 * dt)
    for overlap, fraction in zip(phases_seen, (1., .5), strict=True):
        interval = fraction * dt
        trial_x = interval * (.2 + .25 * interval)
        rate = (-1.5 - fraction * full_x) * trial_x / interval
        expected = expm(interval * np.array([[0., rate], [-rate, 0.]])) * np.exp(1j * phase_rates * trial_x)
        assert_allclose(overlap, expected, atol=1e-15, rtol=0)


def test_geometric_requires_method_and_nac_and_rejects_unknown_mode():
    execution = FlatGapExecution(0., .1)
    nuclei = NuclearState([[0., 0., 0.]], [[1., 0., 0.]], [1.])
    with pytest.raises(ValueError, match="requires both"):
        Trajectory(execution, nuclei, method=MASH([0., 0., -1.]), coupling="geometric")
    with pytest.raises(ValueError, match="requires both"):
        Trajectory(execution, nuclei, nac=object(), coupling="geometric")
    with pytest.raises(ValueError, match="requires analytic ZVectorNAC"):
        Trajectory(execution, nuclei, method=MASH([0., 0., -1.]), nac=PaperFD(), coupling="geometric")
    with pytest.raises(ValueError, match="coupling must be"):
        Trajectory(execution, nuclei, coupling="unknown")
