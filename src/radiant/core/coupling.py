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

"""Two-state nonadiabatic couplings and real momentum-rescaling axes."""

from dataclasses import dataclass

import numpy as np

from .overlap import GaugeFailure, overlap_coupling
from .propagation import CNOptions


class ZeroNACError(ValueError):
    """The NAC has no real momentum-rescaling direction."""


def overlap_phases(raw_overlap):
    """Diagonal phases from the left to the right execution gauge."""
    diagonal = np.asarray(raw_overlap, dtype=complex).diagonal()
    modulus = abs(diagonal)
    if np.any(modulus < .5):
        raise GaugeFailure("Geometric coupling requires diagonal overlaps of magnitude at least 0.5")
    return diagonal / modulus


def geometric_overlap(raw_overlap, velocity, nac_start, nac_end, dt, *, end_in_start_gauge=False):
    """Integrate the midpoint geometric coupling and apply the endpoint gauge."""
    phases = overlap_phases(raw_overlap)
    if not end_in_start_gauge:
        nac_end = (phases[0] * phases[1].conj()) * nac_end
    rate = .5 * (np.sum(velocity * nac_start) + np.sum(velocity * nac_end))
    angle = dt * abs(rate)
    diagonal = np.cos(angle)
    off_diagonal = np.sinc(angle / np.pi) * dt * rate
    return np.array([[diagonal, off_diagonal], [-off_diagonal.conj(), diagonal]]) * phases


def select_hop_axis(coupling, *, c_initial=None, c_target=None, direction_mode="coherence"):
    """Return the unit axis for a mass-weighted NAC d_initial,target.

    The coherence projection is proportional to Re[d01 (Sx - i Sy)] for
    the ordered pair (0, 1). At a coherence node use the leading right
    singular vector of the real and imaginary NAC components.
    """
    if direction_mode not in ("coherence", "principal_axis"):
        raise ValueError("direction_mode must be 'coherence' or 'principal_axis'")
    raw = np.asarray(coupling)
    if raw.size == 0 or not np.isfinite(raw).all():
        raise ZeroNACError("The NAC must be finite and nonempty")
    coherence = 0j if c_initial is None or c_target is None else np.conj(c_initial) * c_target
    if direction_mode == "coherence" and coherence != 0:
        projected = ((coherence / abs(coherence)) * raw).real
        norm = np.linalg.norm(projected)
        if norm == 0:
            raise ZeroNACError("The NAC projected onto the electronic coherence is zero")
        return projected / norm

    _, singular, vh = np.linalg.svd([raw.real.ravel(), raw.imag.ravel()], full_matrices=False)
    if singular[0] <= 64 * np.finfo(float).eps:
        raise ZeroNACError("The NAC real axis is undefined")
    return vh[0].reshape(raw.shape)


@dataclass(frozen=True)
class NACResult:
    raw: np.ndarray
    real_direction: np.ndarray
    real_norm: float


class PaperFD:
    """Independent probe alpha/dt/tolerance; branch times never reach the driver.

    The normalized real component reproduces the paper approximation.
    The full complex probe is kept for coherence rescaling.
    By default an undisplaced signed probe removes the intrinsic electronic
    drift, which is common to every coordinate. Couplings below the
    subtraction's numerical resolution have no usable axis. Use
    subtract_drift=False for the original signed probe.
    """

    def __init__(self, *, displacement=.01, dt=4., alpha=1., steps=1,
                 options=CNOptions("cn_accelerated", 1e-6, 80), subtract_drift=True):
        if (not np.isfinite([displacement, dt, alpha]).all()
                or min(displacement, dt, alpha) <= 0 or steps != 1 or type(subtract_drift) is not bool):
            raise ValueError("Paper FD requires positive parameters and steps=1")
        self.displacement, self.dt, self.alpha = displacement, dt, alpha
        self.options, self.subtract_drift = options, subtract_drift

    def compute(self, execution):
        central = execution.snapshot()
        positions = execution.positions
        interval = 2 * self.displacement
        zero_tolerance = 64 * np.finfo(float).eps

        def branch_coupling(offset):
            endpoints = []
            for sign in (-1, 1):
                execution.restore(central)
                execution.advance(positions + sign * offset, sign * self.dt,
                    alphas=(self.alpha, self.alpha), options=self.options,
                    gauge_reference=central, forces=False)
                endpoints.append(execution.snapshot())
            _, _, coupling = overlap_coupling(execution.overlap(*endpoints), interval)
            return coupling[0, 1]

        raw = np.zeros_like(positions, dtype=complex)
        try:
            for index in np.ndindex(positions.shape):
                offset = np.zeros_like(positions)
                offset[index] = self.displacement
                raw[index] = branch_coupling(offset)
            if self.subtract_drift:
                drift = branch_coupling(np.zeros_like(positions))
                # Each coordinate carries log roundoff divided by the interval
                # and the same error from the undisplaced probe.
                scale = max(1., np.linalg.norm(raw),
                            np.sqrt(raw.size) * max(abs(drift), 1. / interval))
                zero_tolerance *= scale
                raw -= drift
        finally:
            execution.restore(central)
        norm = float(np.linalg.norm(raw.real))
        if not np.isfinite(raw).all():
            raise ZeroNACError("The paper FD NAC is non-finite")
        if self.subtract_drift and np.linalg.norm(raw) <= zero_tolerance:
            raise ZeroNACError("The drift-corrected FD NAC is zero within numerical precision")
        if norm <= zero_tolerance:
            direction = select_hop_axis(raw, direction_mode="principal_axis")
            return NACResult(raw, direction, float(abs(np.sum(raw * direction))))
        return NACResult(raw, raw.real / norm, norm)
