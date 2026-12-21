# Copyright (c) 2026 Ruiyi Zhou
"""Molecular DTO nonadiabatic coupling from two adjoint orbital responses.

The closed-shell ground orbitals respond to the nuclear displacement. The
open-shell singlet is transported at fixed S**(1/2) C, with the additional
DTO rotation driven by the ground response. The antisymmetric derivative
is evaluated in the current execution gauge. A propagated ground state
is treated as stationary for the orbital response.
"""

from copy import copy

import numpy as np
from pyscf import dft
from pyscf.dft import numint
from pyscf.grad import rks as grad_rks
from scipy.linalg import null_space
from scipy.sparse.linalg import LinearOperator, minres

from ..core.coupling import NACResult, ZeroNACError
from ..core.overlap import GaugeFailure, _determinants, dto_pair, singlet_overlap
from ..core.state import OrbitalState
from ..core.transport import lowdin_decomposition
from . import _reject_implicit_solvent
from .pyscf import PySCFProvider, _CachedNumInt, _exchange_terms


def _adjugate(matrix):
    """Use the SVD so singular determinant overlaps remain well defined."""
    if not matrix.size:
        return matrix.copy()
    u, singular, vh = np.linalg.svd(matrix)
    cofactors = np.array([np.prod(np.delete(singular, i)) for i in range(len(singular))])
    return np.linalg.det(u) * np.linalg.det(vh) * (vh.conj().T * cofactors) @ u.conj().T


def _transition_density(left, right, overlap):
    """AO matrix t such that <left|sum_i O(i)|right> = Tr(O t)."""
    density = np.zeros_like(overlap, dtype=complex)
    for al, bl, wl in _determinants(left):
        for ar, br, wr in _determinants(right):
            ma, mb = al.conj().T @ overlap @ ar, bl.conj().T @ overlap @ br
            density += wl * wr * (np.linalg.det(mb) * ar @ _adjugate(ma) @ al.conj().T
                                  + np.linalg.det(ma) * br @ _adjugate(mb) @ bl.conj().T)
    return density


def _canonical(occupied, fock, inverse, half):
    """Block-diagonalize Fock while retaining the occupied determinant phase."""
    x = half @ occupied
    c = inverse @ np.column_stack([x, null_space(x.conj().T)])
    nocc = occupied.shape[1]
    energies = np.empty(c.shape[1])
    for block in (slice(0, nocc), slice(nocc, None)):
        if c[:, block].size:
            energies[block], rotation = np.linalg.eigh(c[:, block].conj().T @ fock @ c[:, block])
            rotation[:, 0] *= np.linalg.det(rotation).conj()
            c[:, block] = c[:, block] @ rotation
    return c, energies


def _overlap_derivatives(mol):
    """Yield <mu|d nu/dR> and dS/dR in bounded atom batches."""
    ip = mol.intor("int1e_ipovlp", comp=3)
    aoslices = mol.aoslice_by_atom()
    chunk = max(1, (32 * 1024**2) // max(1, 18 * mol.nao**2 * 8))
    for start in range(0, mol.natm, chunk):
        atoms = slice(start, min(start + chunk, mol.natm))
        basis = np.zeros((atoms.stop - atoms.start, 3, mol.nao, mol.nao))
        for atom, (_, _, p0, p1) in enumerate(aoslices[atoms]):
            basis[atom, :, :, p0:p1] = -ip.swapaxes(-1, -2)[:, :, p0:p1]
        yield atoms, basis, basis + basis.swapaxes(-1, -2)


def _transport_generators(ds, values, vectors):
    """Return K with dC = K C at fixed S**(1/2) C via a Sylvester solve."""
    root = np.sqrt(values)
    y = (vectors.conj().T @ ds @ vectors) / (root[:, None] + root[None, :])
    return -(vectors / root) @ y @ vectors.conj().T


def _imag_exchange(mf, dm, terms):
    """Imaginary part of the restricted exchange potential on skew densities."""
    flat = dm.reshape(-1, *dm.shape[-2:])
    result = np.zeros_like(flat)
    for weight, omega in terms:
        result -= .5 * weight * mf.get_k(mf.mol, flat, hermi=2, omega=omega)
    return result.reshape(dm.shape)


def _contract_jk_cpu(mol, dm, xs, out, derivative, *, scale=1.):
    active = np.flatnonzero(np.any(xs, axis=(-2, -1)))
    if not active.size or not np.any(dm):
        return
    dv = derivative(np.concatenate((dm[None], xs[active])))
    # Tr(A B) reverses the indices of B. The sign for skew densities is
    # cancelled by i*i in the product of two imaginary contributions.
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        out[active, atom] += 2 * scale * (
            np.einsum("xij,kij->kx", dv[0, :, p0:p1], xs[active, p0:p1])
            + np.einsum("kxij,ij->kx", dv[1:, :, p0:p1], dm[p0:p1])
        )


def _contract_xc_cpu(mf, mo, occ, dm, xs, out, xctype):
    ni, mol = mf._numint, mf.mol
    if mf.grids.coords is None:
        mf.grids.build(with_non0tab=True)
    vip = np.zeros((3, mol.nao, mol.nao))
    vmat = np.zeros((len(xs), 3, mol.nao, mol.nao))
    ao_loc = mol.ao_loc_nr()
    lda = xctype == "LDA"
    for ao, mask, weight, _ in ni.block_loop(mol, mf.grids, mol.nao, 1 if lda else 2, mf.max_memory):
        ao_rho = ao[0] if lda else ao[:4]
        rho = ni.eval_rho2(mol, ao_rho, mo, occ, mask, xctype)
        vxc, fxc = ni.eval_xc_eff(mf.xc, rho, 2, xctype=xctype)[1:3]
        if lda:
            grad_rks._d1_dot_(vip, mol, ao[1:4], numint._scale_ao(ao[0], weight * vxc[0]), mask, ao_loc, True)
        else:
            wv = weight * vxc
            wv[0] *= .5
            grad_rks._gga_grad_sum_(vip, mol, ao, wv, mask, ao_loc)
        for k, x in enumerate(xs):
            if not np.any(x):
                continue
            rho1 = ni.eval_rho(mol, ao_rho, x, mask, xctype, hermi=1)
            if lda:
                aow = numint._scale_ao(ao[0], weight * fxc[0, 0] * rho1)
                grad_rks._d1_dot_(vmat[k], mol, ao[1:4], aow, mask, ao_loc, True)
            else:
                wv = np.einsum("abg,bg,g->ag", fxc, rho1, weight)
                wv[0] *= .5
                grad_rks._gga_grad_sum_(vmat[k], mol, ao, wv, mask, ao_loc)
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        out[:, atom] -= 2 * (
            np.einsum("xij,kij->kx", vip[:, p0:p1], xs[:, p0:p1])
            + np.einsum("kxij,ij->kx", vmat[:, :, p0:p1], dm[p0:p1])
        )


def _contract_h1_cpu(mf, mo, occ, xs, *, dm_imag=None):
    """Contract the nuclear Fock derivative directly with the two adjoint densities."""
    mol, grad = mf.mol, mf.nuc_grad_method()
    real = np.ascontiguousarray(xs.real)
    dm = (mo * occ) @ mo.T
    out = np.zeros((len(xs), mol.natm, 3))
    hcore = grad.hcore_generator(mol)
    for atom in range(mol.natm):
        out[:, atom] = np.einsum("xij,kji->kx", hcore(atom), real)
    _contract_jk_cpu(mol, dm, real, out, lambda dms: grad.get_j(mol, dms))
    for weight, omega in _exchange_terms(mf):
        _contract_jk_cpu(mol, dm, real, out,
                         lambda dms: grad.get_k(mol, dms, omega=omega), scale=-.5 * weight)
        if dm_imag is not None:
            _contract_jk_cpu(mol, dm_imag, xs.imag, out,
                             lambda dms: grad.get_k(mol, dms, omega=omega, hermi=2),
                             scale=-.5 * weight)
    if isinstance(mf, dft.rks.KohnShamDFT):
        xctype = mf._numint._xc_type(mf.xc)
        if xctype != "HF":
            _contract_xc_cpu(mf, mo, occ, dm, real, out, xctype)
    return out


class _IndefiniteHessian(Exception):
    """Conjugate gradients encountered nonpositive orbital curvature."""


class ZVectorNAC:
    """Analytic static DTO coupling of the restricted molecular (0, 1) pair."""

    def __init__(self, *, tolerance=1e-8, max_iterations=200):
        if (not np.isfinite(tolerance) or tolerance <= 0
                or type(max_iterations) is not int or max_iterations < 1):
            raise ValueError("Z-vector NAC needs a positive tolerance and integer iteration limit")
        self.tolerance, self.max_iterations = tolerance, max_iterations

    def compute(self, execution):
        for provider in execution.providers:
            _reject_implicit_solvent(getattr(provider, "mf", None))
        if (len(execution.providers) != 2 or execution.gauge is None
                or any(not isinstance(p, PySCFProvider) or p.unrestricted for p in execution.providers)):
            raise ValueError("Z-vector NAC requires a restricted molecular PySCF pair")

        provider = execution.providers[0]
        ground, (gauge_ground, gauge_excited) = execution.states[0], execution.gauge
        mol, overlap = provider.mf.mol, provider.overlap
        inverse, half, values, vectors = lowdin_decomposition(overlap)
        exchange = _exchange_terms(provider.mf)
        real_only = provider.density_convention == "paper_real" or not exchange
        dm = ground.density()
        occupied = ground.coefficients[0][:, ground.occupations[0] == 2]
        nocc = occupied.shape[1]
        n, vectors_re = np.linalg.eigh(half @ dm.real @ half)
        if real_only:
            n_h = float(n[-nocc])
            n_l = float(n[-nocc - 1]) if n.size > nocc else 0.
            if n_h - n_l <= 64 * np.finfo(float).eps * max(1., abs(n_h)):
                raise GaugeFailure("Real natural-orbital frontier occupations are degenerate")
            occupied = (inverse @ vectors_re[:, -nocc:]).real
        fock = provider.fock(dm.real).real if real_only else provider.fock(dm)
        c, e = _canonical(occupied, fock, inverse, half)
        co, cv = c[:, :nocc], c[:, nocc:]
        delta = e[nocc:, None] - e[None, :nocc]

        canonical = OrbitalState((co,), (np.full(nocc, 2.),))
        phase = singlet_overlap(gauge_ground, canonical, overlap)
        if abs(phase) <= 1e-12:
            raise GaugeFailure("Cannot lock the Z-vector coupling to the ground-state DTO gauge")
        phase_lock = phase / abs(phase)
        if real_only:
            _, excited = dto_pair((canonical, execution.states[1]), overlap,
                                  reference=(canonical, gauge_excited), cross=overlap, align_all=False)
            phase1 = singlet_overlap(excited, gauge_excited, overlap)
            if abs(phase1) <= 1e-12:
                raise GaugeFailure("Cannot lock the Z-vector coupling to the excited-state DTO gauge")
            phase_lock *= phase1 / abs(phase1)
        else:
            excited = gauge_excited
        t01 = _transition_density(canonical, excited, overlap)
        t10 = _transition_density(excited, canonical, overlap)
        w = (co.conj().T @ overlap @ t10 @ overlap @ c).T

        # Factor Re(P) into weighted real orbitals for PySCF's XC response.
        keep = n > 1e-10
        mo, occ = (inverse @ vectors_re[:, keep]) * np.sqrt(n[keep] / 2), np.full(np.count_nonzero(keep), 2.)
        mf = provider.mf.view(type(provider.mf))
        if hasattr(provider.mf, "grids"):
            mf.grids = copy(provider.mf.grids)
        mf._opt = {}
        if provider._standard_ks():
            mf._numint = _CachedNumInt(provider.mf._numint, provider._blocks)
        mf.mo_coeff, mf.mo_occ = mo, occ
        response = mf.gen_response(mo, occ, hermi=1)

        def veff(density):
            re = np.ascontiguousarray(density.real)
            v = np.asarray(response(re.reshape(-1, *re.shape[-2:]))).reshape(re.shape)
            if not real_only and np.any(density.imag):
                v = v + 1j * _imag_exchange(mf, density.imag, exchange)
            return v

        def density_change(rotation):
            d = cv @ rotation @ co.conj().T
            hermitian = 2 * (d + d.conj().swapaxes(-1, -2))
            return hermitian.real if real_only else hermitian

        def hessian(rotation):
            return delta * rotation + cv.conj().T @ veff(density_change(rotation)) @ co

        # The two targets include the ground-induced rotation of the active DTOs.
        core, pair = (excited.coefficients[0][:, excited.occupations[0] == f] for f in (2, 1))
        p, y = co.conj().T @ overlap @ pair, cv.conj().T @ overlap @ pair
        m = np.sum(abs(p)**2, axis=0)
        if abs(m[0] - m[1]) <= 64 * np.finfo(float).eps:
            raise GaugeFailure("DTO hole/particle eigenvalues are degenerate")
        n_hh, n_pp = (np.linalg.det(co.conj().T @ overlap @ np.column_stack([core, pair[:, j]]))**2
                      for j in (0, 1))
        alpha_e = np.outer(y[:, 1].conj(), p[:, 0]) / (m[0] - m[1])
        beta_e = np.outer(y[:, 0], p[:, 1].conj()) / (m[0] - m[1])
        alpha = np.sqrt(.5) * (n_pp * alpha_e - n_hh * beta_e.conj())
        beta = np.sqrt(.5) * (n_pp * beta_e - n_hh * alpha_e.conj()) - .5 * w[nocc:].conj()
        targets = np.stack((alpha.conj() + beta, 1j * (alpha.conj() - beta)))
        rhs = targets.real if real_only else targets
        try:
            zs = self._solve(hessian, np.maximum(delta, .05), rhs)
        except _IndefiniteHessian:
            zs = self._solve_indefinite_restricted(hessian, delta, rhs)

        dms_z = density_change(zs)
        occ_v = (co.conj().T @ veff(dms_z) @ co).conj()
        h1_term = _contract_h1_cpu(mf, mo, occ, .25 * dms_z, dm_imag=None if real_only else dm.imag)
        raw = np.empty((mol.natm, 3), dtype=complex)
        for atoms, basis, ds in _overlap_derivatives(mol):
            k = _transport_generators(ds, values, vectors)
            a_t = np.einsum("axij,ji->ax", basis + overlap @ k, t01)
            u_t = c.conj().T @ overlap @ k @ co
            b_t = np.einsum("axij,ji->ax", basis, t10) + np.einsum("axpi,pi->ax", u_t, w)
            s1 = c.conj().T @ ds @ co
            u_occ = -.5 * s1[..., :nocc, :]
            occ_response = np.einsum("kij,axij->kax", occ_v, u_occ).real
            pulay = np.einsum("kvi,axvi->kax", zs.conj(), s1[..., nocc:, :] * e[:nocc]).real
            parts = -h1_term[:, atoms] + pulay - occ_response
            relaxed = parts[0] + 1j * parts[1]
            u_tv = u_t[..., nocc:, :]
            relaxed -= np.einsum("axvi,vi->ax", u_tv, alpha) + np.einsum("axvi,vi->ax", u_tv.conj(), beta)
            relaxed -= .5 * np.einsum("axij,ij->ax", u_occ - u_t[..., :nocc, :], w[:nocc]).conj()
            raw[atoms] = phase_lock * (.5 * (a_t - b_t.conj()) + relaxed)
        return self._result(raw)

    def _solve(self, hessian, preconditioner, target):
        """Solve both real-linear adjoint systems in a batched CG recurrence."""
        def inner(a, b):
            return np.sum(a.conj() * b, axis=(-2, -1), keepdims=True).real

        if not target.size:
            return target.copy()
        z = target / preconditioner
        residual = target - hessian(z)
        direction = residual / preconditioner
        rz = inner(residual, direction)
        for _ in range(self.max_iterations):
            active = np.max(abs(residual), axis=(-2, -1), keepdims=True) >= self.tolerance
            if not np.any(active):
                return z
            h = hessian(direction)
            curvature = inner(direction, h)
            if np.any(active & (curvature <= 0)):
                raise _IndefiniteHessian
            step = np.where(active, rz, 0.) / np.where(active, curvature, 1.)
            z, residual = z + step * direction, residual - step * h
            rz, previous = inner(residual, residual / preconditioner), rz
            direction = residual / preconditioner + rz / np.where(previous != 0, previous, 1.) * direction
        if np.max(abs(residual)) < self.tolerance:
            return z
        raise RuntimeError("Z-vector conjugate gradient did not converge")

    def _solve_indefinite_restricted(self, hessian, delta, targets):
        """MINRES on the real and imaginary rotations with a positive preconditioner."""
        size = delta.size

        def pack(z):
            return np.concatenate((z.real.ravel(), z.imag.ravel()))

        def unpack(x):
            return (x[:size] + 1j * x[size:]).reshape(delta.shape)

        floor = 1 / np.maximum(abs(delta.ravel()), .05)
        diagonal = np.tile(floor, 2)
        shape = (2 * size, 2 * size)
        operator = LinearOperator(shape, matvec=lambda x: pack(hessian(unpack(x))), dtype=float)
        preconditioner = LinearOperator(shape, matvec=lambda x: diagonal * x, dtype=float)
        solved = []
        for target in targets:
            rhs = pack(target)
            limit = 10 * self.tolerance * max(1., np.max(abs(rhs)))
            z, _ = minres(operator, rhs, M=preconditioner, rtol=self.tolerance,
                          maxiter=self.max_iterations)
            residual = np.linalg.norm(operator @ z - rhs, ord=np.inf)
            # MINRES's stopping test can pass before the explicit residual does.
            if np.isfinite(residual) and residual > limit:
                z, _ = minres(operator, rhs, x0=z, M=preconditioner, rtol=min(1e-12, self.tolerance),
                              maxiter=self.max_iterations)
                residual = np.linalg.norm(operator @ z - rhs, ord=np.inf)
            if not np.isfinite(residual) or residual > limit:
                raise RuntimeError("Z-vector MINRES did not converge")
            solved.append(unpack(z))
        return np.stack(solved)

    @staticmethod
    def _result(raw):
        if not np.isfinite(raw).all():
            raise ZeroNACError("The Z-vector NAC is non-finite")
        phase = .5 * np.arctan2(2 * np.sum(raw.real * raw.imag), np.sum(raw.real**2 - raw.imag**2))
        direction = (np.exp(-1j * phase) * raw).real
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm <= 64 * np.finfo(float).eps:
            raise ZeroNACError("The Z-vector NAC is zero")
        return NACResult(raw, direction / norm, norm)
