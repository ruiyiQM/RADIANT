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

# Copyright (c) 2026 Ruiyi Zhou
"""Molecular RHF/RKS/UHF/UKS Fock, energy and fixed-Lowdin-coordinate force.

PySCF is a local provider, not a propagator. No SCF is run after construction.
The optional paper_real convention explicitly reproduces the restricted
TDMASH v0.1.0 density approximation; complex is the native PySCF functional.
"""

from collections import OrderedDict
from copy import copy, deepcopy
from hashlib import sha256
import inspect

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.dft import numint
from pyscf.lib import logger

from radiant.backends import _reject_implicit_solvent
from radiant.core.state import OrbitalState
from radiant.core.transport import lowdin, lowdin_pulay


_GEOM_CACHE = OrderedDict()
_GRID_CONFIG = ("level", "atom_grid", "prune", "radi_method", "radii_adjust", "becke_scheme",
                "atomic_radii", "alignment", "cutoff", "symmetry")
_GRID_FIELDS = ("coords", "weights", "non0tab", "screen_index", "atm_idx", "quadrature_weights")


def _geometry_key(mf, positions):
    mol = mf.mol
    env = mol._env.copy()
    for start in mol._atm[:, gto.PTR_COORD]:
        env[start:start + 3] = 0.
    env[gto.mole.AS_RINV_ORIG_ATOM] = 0.
    digest = sha256()
    for array in (mol._atm, mol._bas, env, positions):
        data = array.tobytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    config = tuple(getattr(mf.grids, attr) for attr in _GRID_CONFIG)
    grid_config = tuple((value.dtype.str, value.shape, value.tobytes())
                        if isinstance(value, np.ndarray) else value for value in config)
    symbols = tuple(mol.atom_symbol(i) for i in range(mol.natm))
    digest.update(repr((type(mf).__name__, mol.charge, mol.spin, bool(mol.cart), mol.nucmod, mol.nucprop,
                        symbols, mol.symmetry, mf._numint.omega, mf._numint.cutoff, grid_config)).encode())
    return digest.digest()


def _exchange_terms(mf):
    if not isinstance(mf, dft.rks.KohnShamDFT):
        return ((1., None),)
    omega, alpha, hybrid = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    terms = ((hybrid, None),) if hybrid else ()
    if omega and alpha != hybrid:
        terms += ((alpha - hybrid, abs(omega)),)
    return terms


class _CachedNumInt(numint.NumInt):
    def __init__(self, base_ni, block_store):
        self.__dict__.update(vars(base_ni))
        self._block_store = block_store

    def block_loop(self, mol, grids, nao=None, deriv=0, max_memory=2000, non0tab=None, blksize=None, buf=None):
        if (non0tab is not None or blksize is not None or buf is not None or grids.coords is None
                or mol is not grids.mol):
            yield from super().block_loop(mol, grids, nao, deriv, max_memory, non0tab, blksize, buf)
            return
        nao_val = mol.nao if nao is None else nao
        ngrids = grids.coords.shape[0]
        comp = (deriv + 1) * (deriv + 2) * (deriv + 3) // 6
        if ngrids * nao_val * comp * 8 > 96 * 1024**2:
            yield from super().block_loop(mol, grids, nao, deriv, max_memory)
            return

        # Use one block size across the Fock and response memory budgets.
        sat_blk = max(4, min(ngrids // numint.BLKSIZE + 1, 1200)) * numint.BLKSIZE
        slot = (nao_val, deriv)
        cached = self._block_store.get(slot)
        if (cached is None or cached[0] is not grids.coords or cached[1] is not grids.weights
                or cached[2] is not grids.non0tab or cached[3] != sat_blk):
            built = []
            for ao, mask, weight, coords in super().block_loop(mol, grids, nao, deriv, max_memory, blksize=sat_blk):
                raw_buf = numint._empty_aligned(ao.size)
                ao_copy = np.ndarray(ao.shape, dtype=ao.dtype, buffer=raw_buf, strides=ao.strides)
                np.copyto(ao_copy, ao)
                ao_copy.setflags(write=False)
                built.append((ao_copy, mask, weight, coords))
            cached = (grids.coords, grids.weights, grids.non0tab, sat_blk, tuple(built))
            self._block_store[slot] = cached
        yield from cached[4]


def validate_molecular_mf(mean_field):
    _reject_implicit_solvent(mean_field)
    if (not isinstance(mean_field, (scf.hf.RHF, scf.uhf.UHF))
            or isinstance(mean_field, scf.rohf.ROHF) or not isinstance(mean_field.mol, gto.Mole)):
        raise ValueError("Only molecular RHF/RKS/UHF/UKS are supported")
    if not mean_field.converged:
        raise ValueError("Initial SCF must have converged")
    if mean_field.mol.has_ecp() or mean_field.mol._pseudo:
        raise ValueError("ECP/pseudopotential forces are not validated")
    if hasattr(mean_field, "with_df") or getattr(mean_field, "with_x2c", None) is not None:
        raise ValueError("Use an all-electron, nonrelativistic model with direct integrals")
    if isinstance(mean_field, dft.rks.KohnShamDFT):
        if mean_field.do_nlc() or mean_field._numint._xc_type(mean_field.xc) not in ("LDA", "GGA", "HF"):
            raise ValueError("Only LDA/GGA and their hybrids are validated")


class PySCFProvider:
    def __init__(self, mean_field, *, density_convention="complex"):
        validate_molecular_mf(mean_field)
        if density_convention not in ("complex", "paper_real"):
            raise ValueError("Unknown density convention")
        self.unrestricted = isinstance(mean_field, scf.uhf.UHF)
        if self.unrestricted and density_convention == "paper_real":
            raise ValueError("paper_real is a restricted paper convention")
        self.mf = deepcopy(mean_field)
        self.mf._opt = {}  # PySCF serialization clears this lazy direct-SCF cache to None.
        self.density_convention = density_convention
        self._blocks = {}
        self._veff_cache = None

    def __deepcopy__(self, memo):
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        result.__dict__ = deepcopy({key: value for key, value in vars(self).items()
                                    if key not in ("_blocks", "_veff_cache")}, memo)
        result._blocks = {}
        result._veff_cache = None
        result.mf._opt = {}
        return result

    @property
    def positions(self):
        return self.mf.mol.atom_coords(unit="Bohr")

    @property
    def overlap(self):
        return self.mf.get_ovlp()

    def initial_state(self):
        coeff = self.mf.mo_coeff if self.unrestricted else (self.mf.mo_coeff,)
        occ = self.mf.mo_occ if self.unrestricted else (self.mf.mo_occ,)
        return OrbitalState(tuple(c[:, f > 0] for c, f in zip(coeff, occ)),
                            tuple(f[f > 0] for f in occ))

    def _standard_ks(self):
        mf = self.mf
        return (type(mf) in (dft.rks.RKS, dft.uks.UKS)
                and type(mf._numint) is numint.NumInt
                and not any(inspect.isroutine(value) for value in vars(mf._numint).values())
                and type(mf.grids) is dft.gen_grid.Grids
                and getattr(mf, "small_rho_cutoff", 0) <= 1e-20)

    def prepare_geometry(self, positions):
        positions = np.asarray(positions, dtype=float)
        if positions.shape != self.positions.shape or not np.isfinite(positions).all():
            raise ValueError("Invalid molecular geometry")
        if np.array_equal(positions, self.positions):
            return self.overlap
        self._veff_cache = None
        standard_ks = self._standard_ks()
        if standard_ks:
            key = _geometry_key(self.mf, positions)
            entry = _GEOM_CACHE.get(key)
            candidate = self.mf.view(type(self.mf))
            candidate.grids = copy(self.mf.grids)
            if entry is not None:
                _GEOM_CACHE.move_to_end(key)
                template, overlap, grid_data, blocks = entry
                candidate.reset(template.copy(deep=False))
                for attr, value in grid_data.items():
                    setattr(candidate.grids, attr, value)
                self.mf, self._blocks = candidate, blocks
                return overlap.copy()
        else:
            self._blocks = {}
            candidate = deepcopy(self.mf)

        mol = self.mf.mol.set_geom_(positions, unit="Bohr", inplace=False)
        candidate.reset(mol)
        overlap = candidate.get_ovlp()
        lowdin(overlap)
        if mol.ao_labels() != self.mf.mol.ao_labels():
            raise ValueError("AO identity changed")
        if standard_ks:
            candidate.grids.build(with_non0tab=True)
            grid_data = {}
            for attr in _GRID_FIELDS:
                value = getattr(candidate.grids, attr, None)
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)
                grid_data[attr] = value
            self._blocks = {}
            _GEOM_CACHE[key] = mol, overlap, grid_data, self._blocks
            if len(_GEOM_CACHE) > 2:
                _GEOM_CACHE.popitem(last=False)
        self.mf = candidate
        return overlap.copy() if standard_ks else overlap

    def _density(self, density):
        dm = np.asarray(density)
        n = self.mf.mol.nao
        expected = (2, n, n) if self.unrestricted else (n, n)
        if (dm.shape != expected or not np.isfinite(dm).all()
                or not np.allclose(dm, dm.conj().swapaxes(-1, -2), atol=1e-12, rtol=0)):
            raise ValueError("Density must be finite and Hermitian with the model's spin shape")
        return dm.real if self.density_convention == "paper_real" else dm

    def _eval_veff(self, dm):
        mf = self.mf
        dm_eff = np.ascontiguousarray(dm.real) if not _exchange_terms(mf) else dm
        grids = getattr(mf, "grids", None)
        coords = getattr(grids, "coords", None)
        omega = getattr(getattr(mf, "_numint", None), "omega", None)
        xc = getattr(mf, "xc", None)
        cached = self._veff_cache
        if (cached is not None and cached[0] is mf.mol and cached[1] is coords
                and cached[2] == xc and cached[3] == omega and cached[4].dtype == dm_eff.dtype
                and np.array_equal(cached[4], dm_eff)):
            return dm_eff, cached[5]
        if self._standard_ks():
            with lib.temporary_env(mf, _numint=_CachedNumInt(mf._numint, self._blocks)):
                vhf = mf.get_veff(mf.mol, dm_eff)
        else:
            vhf = mf.get_veff(mf.mol, dm_eff)
        dm_saved = dm_eff.copy()
        dm_saved.setflags(write=False)
        coords_after = getattr(getattr(mf, "grids", None), "coords", None)
        self._veff_cache = (mf.mol, coords_after, xc, omega, dm_saved, vhf)
        return dm_eff, vhf

    def fock(self, density, time=0.):
        """Physical H[P], evaluated with the joint alpha/beta trial density."""
        if not np.isfinite(time):
            raise ValueError("Physical time must be finite")
        _, vhf = self._eval_veff(self._density(density))
        return self.mf.get_hcore() + vhf

    def energy(self, state):
        dm, vhf = self._eval_veff(self._density(state.density()))
        return float(self.mf.energy_tot(dm=dm, h1e=self.mf.get_hcore(), vhf=vhf).real)

    def forces(self, state):
        """Negative dE/dR at fixed X=S**(1/2) C, including DFT grid response.

        PySCF's real AO derivative JK routine needs separate real/imaginary
        contractions; passing a complex density directly silently drops it.
        """
        dm0 = self._density(state.density())
        fock = self.fock(dm0)
        dm = dm0 if self.unrestricted else dm0[None]
        focks = fock if self.unrestricted else fock[None]
        grad = self.mf.nuc_grad_method()
        log = logger.new_logger(grad)
        if isinstance(self.mf, dft.rks.KohnShamDFT):
            grad.grid_response = True
        vhf = grad.get_veff(self.mf.mol, dm0.real)
        terms = _exchange_terms(self.mf)
        use_complex_exchange = bool(terms) and np.any(dm0.imag)
        derivative = np.asarray(vhf, dtype=complex if use_complex_exchange else None).reshape(
            (len(dm), 3, *dm0.shape[-2:]))
        if use_complex_exchange:
            imaginary = np.zeros(derivative.shape)
            for weight, omega in terms:
                imaginary += weight * grad.get_k(self.mf.mol, dm0.imag, omega=omega).reshape(derivative.shape)
            derivative = derivative - (1j if self.unrestricted else .5j) * imaginary
        metric_density = sum(lowdin_pulay(self.overlap, d, h) for d, h in zip(dm, focks))
        hcore_deriv = grad.hcore_generator(self.mf.mol)
        s1 = grad.get_ovlp(self.mf.mol)
        de = np.zeros((self.mf.mol.natm, 3))
        for ia, (_, _, p0, p1) in enumerate(self.mf.mol.aoslice_by_atom()):
            de[ia] += np.einsum("xij,ji->x", hcore_deriv(ia), dm.sum(axis=0)).real
            de[ia] += 2 * np.einsum("sxij,sji->x", derivative[:, :, p0:p1], dm[:, :, p0:p1]).real
            de[ia] -= 2 * np.einsum("xij,ji->x", s1[:, p0:p1], metric_density[:, p0:p1]).real
            de[ia] += grad.extra_force(ia, locals())
        result = -(de + grad.grad_nuc())
        if not np.isfinite(result).all():
            raise ValueError("Non-finite fixed-X force")
        return result

    @staticmethod
    def cross_overlap(left_mol, right_mol):
        return gto.intor_cross("int1e_ovlp", left_mol, right_mol)
