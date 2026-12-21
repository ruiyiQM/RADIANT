"""Generate 300 K PBE/6-31G* Wigner samples and excited-state MASH spins."""

import argparse
from pathlib import Path

import numpy as np
from pyscf.data import nist
from pyscf.hessian import thermo
from scipy.optimize import minimize

from run_diimide import make_mol, make_rks, projected_density


SEED = 20261208
TEMPERATURE = 300.
N_SAMPLES = 100


def trans_geometry(parameters):
    nn, nh, angle = parameters
    along, across = nh * np.cos(angle), nh * np.sin(angle)
    return np.array([[-nn / 2, 0., 0.], [nn / 2, 0., 0.],
                     [-nn / 2 + along, across, 0.],
                     [nn / 2 - along, across * np.cos(np.pi), across * np.sin(np.pi)]])


def optimize():
    previous = None

    def mean_field(parameters):
        mol = make_mol(trans_geometry(parameters))
        mol.max_memory = 1000
        return make_rks(mol, "PBE")

    def objective(parameters):
        nonlocal previous
        field = mean_field(parameters)
        field.kernel(dm0=None if previous is None else projected_density(field, previous))
        if not field.converged:
            raise RuntimeError("PBE failed during the equilibrium geometry optimization")
        previous = (field.mol, field.mo_coeff, field.mo_occ)
        grad = field.nuc_grad_method()
        grad.grid_response = True
        cartesian_gradient = grad.kernel()
        jacobian = np.array([(trans_geometry(parameters + delta) - trans_geometry(parameters - delta)) / 2e-5
                             for delta in np.eye(3) * 1e-5])
        return field.e_tot, np.einsum("aij,ij->a", jacobian, cartesian_gradient)

    guess = np.array([1.252 / nist.BOHR, 1.028 / nist.BOHR, np.deg2rad(106.85)])
    result = minimize(objective, guess, method="BFGS", jac=True, options={"gtol": 1e-6, "maxiter": 90})
    if not result.success:
        raise RuntimeError(result.message)
    field = mean_field(result.x)
    field.kernel()
    if not field.converged:
        raise RuntimeError("PBE failed at the optimized geometry")
    field.reset()  # Rebuild the quadrature for the Hessian at the final geometry.
    return field


def align_eckart(positions, velocities, reference, mass):
    positions = positions - (mass @ positions) / mass.sum()
    velocities = velocities - (mass @ velocities) / mass.sum()
    left, _, right = np.linalg.svd((positions * mass[:, None]).T @ reference)
    rotation = (left * [1., 1., np.sign(np.linalg.det(left @ right))]) @ right
    positions, velocities = positions @ rotation, velocities @ rotation
    velocities -= (mass @ velocities) / mass.sum()
    inertia = np.eye(3) * (mass @ np.sum(positions**2, axis=1)) - (positions * mass[:, None]).T @ positions
    angular_momentum = np.sum(mass[:, None] * np.cross(positions, velocities), axis=0)
    velocities -= np.cross(np.linalg.solve(inertia, angular_momentum), positions)
    velocities -= (mass @ velocities) / mass.sum()
    return positions, velocities


def sample(field):
    mol = field.mol
    mass_amu = mol.atom_mass_list(isotope_avg=True)
    mass = mass_amu * nist.ATOMIC_MASS / nist.E_MASS
    hessian = field.Hessian()
    hessian.grid_response = False  # This archive uses the frozen-grid analytical Hessian.
    raw = hessian.kernel()
    vibration = thermo.harmonic_analysis(mol, raw, mass=mass_amu, imaginary_freq=False)
    frequencies = vibration["freq_wavenumber"]
    omega = frequencies / (nist.HARTREE2J / (nist.PLANCK * nist.LIGHT_SPEED_SI * 100.))
    if len(omega) != 6 or not np.isfinite(omega).all() or np.any(omega <= 0):
        raise ValueError("Wigner sampling requires six positive internal harmonic frequencies")
    equilibrium = mol.atom_coords() - (mass @ mol.atom_coords()) / mass.sum()
    rng = np.random.default_rng(SEED)
    beta = nist.HARTREE2J / (nist.BOLTZMANN * TEMPERATURE)
    thermal_factor = 1 / np.tanh(beta * omega / 2)
    q = rng.normal(size=(N_SAMPLES, len(omega))) * np.sqrt(thermal_factor / (2 * omega))
    p = rng.normal(size=q.shape) * np.sqrt(thermal_factor * omega / 2)
    u = rng.random(N_SAMPLES)
    phi = rng.uniform(0, 2 * np.pi, N_SAMPLES)
    z, r = np.sqrt(u), np.sqrt(1 - u)
    # The legacy archive reverses the signs of the second and third components.
    spin = np.column_stack((r * np.cos(phi), -r * np.sin(phi), -z))
    modes = vibration["norm_mode"] / np.sqrt(nist.ATOMIC_MASS / nist.E_MASS)
    coords = equilibrium + np.einsum("im,max->iax", q, modes)
    vel = np.einsum("im,max->iax", p, modes)
    for i in range(N_SAMPLES):
        coords[i], vel[i] = align_eckart(coords[i], vel[i], equilibrium, mass)
    return dict(coords=coords, vel=vel, eq_coords=equilibrium, freqs_cm1=frequencies, hessian=raw,
                seed=SEED, mass_amu=mass_amu, normal_mode_displacements=q, normal_mode_momenta=p, spin=spin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = sample(optimize())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **data)
    print(f"{args.output}: {N_SAMPLES} samples from seed {SEED}")


if __name__ == "__main__":
    main()
