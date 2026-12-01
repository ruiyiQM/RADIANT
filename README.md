# RADIANT

Real-time adiabatic states for ab initio surface hopping.

RADIANT implements energy-scaled real-time TDDFT with the accelerated
Crank-Nicolson predictor-corrector of Algorithm 1. A dynamical transition
orbital (DTO) gauge provides overlaps for the closed-shell ground state
and the restricted open-shell singlet. Two-state MASH propagates the
mapping spin and uses the pi-MASH spin flip for frustrated hops. Nuclear
motion uses velocity Verlet.

## Installation

Python 3.11 or later is required. The core uses NumPy and SciPy. Install
the optional PySCF dependency to run molecular trajectories.

```bash
python -m pip install '.[pyscf]'
```

The distribution is called `pyradiant` and the import is `radiant`.

## License

MIT. See [LICENSE](LICENSE).
