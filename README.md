# RADIANT

Real-time adiabatic states for ab initio surface hopping.

RADIANT accompanies *Energy-Scaled Real-Time TDDFT for Ab Initio Surface
Hopping Dynamics* by Ruiyi Zhou and Jeremy O. Richardson.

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
Importing the core leaves PySCF unloaded. The molecular backend accepts
gas-phase mean fields and rejects PCM and ddCOSMO inputs.

## Hops and restart

Two-state trajectories use `ZVectorNAC` by default. It evaluates two
adjoint responses for the closed-shell ground state, transports the
restricted open-shell singlet with a DTO rotation, and phase-locks the
result to the trajectory's DTO gauge. The static response treats the
propagated ground orbitals as stationary and uses MINRES when conjugate
gradients encounter negative curvature.

`MASH(..., direction_mode="coherence")` rescales momentum along
$\operatorname{Re}[\boldsymbol{d}_{01}(S_x-\mathrm{i}S_y)]$ using the
mass-weighted axis. At zero coherence it uses the principal axis of the
complex coupling. Select `direction_mode="principal_axis"` to use that
axis throughout. Pass `nac=PaperFD()` to use the signed finite-difference
probe with its intrinsic electronic drift subtracted.
`PaperFD(subtract_drift=False)` gives the original paper probe.

The default `hop_tolerance=None` attempts hops at step ends as in
Algorithm 2. Set `hop_tolerance` to use the reversible piecewise
local-diabatization scheme (rev-pc-LD). It locates spin equator crossings
and restarts velocity Verlet on the resulting surface for the remainder
of the step. It handles up to eight crossings per step. Choose a timestep
that brackets the crossings in the trial intervals. The search also
checks the midpoint when the endpoint spins lie in the same hemisphere.

Numeric checkpoints preserve the accepted trajectory, including its
orbitals, DTO phases and hop settings. Load them with matching molecular
providers and the same PySCF version.

```python
from radiant import MASH, Trajectory, load_checkpoint, save_checkpoint

run = Trajectory(execution, nuclei, method=MASH([0., 0., 1.]), hop_tolerance=1e-4)
run.run(100, .4)
save_checkpoint(run, "state.npz")
resumed = load_checkpoint("state.npz", run.execution.providers)
resumed.run(100, .4)
```

## Reproduce the trans-diimide inputs

The trajectories use 6-31G* and PySCF's exchange-only `xc="lda"`, as in
the paper. The fixed-path example drives the nuclei on the excited
surface and records the mapping spin along that path. Table 1 uses
RT-HF and compares coupling directions at the recomputed benchmark
geometry. The benchmark file includes the static finite-difference
direction and reference data provenance.

```bash
python examples/run_diimide.py fixed-path --steps 2 --output fixed-path.npz
python examples/run_diimide.py mash --steps 2 --output mash.npz
python examples/compare_table1.py
python examples/run_ensemble.py --alpha 80 --steps 2000 --output runs/ensemble
```

The ensemble runner uses all 100 samples by default. Use `--start` and
`--stop` for a zero-based range, or `--nac paper-fd` to select the
original signed probe. The samples in
[`initial_conditions/ensemble_ic.npz`](initial_conditions/ensemble_ic.npz)
are the frozen production initial conditions from TDMASH v0.1.1.
Geometry and velocity arrays have shape
`(100, 4, 3)` in atomic units. Spins have shape `(100, 3)` and are
converted to the convention in which `S_z > 0` denotes the excited state.
Use the archive directly for reproduction because the production
Wigner-sampling seed and Hessian are unavailable.

## Tests

The full suite runs 8 CTest tests covering 69 unittest methods. The core
configuration runs 3 CTest tests covering 16 methods with only NumPy
and SciPy installed.

| CTest suite | Methods | Coverage |
| --- | ---: | --- |
| `numerics` | 5 | Cayley frequencies and unit checks |
| `propagation` | 8 | Algorithm 1, moving-basis transport and convergence |
| `backend_validation` | 3 | Lazy imports and the solvent guard |
| `pyscf` | 17 | Molecular energies and forces, execution and input |
| `nac` | 11 | Static differences, Table 1, drift cancellation, phase locking and MINRES |
| `mash` | 18 | DTO overlaps, coherence, pi-MASH and reversible multiple hops |
| `restart` | 5 | Equivalent continuation and atomic checkpoint writes |
| `reproduction` | 2 | Frozen checksum and two-step ensemble smoke test |

```bash
cmake -S . -B build-core -DRADIANT_TEST_PYSCF=OFF
ctest --test-dir build-core --output-on-failure --no-tests=error -j1
cmake -S . -B build
ctest --test-dir build --output-on-failure --no-tests=error -j1
```

## License

MIT. See [LICENSE](LICENSE).
