# RADIANT

RADIANT combines energy-scaled real-time TDDFT with the mapping approach
to surface hopping (RT-TDDFT/MASH).

Ruiyi Zhou and Jeremy O. Richardson,
*Ab Initio Surface Hopping via Energy-Scaled Real-Time Electronic Propagation*,
[arXiv:2610.41686](https://arxiv.org/abs/2610.41686).

## Install

Use Python 3.11 or later. From the repository root, install the molecular
backend with the PySCF version used for the paper.

```bash
python -m pip install '.[pyscf]' 'pyscf==2.14.0'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

The distribution is called `pyradiant`. The core package, imported as
`radiant`, needs only NumPy and SciPy.

## Run two steps locally

These commands run one sample per molecule. The imine examples use the
300 K Wigner samples in [initial_conditions](initial_conditions), PBE/6-31G*,
an energy scale of 20 and a timestep of 0.4 atomic units.

```bash
python examples/run_imines.py ch2nh2p --stop 1 --steps 2 --output runs/ion
python examples/analyze_imines.py runs/ion --csv runs/ion.csv
python examples/run_imines.py ch2nh --stop 1 --steps 2 --output runs/neutral
python examples/analyze_imines.py runs/neutral --csv runs/neutral.csv
python examples/run_ensemble.py --stop 1 --steps 2 --output runs/diimide
```

## Reproduce the real-time ensembles

Use a separate output directory for each set of parameters. Each command
runs the samples sequentially. A full trajectory can take hours. To run a
subset, use zero-based `--start` and exclusive `--stop`. Output numbering
starts at `trajectory_001.npz` for sample 0. Repeating a sample replaces its
file.

### Protonated methanimine (CH₂NH₂⁺)

The ten samples in `wigner_ch2nh2p_10.npz` follow the S₂ (σ → π*) state
for 50 fs (5,168 steps). The driver projects the equilibrium orbitals onto
each sampled geometry and converges the excited state by initial maximum
overlap (IMOM). Only this state propagates. No hops are attempted.

```bash
python examples/run_imines.py ch2nh2p --output runs/s2
python examples/analyze_imines.py runs/s2 --csv runs/s2.csv
```

### Methanimine (CH₂=NH)

The 100 samples in `wigner_ch2nh_100.npz` start on S₁ (n → π*). The driver
propagates S₀ and S₁ for 100 fs, using geometric Z-vector coupling and
`hop_tolerance=1e-4` to resolve spin crossings within each step.

```bash
python examples/run_imines.py ch2nh --alpha 20 --dt .4 --output runs/a20
python examples/run_imines.py ch2nh --alpha 20 --dt .2 --output runs/a20-fine
python examples/run_imines.py ch2nh --alpha 40 --dt .2 --output runs/a40
python examples/analyze_imines.py runs/a20-fine --csv runs/a20-fine.csv
```

The 0.4 and 0.2 steps give 10,335 and 20,670 steps, respectively. For the
other scale factors in Table II, use `--alpha 1`, `5` or `10` with `--dt .4`.
For the 25 fs timestep comparison at 0.4 in Table S3, use
`--start 9 --stop 10 --steps 2584`.

### Read the results

The imine runner records the initial frame and accepted steps in atomic
units. It continues after solver failures and exits with a nonzero status
if any sample failed. Analysis reports completions among the files present,
then uses completed trajectories for the maximum total energy drift and
ensemble curves. The CSV gives time in fs and mean excited-state potential
energy relative to each sample's initial ground-state energy in hartree.

For CH₂=NH, `P_plus` is the fraction with positive spin component $S_z$.
The initial spins already sample the $|S_z(0)|$ distribution. `Y_iso` is
the fraction with $\cos[\phi(t)-\phi(0)] < 0$ for the H–C–N–H dihedral
(atom indices 2, 0, 1, 4). The matched 100-trajectory calculation at
α = 20 and Δt = 0.2 gave final values of 0.65 and 0.42 in Table II.

## Hopping and restart

By default, `MASH(initial_spin, frustrated_hop="spin_flip")` handles a
frustrated hop by **inverting the full spin** ($\mathbf S \to -\mathbf S$).
Nuclear momentum stays unchanged and the trajectory remains on the incident
surface. The alternative `frustrated_hop="reverse_momentum"` reflects the
momentum along the coherence axis and reverses only $S_z$. Select it with
`--frustrated-hop reverse_momentum` for the CH₂=NH comparison.

The library defaults to `coupling="overlap"` with end-of-step hops
(`hop_tolerance=None`). The following example uses the paper's geometric
coupling with a prepared two-state execution and nuclear state. For PBE,
the analytic response uses real natural orbitals of the time-even ground
density. The Crank–Nicolson energy shift affects electronic propagation
while energies and forces retain their physical values.

```python
from radiant import MASH, Trajectory, ZVectorNAC, load_checkpoint, save_checkpoint

run = Trajectory(execution, nuclei, method=MASH([0., 0., 1.]),
                 nac=ZVectorNAC(), coupling="geometric", hop_tolerance=1e-4)
run.run(100, .4)
save_checkpoint(run, "state.npz")
resumed = load_checkpoint("state.npz", run.execution.providers)
resumed.run(100, .4)
```

## Additional example with *trans*-diimide

The original example uses exchange-only LDA/6-31G* and the 100 frozen
samples in `ensemble_ic.npz`. Its runner converts the archived spins to
the positive-$S_z$ excited-state convention. The separate RT-HF comparison
checks coupling directions at a fixed geometry.

```bash
python examples/run_diimide.py fixed-path --steps 2 --output fixed-path.npz
python examples/run_diimide.py mash --steps 2 --output mash.npz
python examples/compare_table1.py
python examples/run_ensemble.py --alpha 80 --steps 2000 --output runs/ensemble
```

For a PBE comparison, the paired real-time and static drivers start from
the same orbitals and the same 300 K Wigner sample.

```bash
python examples/run_ensemble.py --xc pbe --ic initial_conditions/wigner_pbe_100.npz \
  --alpha 20 --dt .4 --energy-shift -0.14190177086616806 --cn-tol 1e-9 \
  --hop-tolerance 1e-4 --stop 1 --steps 25 --oracle --output runs/pbe-rt
python examples/run_static_dscf_mash.py --dt 10 --stop 1 --steps 1 \
  --rt-directory runs/pbe-rt --output runs/pbe-static
```

## Tests

```bash
cmake -S . -B build -DPython3_EXECUTABLE="$(command -v python)"
ctest --test-dir build --output-on-failure --no-tests=error -j1
python -m pip install pytest
python -m pytest -q
```

For core tests only, configure CMake with `-DRADIANT_TEST_PYSCF=OFF`.

## License

[MIT](LICENSE)
