"""Check the published ensemble and run a two-step molecular example."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose


ROOT = Path(__file__).resolve().parents[1]
ENSEMBLE = ROOT / "initial_conditions" / "ensemble_ic.npz"
PBE_ENSEMBLE = ROOT / "initial_conditions" / "wigner_pbe_100.npz"


class ReproductionTests(unittest.TestCase):
    def test_frozen_ensemble_checksum_and_shapes(self):
        expected = "eed733936ff2e73a6088838efe97ab1015f8644eb7529b5880d6adb2dd11d174"
        self.assertEqual(hashlib.sha256(ENSEMBLE.read_bytes()).hexdigest(), expected)
        with np.load(ENSEMBLE, allow_pickle=False) as data:
            self.assertEqual(set(data.files), {"coords", "vel", "spin"})
            self.assertEqual(data["coords"].shape, (100, 4, 3))
            self.assertEqual(data["vel"].shape, (100, 4, 3))
            self.assertEqual(data["spin"].shape, (100, 3))
            self.assertTrue(all(np.isfinite(data[key]).all() for key in data.files))
            self.assertTrue(np.all(data["spin"][:, 2] < 0.))
            assert_allclose(np.linalg.norm(data["spin"], axis=1), 1., atol=1e-12, rtol=0)

    def test_frozen_pbe_wigner_checksum_rigid_momenta_and_spins(self):
        expected = "61231d531684e2ed9b96f5a038bb07233874b2fa5edca2b2188e43f55641595a"
        self.assertEqual(hashlib.sha256(PBE_ENSEMBLE.read_bytes()).hexdigest(), expected)
        with np.load(PBE_ENSEMBLE, allow_pickle=False) as data:
            coords, vel, mass = (data[key] for key in ("coords", "vel", "mass_amu"))
            self.assertEqual(coords.shape, (100, 4, 3))
            self.assertEqual(vel.shape, coords.shape)
            self.assertEqual(data["seed"].item(), 20261208)
            self.assertTrue(np.all(data["freqs_cm1"] > 0))
            assert_allclose(np.einsum("a,iax->ix", mass, coords), 0., atol=1e-12, rtol=0)
            assert_allclose(np.einsum("a,iax->ix", mass, vel), 0., atol=1e-12, rtol=0)
            assert_allclose(np.einsum("a,iax->ix", mass, np.cross(coords, vel)), 0., atol=1e-12, rtol=0)
            spins = data["spin"]
            self.assertEqual(spins.shape, (100, 3))
            assert_allclose(np.linalg.norm(spins, axis=1), 1., atol=1e-12, rtol=0)
            public_sz = -spins[:, 2]
            self.assertTrue(np.all((0 <= public_sz) & (public_sz <= 1)))
            self.assertAlmostEqual(public_sz.mean(), 2 / 3, delta=.05)

    def test_trans_diimide_runs_two_steps_from_the_frozen_ensemble(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "ensemble"
            subprocess.run([sys.executable, str(ROOT / "examples" / "run_ensemble.py"),
                            "--start", "0", "--stop", "1", "--steps", "2",
                            "--output", str(output)], cwd=folder, check=True)
            self.assertEqual([file.name for file in output.iterdir()], ["trajectory_001.npz"])
            with np.load(output / "trajectory_001.npz", allow_pickle=False) as data:
                self.assertTrue(data["completed"].item())
                self.assertEqual(data["positions"].shape, (2, 4, 3))
                self.assertEqual(data["energies"].shape, (2, 2))
                self.assertTrue(np.isfinite(data["total_energy"]).all())
                assert_allclose(data["time"], [.4, .8], atol=0, rtol=0)
                assert_allclose(np.linalg.norm(data["spin"], axis=1), 1., atol=1e-12, rtol=0)

    def test_pbe_real_time_and_static_oracle_use_the_same_initial_states(self):
        with tempfile.TemporaryDirectory() as folder:
            rt, static = Path(folder) / "rt", Path(folder) / "static"
            subprocess.run([sys.executable, str(ROOT / "examples" / "run_ensemble.py"),
                            "--stop", "1", "--steps", "2", "--alpha", "20", "--xc", "pbe",
                            "--ic", str(PBE_ENSEMBLE), "--energy-shift", "-.14190177086616806",
                            "--cn-tol", "1e-9", "--hop-tolerance", "1e-4", "--n-substeps", "1",
                            "--frustrated-hop", "reverse_momentum", "--oracle", "--output", str(rt)],
                           cwd=folder, check=True)
            subprocess.run([sys.executable, str(ROOT / "examples" / "run_static_dscf_mash.py"),
                            "--stop", "1", "--steps", "1", "--dt", ".8", "--occupation", "imom",
                            "--frustrated-hop", "reverse_momentum", "--rt-directory", str(rt),
                            "--output", str(static)], cwd=folder, check=True)
            with (np.load(rt / "trajectory_001.npz", allow_pickle=False) as realtime,
                  np.load(static / "trajectory_001.npz", allow_pickle=False) as adiabatic):
                self.assertTrue(realtime["completed"].item())
                self.assertTrue(adiabatic["completed"].item())
                assert_allclose(realtime["initial_energies"], adiabatic["initial_energies"], atol=0, rtol=0)
                assert_allclose(realtime["time"][-1], adiabatic["time"][-1], atol=0, rtol=0)
            report = json.loads((static / "statistics.json").read_text())
            self.assertEqual(report["paired_outcomes"], {"completed/completed": 1})
            self.assertEqual(report["oracle_outcomes"], {f"{name}/converged": 1
                                                        for name in ("cold", "warm", "rt_density")})

    def test_imine_inputs_and_first_step(self):
        cases = [
            ("ch2nh", 100, 5, "900ac20685d8d1552f76a3abb2ecbf88bf1f1a5eabcc60c539d5b59658d52fcd"),
            ("ch2nh2p", 10, 6, "1e83eea0b5ef69a59dffbe1ce271f36262323d45d626a2c6266b237ce16712ef"),
        ]
        examples = ROOT / "examples"
        for system, count, atoms, checksum in cases:
            with self.subTest(system=system), tempfile.TemporaryDirectory() as folder:
                archive = ROOT / "initial_conditions" / f"wigner_{system}_{count}.npz"
                self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), checksum)
                with np.load(archive, allow_pickle=False) as data:
                    self.assertEqual(data["coords"].shape, (count, atoms, 3))
                    self.assertEqual(data["vel"].shape, data["coords"].shape)
                    self.assertTrue(all(np.isfinite(a).all() for a in data.values() if a.dtype.kind != "U"))
                    if system == "ch2nh":
                        self.assertTrue(np.all(data["spin"][:, 2] > 0))
                        assert_allclose(np.linalg.norm(data["spin"], axis=1), 1., atol=1e-12, rtol=0)
                    else:
                        self.assertEqual(np.count_nonzero(data["ref_mo_occ"] == 1), 2)
                subprocess.run([sys.executable, str(examples / "run_imines.py"), system,
                                "--steps", "1", "--stop", "1", "--output", folder], cwd=folder, check=True)
                subprocess.run([sys.executable, str(examples / "analyze_imines.py"), folder,
                                "--csv", "curve.csv"], cwd=folder, check=True)
                curve = np.loadtxt(Path(folder) / "curve.csv", delimiter=",", skiprows=1)
                self.assertTrue(np.isfinite(curve).all())
                assert_allclose(curve[:, 0], [0., .4 * .024188843265857], rtol=1e-10)
                if system == "ch2nh":
                    assert_allclose(curve[:, 2:], [[1., 0.], [1., 0.]])
                else:
                    # Initial vertical excitation in eV, Supplementary Table S2.
                    self.assertAlmostEqual(curve[0, 1] * 27.211386245988, 7.525, delta=.0005)

    def test_imine_analysis_uses_survivors_and_initial_dihedral(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            settings = dict(system="ch2nh", alpha=20., dt=.4, steps=1, frustrated_hop="spin_flip")
            positions = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                   [0., -1., 0.], [1., 1., 0.]]] * 2)
            for index in range(2):
                positions[1, 4, 1] = (-1.)**index
                np.savez(path / f"trajectory_{index + 1:03d}.npz", **settings, index=index, completed=True,
                         time=[0., .4], total_energy=[1., 1.], ground_energy=0., energies=[[0., 1.]] * 2,
                         positions=positions, spin=[[0., 0., 1.], [0., 0., (-1.)**index]])
            np.savez(path / "trajectory_003.npz", **settings, index=2, completed=False)
            result = subprocess.run([sys.executable, str(ROOT / "examples" / "analyze_imines.py"),
                                     folder, "--csv", "curve.csv"], cwd=folder, check=True,
                                    capture_output=True, text=True)
            self.assertIn("completed=2/3", result.stdout)
            curve = np.loadtxt(path / "curve.csv", delimiter=",", skiprows=1)
            assert_allclose(curve[:, 2:], [[1., 0.], [.5, .5]])
