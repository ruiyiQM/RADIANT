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
