"""Check the published ensemble and run a two-step molecular example."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose


ROOT = Path(__file__).resolve().parents[1]
ENSEMBLE = ROOT / "initial_conditions" / "ensemble_ic.npz"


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
