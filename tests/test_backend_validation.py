"""Import isolation and the dependency-free solvent guard."""

import subprocess
import sys
from types import SimpleNamespace
import unittest

from radiant.backends import _reject_implicit_solvent


SOLVENT_ERROR = r"implicit-solvent.*with_solvent.*PCM.*ddCOSMO.*gas-phase"


class BackendValidationTests(unittest.TestCase):
    def test_core_exports_import_without_optional_packages(self):
        code = """
import sys
allowed = sys.stdlib_module_names | {'radiant'}
before = set(sys.modules)
import radiant
assert not {name.split('.')[0] for name in sys.modules.keys() - before} - allowed

import numpy
import scipy.linalg
before = set(sys.modules)
assert 'PySCFProvider' in dir(radiant)
for name in ('CNOptions', 'LocalExecution', 'MASH', 'PaperFD', 'Trajectory', 'load_checkpoint', 'save_checkpoint'):
    getattr(radiant, name)
roots = {name.split('.')[0] for name in sys.modules.keys() - before} - (allowed | {'numpy', 'scipy'})
assert not roots, sorted(roots)
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_missing_or_none_solvent_is_allowed(self):
        _reject_implicit_solvent(SimpleNamespace())
        _reject_implicit_solvent(SimpleNamespace(with_solvent=None))

    def test_non_none_solvent_is_rejected(self):
        for solvent in (object(), False):
            with self.subTest(solvent=solvent):
                with self.assertRaisesRegex(ValueError, SOLVENT_ERROR):
                    _reject_implicit_solvent(SimpleNamespace(with_solvent=solvent))
