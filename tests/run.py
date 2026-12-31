"""Run the bundled offline suite from the repository root."""
import sys
import unittest
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "skills" / "icpc-reaction" / "scripts"))
suite = unittest.defaultTestLoader.discover(str(here))
sys.exit(0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1)
