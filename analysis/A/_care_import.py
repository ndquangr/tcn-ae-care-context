"""Load energy_fault_detector.evaluation.care_score without the package __init__ (which needs TensorFlow).

Only CAREScore and its pure-numpy/sklearn helpers are used; no model code is imported.
"""
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _stub_pkg(name, path):
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    sys.modules[name] = mod


def load_care_score():
    if "energy_fault_detector" not in sys.modules:
        _stub_pkg("energy_fault_detector", REPO_ROOT / "energy_fault_detector")
        _stub_pkg("energy_fault_detector.evaluation", REPO_ROOT / "energy_fault_detector" / "evaluation")
    from energy_fault_detector.evaluation import care_score
    return care_score
