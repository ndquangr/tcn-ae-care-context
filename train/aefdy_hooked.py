"""Entry point used by run_w.py instead of `python aefdy.py`.

    python train/aefdy_hooked.py --mode per-event --farms A,B,C ...      (same CLI as aefdy.py)

It imports the UNMODIFIED snapshot `aefdy.py` from $WGRID_CODE_ROOT (the directory holding aefdy.py and
energy_fault_detector/, i.e. the extracted g1_code_90b96d834.tar.gz), installs the read-only hook
(tools/wgrid_hook.py) and calls `aefdy.main()`.  WGRID_HOOK=0 runs aefdy.main() with no hook at all
(= `python aefdy.py`; used as the control in the smoke gate).

Environment (set by run_w.py):  WGRID_CODE_ROOT, WGRID_HOOK (1|0), WGRID_CELL, WGRID_SEED,
WGRID_SAVE_INPUTS (AB | none | all | A | ...), WGRID_INPUT_DTYPE (float32|float16), WGRID_STRICT (1|0).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
code_root = os.environ.get("WGRID_CODE_ROOT")
if not code_root:
    sys.exit("WGRID_CODE_ROOT is not set (run through train/run_w.py, or export it to the code dir)")
if not (Path(code_root) / "aefdy.py").is_file():
    sys.exit(f"{code_root}/aefdy.py not found")
sys.path.insert(0, code_root)          # same import root as `python aefdy.py` run from the code dir
sys.path.insert(1, str(HERE))

import aefdy  # noqa: E402  (imports numpy/pandas only; TensorFlow is imported lazily by aefdy itself)

if os.environ.get("WGRID_HOOK", "1") != "0":
    import wgrid_hook  # noqa: E402
    wgrid_hook.install(aefdy)

if __name__ == "__main__":
    aefdy.main()
