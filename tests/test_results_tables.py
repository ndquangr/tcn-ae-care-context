"""Recompute a few table values from the CSV files in analysis/ and compare with the generated tables."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_sweep_care_mean_and_sd_in_table1():
    df = pd.read_csv(ROOT / "analysis" / "A" / "A_repro_config_seed.csv")
    assert len(df) == 90 and df.config.nunique() == 9 and (df.groupby("config").size() == 10).all()
    g = df.groupby("config")["care_json"]
    table1 = (ROOT / "paper" / "tables" / "table1.tex").read_text()
    for cfg, rf in [("tcn_k8_L1_q1_rf15", 15), ("tcn_k8_L4_q1-2-4-8_rf213", 213)]:
        text = f"${g.mean()[cfg]:.4f}{{\\pm}}{g.std(ddof=1)[cfg]:.4f}$"
        assert text in table1, (cfg, text)


def test_grid_has_eleven_cells_with_95_events():
    ev = pd.read_csv(ROOT / "analysis" / "C" / "results_full" / "grid_events.csv", low_memory=False)
    per_cell = ev.groupby(["config", "seed"]).size()
    assert ev.config.nunique() == 11
    assert (per_cell == 95).all()


def test_make_floats_tables_are_reproducible(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "out"
    (out / "tables").mkdir(parents=True)
    for p in (ROOT / "paper" / "tables").glob("table*_caption.tex"):
        (out / "tables" / p.name).write_text(p.read_text())
    subprocess.run([sys.executable, str(ROOT / "paper" / "make_floats.py"), "--out", str(out)], check=True,
                   capture_output=True)
    for n in range(1, 6):
        assert (out / "tables" / f"table{n}.tex").read_text() == (ROOT / "paper" / "tables" / f"table{n}.tex").read_text()
