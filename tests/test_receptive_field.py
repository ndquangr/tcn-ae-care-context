"""Receptive-field formula against the configurations stated in the paper.

RF = 2 * R_enc - 1 + ((L - R_enc) mod s),  R_enc = 1 + (k - 1) * sum(q)
(k: kernel size, q: dilations, L: window length, s: pooling stride).
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "configs" / "sweep"


def receptive_field(k, dilations, L, s):
    r_enc = 1 + (k - 1) * sum(dilations)
    return 2 * r_enc - 1 + ((L - r_enc) % s)


def _load(path):
    return yaml.safe_load(path.read_text())["train"]["autoencoder"]["params"]


SWEEP_IDS = sorted(p.name for p in SWEEP.iterdir() if p.is_dir() and p.name.startswith("tcn_k8_"))


def test_nine_sweep_configurations():
    assert len(SWEEP_IDS) == 9


@pytest.mark.parametrize("config_id", SWEEP_IDS)
def test_rf_matches_config_name_and_dilations(config_id):
    stated = int(re.search(r"_rf(\d+)$", config_id).group(1))
    q_from_name = [int(x) for x in re.search(r"_q([\d-]+)_", config_id).group(1).split("-")]
    for farm in "ABC":
        p = _load(SWEEP / config_id / f"windfarm_{farm}_lr0.001_batch64.yaml")
        assert p["dilations"] == q_from_name
        assert p["n_layers"] == len(q_from_name)
        assert receptive_field(p["kernel_size"], p["dilations"], p["sequence_length"], p["pool_size"]) == stated


def test_rf_matches_results_table():
    df = pd.read_csv(ROOT / "analysis" / "A" / "A_repro_config_seed.csv")
    rf = df.groupby("config")["rf"].first()
    for config_id in SWEEP_IDS:
        p = _load(SWEEP / config_id / "windfarm_A_lr0.001_batch64.yaml")
        assert rf[config_id] == receptive_field(p["kernel_size"], p["dilations"], p["sequence_length"], p["pool_size"])


def test_grid_cells_rf_label():
    cells = json.loads((ROOT / "configs" / "grid" / "W_CONFIGS.json").read_text())["cells"]
    assert len(cells) == 11
    for name, c in cells.items():
        p = _load(ROOT / c["files"][0]["path"])
        stated = int(c["rf"].replace("RF", ""))
        got = receptive_field(p["kernel_size"], p["dilations"], p["sequence_length"], p["pool_size"])
        assert got == stated, (name, got, stated)
