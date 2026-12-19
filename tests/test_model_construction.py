"""Build the TCN autoencoder (needs TensorFlow; skipped when it is not installed)."""
from pathlib import Path

import pytest
import yaml

pytest.importorskip("tensorflow")

ROOT = Path(__file__).resolve().parents[1]


def test_tcn_builds_with_expected_shapes():
    from energy_fault_detector.autoencoders import TCNAutoencoder

    path = ROOT / "configs" / "sweep" / "tcn_k8_L4_q1-2-4-8_rf213" / "windfarm_A_lr0.001_batch64.yaml"
    params = yaml.safe_load(path.read_text())["train"]["autoencoder"]["params"]
    ae = TCNAutoencoder(**params)
    assert ae.receptive_field == 1 + (params["kernel_size"] - 1) * sum(params["dilations"])
    n_features = 20
    model = ae.create_model(input_dimension=n_features)
    assert model.input_shape == (None, params["sequence_length"], n_features)
    assert model.output_shape == (None, params["sequence_length"], n_features)
