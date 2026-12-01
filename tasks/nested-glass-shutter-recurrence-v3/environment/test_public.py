from pathlib import Path
import json

import numpy as np

from model import Model


def test_interface_and_calibration():
    records = json.loads((Path(__file__).parent / "data/calibration.json").read_text())
    model = Model()
    assert model.fit(records) is model
    values = model.predict([row["input"] for row in records])
    assert isinstance(values, np.ndarray) and values.shape == (len(records),)
    assert np.isfinite(values).all()
    residual = (values - np.array([r["value"] for r in records])) / [r["sigma"] for r in records]
    assert residual @ residual / (len(records) - 1) < 1.5
    assert model.predict([]).shape == (0,)


def test_shutter_relation_values():
    records = json.loads((Path(__file__).parent / "data/calibration.json").read_text())
    model = Model().fit(records)
    config = {
        "observable": "shutter_record",
        "ratios": [0.19, 0.36, 0.58],
        "variances": [0.73, 0.91, 1.07],
        "beta": 2.26,
        "settings": [
            {"open": [True, True, False, True], "shifts": [0.21, -0.4, 0.19], "read": "any"},
            {"open": [False, True, True, True], "shifts": [-0.34, 0.12, 0.38], "read": "any"},
        ],
        "probes": [{"scope": "branch", "phase": -1, "center": 0.43, "width": 0.34}],
    }
    values = ("family", "branch", "site", "different_families", "different_branches", "any")
    estimates = model.predict([{**config, "relation": value} for value in values])
    assert isinstance(estimates, np.ndarray) and estimates.shape == (len(values),)
    assert np.isfinite(estimates).all()
