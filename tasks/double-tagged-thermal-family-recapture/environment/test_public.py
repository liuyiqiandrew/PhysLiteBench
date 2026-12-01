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


def test_family_record_relation_values():
    calibration = json.loads((Path(__file__).parent / "data/calibration.json").read_text())
    model = Model().fit(calibration)
    config = {
        "observable": "family_record",
        "ratios": [0.2, 0.4],
        "variances": [0.77, 1.03],
        "beta": 2.27,
        "weights": [[0.78, 1.04, 0.83, 1.22, 0.61], [1.11, 0.69, 1.3, 0.58, 0.74]],
        "reads": [-1, -1],
        "initial_read": "any",
        "probe": None,
    }
    values = ("site", "family", "different_families", "any")
    scores = model.predict([{**config, "relation": value} for value in values])
    assert isinstance(scores, np.ndarray) and scores.shape == (len(values),)
    assert np.isfinite(scores).all()
