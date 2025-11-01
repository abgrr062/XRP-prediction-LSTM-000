import pytest
import numpy as np
from apis.execution.predictor import MultiHorizonPredictor

class SimpleModel:
    def predict(self, x):
        return x

def test_multi_horizon_predictor_init():
    model = SimpleModel()
    mhp = MultiHorizonPredictor(model)
    assert mhp.model == model

def test_predict_all_horizons():
    model = SimpleModel()
    mhp = MultiHorizonPredictor(model)

    # Create some data
    x = np.array([1, 2, 3])

    # Predict for multiple horizons
    predictions = mhp.predict_all_horizons(x, ["1m", "5m"])

    # Check that the predictions are correct
    assert "1m" in predictions
    assert "5m" in predictions
    assert np.array_equal(predictions["1m"], x)
    assert np.array_equal(predictions["5m"], x)
