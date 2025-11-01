import pytest
import numpy as np
from apis.execution.validator import validate_predictions

def test_validate_predictions():
    # Create some predictions and actuals
    predictions = {
        "1m": np.array([1, 2, 3]),
        "5m": np.array([1, 2, 3])
    }
    actuals = {
        "1m": np.array([1, 2, 4]),
        "5m": np.array([1, 2, 5])
    }

    # Validate the predictions
    errors = validate_predictions(predictions, actuals)

    # Check that the errors are correct
    assert "1m" in errors
    assert "5m" in errors
    assert np.isclose(errors["1m"], 1/3)
    assert np.isclose(errors["5m"], 4/3)
