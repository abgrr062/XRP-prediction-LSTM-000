import pytest
import numpy as np
from apis.intelligence.regime_detector import RegimeDetector

def test_regime_detector_init():
    rd = RegimeDetector()
    assert rd.hmm is not None

def test_detect_current_regime():
    rd = RegimeDetector(n_regimes=2)

    # Create a simple dataset with two distinct regimes
    data = np.array([[1], [1.1], [1.2], [5], [5.1], [5.2]])

    # Detect the current regime
    current_regime, confidence, characteristics = rd.detect_current_regime(data)

    # Check that the current regime is one of the two regimes
    assert current_regime in [0, 1]

    # Check that the confidence is a float
    assert isinstance(confidence, float)

    # Check that the characteristics are a dictionary
    assert isinstance(characteristics, dict)
    assert "mean" in characteristics
    assert "covariance" in characteristics
