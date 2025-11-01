import pytest
import pandas as pd
from apis.data.synthesis import IntelligentDataSynthesis

def test_intelligent_data_synthesis_init():
    ids = IntelligentDataSynthesis()
    assert ids is not None

def test_analyze_data_semantics():
    ids = IntelligentDataSynthesis()

    # Create a simple dataframe
    data = pd.DataFrame({
        "A": [1, 2, 3, 4, 5],
        "B": [2.1, 4.2, 5.8, 8.3, 10.1],
        "C": [1, 2, 1, 2, 1]
    })

    # Analyze the data semantics
    semantics = ids.analyze_data_semantics(data)

    # Check that the semantics are correct
    assert "data_types" in semantics
    assert "summary_stats" in semantics
    assert "correlations" in semantics

def test_discover_features():
    ids = IntelligentDataSynthesis()

    # Create a simple dataframe
    data = pd.DataFrame({
        "A": [1, 2, 3, 4, 5],
        "B": [2.1, 4.2, 5.8, 8.3, 10.1]
    })

    # Discover new features
    new_data = ids.discover_features(data, "B")

    # Check that the new data has more columns than the original data
    assert new_data.shape[1] > data.shape[1]
