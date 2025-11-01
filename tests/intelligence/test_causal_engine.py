import pytest
import pandas as pd
from apis.intelligence.causal_engine import CausalDiscoveryEngine

def test_causal_discovery_engine_init():
    cde = CausalDiscoveryEngine()
    assert cde is not None

def test_discover_causal_graph():
    cde = CausalDiscoveryEngine()

    # Create a simple dataset with a known causal structure
    data = pd.DataFrame({
        "A": [1, 2, 3, 4, 5],
        "B": [2.1, 4.2, 5.8, 8.3, 10.1],
        "C": [1, 2, 1, 2, 1]
    })

    # Discover the causal graph
    causal_graph = cde.discover_causal_graph(data)

    # Check that the causal graph is correct
    # In this case, A causes B, and C is independent
    assert "B" in causal_graph["A"]
    assert "A" not in causal_graph["B"]
    assert not causal_graph["C"]
