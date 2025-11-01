import pytest
import numpy as np
from apis.core.memory import AdaptiveMemory

def test_adaptive_memory_init():
    am = AdaptiveMemory()
    assert am.memory == []

def test_store_and_retrieve():
    am = AdaptiveMemory()

    # Store some memories
    am.store_episode(np.array([1, 2, 3]), "action1", "outcome1")
    am.store_episode(np.array([4, 5, 6]), "action2", "outcome2")
    am.store_episode(np.array([1, 2, 4]), "action3", "outcome3")

    # Retrieve similar memories
    similar_memories = am.retrieve_similar(np.array([1, 2, 3]))

    # Check that the most similar memory is the first one
    assert similar_memories[0]["action"] == "action1"

    # Check that the second most similar memory is the third one
    assert similar_memories[1]["action"] == "action3"

    # Check that the least similar memory is the second one
    assert similar_memories[2]["action"] == "action2"
