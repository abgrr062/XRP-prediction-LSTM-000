import pytest
import numpy as np
import time
from apis.core.memory import AdaptiveMemory

@pytest.fixture
def am():
    return AdaptiveMemory()

def test_adaptive_memory_init(am):
    assert am.episodic_memory == []
    assert am.semantic_memory == {}
    assert am.procedural_memory == {}

def test_store_and_retrieve_episodes(am):
    # Store some episodes
    am.store_episode("Market is bullish", "buy", "profit", time.time())
    am.store_episode("Market is bearish", "sell", "profit", time.time())
    am.store_episode("Market is sideways", "wait", "neutral", time.time())

    # Retrieve similar episodes
    similar_episodes = am.retrieve_similar_episodes("The market is going up")

    # Check that the most similar episode is the "bullish" one
    assert similar_episodes[0]["context_text"] == "Market is bullish"

def test_semantic_memory(am):
    am.add_semantic_concept("bull market", "A period of rising stock prices.")
    concept = am.get_semantic_concept("bull market")
    assert concept is not None
    assert "definition" in concept
    assert "embedding" in concept

def test_procedural_memory(am):
    strategy = ["step1: analyze", "step2: execute"]
    am.add_procedural_strategy("trading_strategy_A", strategy)
    retrieved_strategy = am.get_procedural_strategy("trading_strategy_A")
    assert retrieved_strategy == strategy
