import pytest
from apis.core.brain import MetaController

def test_meta_controller_init():
    mc = MetaController()
    assert mc.exploration_rate == 0.1
    assert mc.current_regime is None
    assert mc.performance_history == []

def test_decide_next_action():
    mc = MetaController()

    # Test initial state
    action = mc.decide_next_action({})
    assert action == "train"

    # Test with model
    action = mc.decide_next_action({"model": True})
    assert action == "predict"

    # Test with degrading performance
    mc.performance_history = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 9]
    action = mc.decide_next_action({"model": True})
    assert action == "train"

def test_should_explore():
    mc = MetaController()
    mc.exploration_rate = 0.5

    # This is probabilistic, so we can't test it deterministically
    # We can, however, check that it returns a boolean
    assert isinstance(mc.should_explore(), bool)
