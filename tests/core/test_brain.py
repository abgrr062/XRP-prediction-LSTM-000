import pytest
import pandas as pd
from apis.core.brain import MetaController

@pytest.fixture
def actions():
    return ["predict", "learn", "evolve", "wait"]

@pytest.fixture
def mc(actions):
    return MetaController(actions=actions)

def test_meta_controller_init(mc, actions):
    assert mc.actions == actions
    assert isinstance(mc.q_table, pd.DataFrame)
    assert list(mc.q_table.columns) == actions

def test_check_state_exist(mc):
    mc.check_state_exist("new_state")
    assert "new_state" in mc.q_table.index

def test_choose_action_greedy(mc):
    mc.check_state_exist("state1")
    mc.q_table.loc["state1", "predict"] = 10
    mc.epsilon = 1.0 # Force greedy action
    action = mc.choose_action("state1")
    assert action == "predict"

def test_choose_action_random(mc):
    mc.check_state_exist("state1")
    mc.epsilon = 0.0 # Force random action
    action = mc.choose_action("state1")
    assert action in mc.actions

def test_learn(mc):
    s = "state1"
    a = "learn"
    r = 1
    s_ = "state2"

    mc.check_state_exist(s)
    mc.learn(s, a, r, s_)
    assert mc.q_table.loc[s, a] != 0
