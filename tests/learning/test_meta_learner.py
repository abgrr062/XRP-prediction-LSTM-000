import pytest
import torch
import torch.nn as nn
from apis.learning.meta_learner import MetaLearner

class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

def test_meta_learner_init():
    model = SimpleModel()
    ml = MetaLearner(model)
    assert ml.model == model

def test_optimize_learning_process():
    model = SimpleModel()
    ml = MetaLearner(model, meta_lr=0.01)

    # Create a set of tasks
    tasks = []
    for _ in range(10):
        tasks.append({
            "support": (torch.randn(10, 1), torch.randn(10, 1)),
            "query": (torch.randn(10, 1), torch.randn(10, 1))
        })

    # Optimize the learning process
    losses = []
    for _ in range(10):
        losses.append(ml.optimize_learning_process(tasks))

    # Check that the meta loss is decreasing
    assert losses[-1] < losses[0]
