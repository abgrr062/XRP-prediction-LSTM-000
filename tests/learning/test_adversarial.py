import pytest
import torch
import torch.nn as nn
from apis.learning.adversarial import AdversarialTester

class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

def test_adversarial_tester_init():
    at = AdversarialTester()
    assert at is not None

def test_generate_adversarial_scenarios():
    model = SimpleModel()
    at = AdversarialTester()

    # Create some data
    x = torch.randn(1, 1)
    y = torch.randn(1, 1)

    # Generate an adversarial scenario
    x_adv = at.generate_adversarial_scenarios(model, x, y)

    # Check that the adversarial example is not the same as the original example
    assert not torch.equal(x, x_adv)
