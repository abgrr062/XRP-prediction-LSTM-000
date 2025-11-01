import pytest
import torch
import torch.nn as nn
from apis.learning.uncertainty import UncertaintyQuantifier

class SimpleModelWithDropout(nn.Module):
    def __init__(self):
        super(SimpleModelWithDropout, self).__init__()
        self.linear = nn.Linear(1, 1)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        return self.dropout(self.linear(x))

def test_uncertainty_quantifier_init():
    uq = UncertaintyQuantifier()
    assert uq is not None

def test_predict_with_uncertainty():
    model = SimpleModelWithDropout()
    uq = UncertaintyQuantifier()

    # Create some data
    x = torch.randn(1, 1)

    # Predict with uncertainty
    point_estimate, epistemic_uncertainty, aleatoric_uncertainty = uq.predict_with_uncertainty(model, x)

    # Check that the point estimate is a float
    assert isinstance(point_estimate, float)

    # Check that the epistemic uncertainty is a float
    assert isinstance(epistemic_uncertainty, float)

    # Check that the aleatoric uncertainty is a float
    assert isinstance(aleatoric_uncertainty, float)
