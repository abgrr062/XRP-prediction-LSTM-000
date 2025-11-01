import pytest
import torch
from apis.core.architecture import AdaptiveNeuralArchitecture

def test_adaptive_neural_architecture_init():
    ana = AdaptiveNeuralArchitecture(n_inputs=10, n_outputs=1)
    assert ana.n_nodes == 4
    assert len(ana.operations) == 3
    assert ana.alphas.shape == (4, 3)

def test_adaptive_neural_architecture_forward():
    ana = AdaptiveNeuralArchitecture(n_inputs=10, n_outputs=1)
    x = torch.randn(1, 10)
    y = ana(x)
    assert y.shape == (1, 1)

def test_adaptive_neural_architecture_evolve():
    ana = AdaptiveNeuralArchitecture(n_inputs=10, n_outputs=1)
    data = torch.randn(10, 10)
    target = torch.randn(10, 1)
    alphas_before = ana.alphas.clone().detach()
    ana.evolve_architecture(data, target)
    alphas_after = ana.alphas.clone().detach()
    assert not torch.equal(alphas_before, alphas_after)
