import pytest
import torch
import json
from apis.core.architecture import AdaptiveNeuralArchitecture

def test_adaptive_neural_architecture_init():
    ana = AdaptiveNeuralArchitecture(n_inputs=10, n_outputs=1)
    assert ana.n_nodes == 4
    assert len(ana.operations) == 4 # Now 4 operations including Identity
    assert ana.alphas.shape == (4, 4)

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

def test_save_and_load_architecture():
    ana = AdaptiveNeuralArchitecture(n_inputs=10, n_outputs=1)
    ana.save_architecture("test_arch")
    assert "test_arch" in ana.architectures

    original_alphas = ana.alphas.clone().detach()
    # Change the alphas
    ana.alphas.data.fill_(0.5)
    assert not torch.equal(original_alphas, ana.alphas.data)

    ana.load_architecture("test_arch")
    assert torch.equal(original_alphas, ana.alphas.data)

def test_save_and_load_architectures_to_file(tmp_path):
    ana = AdaptiveNeuralArchitecture(n_inputs=10, n_outputs=1)
    ana.save_architecture("arch1")
    ana.save_architecture("arch2")

    filepath = tmp_path / "architectures.json"
    ana.save_architectures_to_file(filepath)

    new_ana = AdaptiveNeuralArchitecture(n_inputs=10, n_outputs=1)
    new_ana.load_architectures_from_file(filepath)

    assert "arch1" in new_ana.architectures
    assert "arch2" in new_ana.architectures
    assert torch.equal(ana.architectures["arch1"], new_ana.architectures["arch1"])
