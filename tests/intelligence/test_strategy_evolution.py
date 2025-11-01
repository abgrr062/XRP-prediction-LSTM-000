import pytest
import numpy as np
from apis.intelligence.strategy_evolution import StrategyEvolution

def test_strategy_evolution_init():
    se = StrategyEvolution()
    assert se.population.shape == (100, 10)

def test_evolve_generation():
    se = StrategyEvolution()

    # Create some fitness scores
    fitness_scores = np.random.rand(100)

    # Evolve the population
    new_population = se.evolve_generation(fitness_scores)

    # Check that the new population has the same shape as the old population
    assert new_population.shape == (100, 10)

    # Check that the new population is not the same as the old population
    old_population = se.population.copy()
    se.evolve_generation(fitness_scores)
    assert not np.array_equal(old_population, se.population)
