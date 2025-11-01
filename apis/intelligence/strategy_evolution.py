import numpy as np

class StrategyEvolution:
    """
    Evolves trading strategies through genetic algorithms.

    Strategies compete. Winners reproduce. Losers die.
    Darwinian selection for optimal behavior.
    """

    def __init__(self, population_size=100, chromosome_length=10, mutation_rate=0.01):
        self.population_size = population_size
        self.chromosome_length = chromosome_length
        self.mutation_rate = mutation_rate
        self.population = self._initialize_population()

    def _initialize_population(self):
        return np.random.rand(self.population_size, self.chromosome_length)

    def evolve_generation(self, fitness_scores):
        """
        1. Select best strategies
        2. Mutate and crossover
        3. Create new generation
        4. Test and iterate
        """

        # Selection
        selected_indices = self._selection(fitness_scores)
        selected_population = self.population[selected_indices]

        # Crossover
        new_population = self._crossover(selected_population)

        # Mutation
        mutated_population = self._mutate(new_population)

        self.population = mutated_population

        return self.population

    def _selection(self, fitness_scores):
        # Rank-based selection
        sorted_indices = np.argsort(fitness_scores)[::-1]
        return sorted_indices[:self.population_size]

    def _crossover(self, selected_population):
        new_population = np.zeros_like(self.population)
        for i in range(self.population_size):
            parent1 = selected_population[np.random.randint(0, len(selected_population))]
            parent2 = selected_population[np.random.randint(0, len(selected_population))]
            crossover_point = np.random.randint(1, self.chromosome_length)
            new_population[i, :crossover_point] = parent1[:crossover_point]
            new_population[i, crossover_point:] = parent2[crossover_point:]
        return new_population

    def _mutate(self, population):
        for i in range(self.population_size):
            for j in range(self.chromosome_length):
                if np.random.rand() < self.mutation_rate:
                    population[i, j] = np.random.rand()
        return population
