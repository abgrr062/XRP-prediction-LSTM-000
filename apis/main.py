import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from apis.core.brain import MetaController
from apis.core.architecture import AdaptiveNeuralArchitecture
from apis.core.memory import AdaptiveMemory
from apis.intelligence.causal_engine import CausalDiscoveryEngine
from apis.intelligence.regime_detector import RegimeDetector

class APIS:
    """
    The complete system orchestrator for a stable simulation environment.
    """

    def __init__(self, n_features=10, n_samples=1000):
        # Define the possible actions
        actions = ["predict", "learn", "evolve"]

        self.brain = MetaController(actions=actions)
        self.architecture = AdaptiveNeuralArchitecture(n_inputs=n_features, n_outputs=1)
        self.optimizer = optim.Adam(self.architecture.parameters(), lr=0.01)
        self.loss_fn = nn.MSELoss()

        # System state
        self.causal_graph = None
        self.last_performance = 1.0 # Using Mean Squared Error, so higher is worse
        self.X_train, self.y_train, self.X_test, self.y_test = self._generate_synthetic_data(n_samples, n_features)

    def _generate_synthetic_data(self, n_samples, n_features):
        """Generates a simple, deterministic dataset for reproducibility."""
        np.random.seed(42)
        X = torch.randn(n_samples, n_features)

        # A simple linear relationship with some noise
        true_weights = torch.tensor([i*0.5 for i in range(n_features)], dtype=torch.float32).unsqueeze(1)
        y = X @ true_weights + torch.randn(n_samples, 1) * 0.1

        # Split data into training and testing sets
        return X[:800], y[:800], X[800:], y[800:]

    def get_state(self):
        """A more granular state representation."""
        # Performance component
        if self.last_performance < 0.1:
            perf_state = "excellent"
        elif self.last_performance < 0.5:
            perf_state = "good"
        else:
            perf_state = "poor"

        # Architecture complexity component (a simple proxy)
        # We'll use the norm of the alpha parameters as a measure of complexity
        complexity = torch.norm(self.architecture.alphas).item()
        if complexity < 10:
            arch_state = "simple"
        else:
            arch_state = "complex"

        return f"performance_{perf_state}_arch_{arch_state}"

    def make_predictions(self):
        """Make predictions on the test set and evaluate performance."""
        print("Action: Making predictions...")
        self.architecture.eval() # Set model to evaluation mode
        with torch.no_grad():
            y_pred = self.architecture(self.X_test)
            loss = self.loss_fn(y_pred, self.y_test)
        self.last_performance = loss.item()
        print(f"  -> Test MSE: {self.last_performance:.4f}")

    def adaptive_learning(self):
        """Train the model on the training data."""
        print("Action: Adaptive learning...")
        self.architecture.train() # Set model to training mode
        for _ in range(10): # Simplified training loop
            self.optimizer.zero_grad()
            y_pred = self.architecture(self.X_train)
            loss = self.loss_fn(y_pred, self.y_train)
            loss.backward()
            self.optimizer.step()
        print("  -> Model has been trained.")

    def evolve_architecture(self):
        """Evolve the model's architecture."""
        print("Action: Evolving architecture...")
        self.architecture.evolve_architecture(self.X_train, self.y_train)
        print("  -> Architecture evolution complete.")

    def run(self, n_iterations=100):
        """Main operational loop."""
        print("APIS System Initializing...")
        state = self.get_state()
        previous_performance = self.last_performance

        for i in range(n_iterations):
            print(f"\n--- Iteration {i+1}/{n_iterations} ---")

            action = self.brain.choose_action(state)

            if action == "predict":
                self.make_predictions()
                # Reward is based on the performance improvement
                reward = (previous_performance - self.last_performance) * 10
                previous_performance = self.last_performance
            elif action == "learn":
                self.adaptive_learning()
                # Make a prediction to see the effect of learning
                self.make_predictions()
                reward = (previous_performance - self.last_performance) * 10
                previous_performance = self.last_performance
            elif action == "evolve":
                self.evolve_architecture()
                # Make a prediction to see the effect of evolution
                self.make_predictions()
                reward = (previous_performance - self.last_performance) * 10
                previous_performance = self.last_performance

            next_state = self.get_state()
            self.brain.learn(state, action, reward, next_state)
            state = next_state

            print(f"Finished action '{action}'. State: '{state}'. Reward: {reward:.2f}")

if __name__ == "__main__":
    apis = APIS()
    apis.run()
