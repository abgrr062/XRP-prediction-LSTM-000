import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

from apis.core.brain import MetaController
from apis.core.architecture import AdaptiveNeuralArchitecture
from apis.data.streams import get_ripple_data
from apis.data.synthesis import add_technical_indicators

class APIS:
    """
    The complete system orchestrator, with the intelligent brain reactivated.
    """

    def __init__(self, start_date='2020-01-01', lr=0.005, train_epochs=50, evolve_epochs=10):
        # Initialize the core components
        actions = ["predict", "learn", "evolve"]
        self.brain = MetaController(actions=actions)

        # Data fetching and processing
        raw_data = get_ripple_data(start_date)
        processed_data = add_technical_indicators(raw_data)

        # Prepare data for the model
        self.features = processed_data.drop(columns=['Close'])
        self.target = processed_data[['Close']]
        self.scaler = MinMaxScaler()
        self.features_scaled = self.scaler.fit_transform(self.features)

        # Initialize architecture after knowing the number of features
        self.architecture = AdaptiveNeuralArchitecture(n_inputs=self.features_scaled.shape[1], n_outputs=1)
        self.optimizer = optim.Adam(self.architecture.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        # System state
        self.last_performance = 1.0 # Initial high MSE
        self.train_epochs = train_epochs
        self.evolve_epochs = evolve_epochs

    def get_state(self, fold_iteration, total_iterations):
        """A more granular state representation."""
        # Performance component
        if self.last_performance < 0.01:
            perf_state = "excellent"
        elif self.last_performance < 0.05:
            perf_state = "good"
        else:
            perf_state = "poor"

        # Progress component
        progress = fold_iteration / total_iterations
        if progress < 0.33:
            progress_state = "early"
        elif progress < 0.66:
            progress_state = "mid"
        else:
            progress_state = "late"

        return f"performance_{perf_state}_progress_{progress_state}"

    def run_simulation(self, n_splits=5, n_actions_per_fold=20):
        """
        Main operational loop with the intelligent brain.
        """
        print("APIS System Initializing for Intelligent Time-Series Simulation...")

        tscv = TimeSeriesSplit(n_splits=n_splits)

        for fold, (train_index, test_index) in enumerate(tscv.split(self.features_scaled)):
            print(f"\n--- Fold {fold+1}/{n_splits} ---")

            X_train, X_test = self.features_scaled[train_index], self.features_scaled[test_index]
            y_train, y_test = self.target.iloc[train_index].values, self.target.iloc[test_index].values

            X_train_t = torch.tensor(X_train, dtype=torch.float32)
            y_train_t = torch.tensor(y_train, dtype=torch.float32)
            X_test_t = torch.tensor(X_test, dtype=torch.float32)
            y_test_t = torch.tensor(y_test, dtype=torch.float32)

            previous_performance = self.last_performance

            for i in range(n_actions_per_fold):
                state = self.get_state(i, n_actions_per_fold)
                action = self.brain.choose_action(state)

                if action == "predict":
                    self.architecture.eval()
                    with torch.no_grad():
                        y_pred = self.architecture(X_test_t)
                        loss = self.loss_fn(y_pred, y_test_t)
                    self.last_performance = loss.item()
                    reward = (previous_performance - self.last_performance) * 20
                    print(f"  -> Action: Predict | Test MSE: {self.last_performance:.6f}")
                    previous_performance = self.last_performance

                elif action == "learn":
                    self.architecture.train()
                    for _ in range(self.train_epochs):
                        self.optimizer.zero_grad()
                        y_pred = self.architecture(X_train_t)
                        loss = self.loss_fn(y_pred, y_train_t)
                        loss.backward()
                        self.optimizer.step()
                    reward = 0.5
                    print("  -> Action: Learn")

                elif action == "evolve":
                    self.architecture.evolve_architecture(X_train_t, y_train_t, n_epochs=self.evolve_epochs)
                    reward = 0.7
                    print("  -> Action: Evolve")

                next_state = self.get_state(i + 1, n_actions_per_fold)
                self.brain.learn(state, action, reward, next_state)

if __name__ == "__main__":
    apis = APIS()
    apis.run_simulation()
