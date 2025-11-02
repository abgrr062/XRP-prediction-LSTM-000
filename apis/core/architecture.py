import torch
import torch.nn as nn
import torch.optim as optim
import json

class AdaptiveNeuralArchitecture(nn.Module):
    """
    Self-modifying neural network based on DARTS.
    The architecture itself is learnable through gradient descent.
    """

    def __init__(self, n_inputs, n_outputs, n_nodes=4):
        super(AdaptiveNeuralArchitecture, self).__init__()

        self.n_nodes = n_nodes
        # Define a set of candidate operations
        self.operations = nn.ModuleList([
            nn.Sequential(nn.Linear(n_inputs, 16), nn.ReLU()),
            nn.Sequential(nn.Linear(n_inputs, 16), nn.Sigmoid()),
            nn.Sequential(nn.Linear(n_inputs, 16), nn.Tanh()),
            nn.Identity(), # A no-op
        ])

        # Architecture parameters (alphas) for each node's connection to operations
        self.alphas = nn.Parameter(torch.randn(n_nodes, len(self.operations)))
        # The output layer will now take a combination of 16-feature tensors and n_input-feature tensors
        self.output_layer = nn.Linear(16 * n_nodes, n_outputs)
        self.projection_layer = nn.Linear(n_inputs, 16)

        self.architectures = {} # To store named architectures

    def forward(self, x, architecture_name=None):
        """
        Forward pass using a specified architecture or the current learned one.
        """
        if architecture_name:
            alphas = self.architectures.get(architecture_name)
            if alphas is None:
                raise ValueError(f"Architecture '{architecture_name}' not found.")
        else:
            alphas = self.alphas

        # Get the weights for each operation
        weights = nn.functional.softmax(alphas, dim=-1)

        # Apply the operations for each node and combine them
        node_outputs = []
        for i in range(self.n_nodes):
            result = 0
            for j, op in enumerate(self.operations):
                # Apply the operation
                if isinstance(op, nn.Identity):
                    processed_output = self.projection_layer(op(x))
                else:
                    processed_output = op(x)
                result += weights[i, j] * processed_output
            node_outputs.append(result)

        # Concatenate the outputs from all nodes
        combined_output = torch.cat(node_outputs, dim=1)

        # Output layer
        x = self.output_layer(combined_output)
        return x

    def evolve_architecture(self, data, target, n_epochs=10):
        """
        Learn the optimal architecture parameters (alphas) for the given data.
        """
        # We only want to optimize the architecture parameters (alphas)
        optimizer = optim.Adam([self.alphas], lr=0.01)
        loss_fn = nn.MSELoss()

        for epoch in range(n_epochs):
            # Forward pass
            y_pred = self(data) # Use the current evolving alphas
            loss = loss_fn(y_pred, target)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Architecture evolution complete. Final loss: {loss.item()}")
        return self.alphas.data.tolist()

    def save_architecture(self, name):
        """
        Save the current learned architecture weights (alphas).
        """
        if name in self.architectures:
            print(f"Warning: Overwriting existing architecture '{name}'.")
        self.architectures[name] = self.alphas.data.clone()
        print(f"Architecture '{name}' saved.")

    def load_architecture(self, name):
        """
        Load a saved architecture into the active parameters.
        """
        alphas = self.architectures.get(name)
        if alphas is None:
            raise ValueError(f"Architecture '{name}' not found.")
        self.alphas.data = alphas.clone()
        print(f"Architecture '{name}' loaded.")

    def save_architectures_to_file(self, filepath):
        """
        Save all stored architectures to a file.
        """
        # Convert tensors to lists for JSON serialization
        serializable_architectures = {
            name: tensor.tolist() for name, tensor in self.architectures.items()
        }
        with open(filepath, 'w') as f:
            json.dump(serializable_architectures, f)
        print(f"Architectures saved to {filepath}")

    def load_architectures_from_file(self, filepath):
        """
        Load architectures from a file.
        """
        with open(filepath, 'r') as f:
            serializable_architectures = json.load(f)

        self.architectures = {
            name: torch.tensor(matrix) for name, matrix in serializable_architectures.items()
        }
        print(f"Architectures loaded from {filepath}")
