import torch
import torch.nn as nn
import torch.optim as optim
from copy import deepcopy

class MetaLearner:
    """
    Learns how to learn.

    Optimizes:
    - Which learning rate to use when
    - How much data is needed
    - When to explore vs exploit
    - Which architecture for which regime
    """

    def __init__(self, model, meta_lr=0.001):
        self.model = model
        self.meta_lr = meta_lr
        self.meta_optimizer = optim.Adam(self.model.parameters(), lr=self.meta_lr)

    def optimize_learning_process(self, tasks):
        """
        Learn optimal learning strategy for this task.
        NOTE: This is a simplified implementation using joint training on the support sets,
        not a full MAML implementation. This is a placeholder to allow for end-to-end
        system testing.
        """

        self.meta_optimizer.zero_grad()

        # Accumulate loss over all tasks' support sets
        total_loss = 0.0
        num_tasks = 0

        for task in tasks:
            support_x, support_y = task['support']
            y_pred = self.model(support_x)
            loss = nn.MSELoss()(y_pred, support_y)
            total_loss += loss
            num_tasks += 1

        # A single optimization step on the batch of tasks
        if num_tasks > 0:
            avg_loss = total_loss / num_tasks
            avg_loss.backward()
            self.meta_optimizer.step()
            return avg_loss.item()

        return 0.0
