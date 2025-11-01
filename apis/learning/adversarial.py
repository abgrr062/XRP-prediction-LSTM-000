import torch

class AdversarialTester:
    """
    Red team the system continuously.

    Generates worst-case scenarios to test robustness.
    Makes system antifragile.
    """

    def generate_adversarial_scenarios(self, model, x, y, epsilon=0.1):
        """
        Create challenging test cases using FGSM.
        """

        x_adv = x.clone().detach().requires_grad_(True)

        # Forward pass
        y_pred = model(x_adv)
        loss = torch.nn.MSELoss()(y_pred, y)

        # Backward pass
        loss.backward()

        # Get the gradient of the loss with respect to the input
        grad = x_adv.grad.data

        # Create the adversarial example
        x_adv = x_adv + epsilon * grad.sign()

        return x_adv

    def stress_test(self, model, scenarios):
        """
        How does model perform under stress?
        Identify fragile predictions.
        """

        original_predictions = model(scenarios['original'])
        adversarial_predictions = model(scenarios['adversarial'])

        return original_predictions, adversarial_predictions
