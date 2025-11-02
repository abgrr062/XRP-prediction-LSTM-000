import torch
import numpy as np

class UncertaintyQuantifier:
    """
    Bayesian deep learning for true uncertainty using Monte Carlo Dropout.

    This class provides methods to estimate model uncertainty and to calibrate
    the confidence intervals of the predictions.
    """

    def __init__(self, model):
        self.model = model

    def predict_with_uncertainty(self, x, n_samples=100):
        """
        Performs predictions with uncertainty estimation using MC Dropout.

        Returns:
        - Point estimate (mean of predictions)
        - Epistemic uncertainty (variance of predictions)
        - Aleatoric uncertainty (placeholder, requires distributional output from model)
        """
        # Enable dropout during inference
        self.model.train()

        with torch.no_grad():
            predictions = [self.model(x).numpy() for _ in range(n_samples)]

        predictions = np.array(predictions)

        # Point estimate is the mean of the stochastic forward passes
        point_estimate = np.mean(predictions, axis=0)

        # Epistemic uncertainty is the variance of the predictions
        epistemic_uncertainty = np.var(predictions, axis=0)

        # Aleatoric uncertainty would require the model to output a distribution's parameters.
        # This is a placeholder as it's model-dependent.
        aleatoric_uncertainty = np.array([0.0])

        return point_estimate.item(), epistemic_uncertainty.item(), aleatoric_uncertainty.item()

    def calibrate_confidence(self, calibration_data, alpha=0.1):
        """
        Calibrates confidence intervals using a calibration dataset.
        This method is based on conformal prediction.

        Returns:
        - A calibration score 'q_hat' that can be used to adjust prediction intervals.
        """
        if not calibration_data:
            raise ValueError("Calibration data cannot be empty.")

        # Get nonconformity scores for the calibration data
        nonconformity_scores = []
        for x_cal, y_cal in calibration_data:
            # For simplicity, we use the absolute error as the nonconformity score.
            # In a real scenario, this could be more sophisticated.
            with torch.no_grad():
                y_pred = self.model(x_cal).numpy()
            score = np.abs(y_cal - y_pred)
            nonconformity_scores.append(score)

        nonconformity_scores = np.array(nonconformity_scores)

        # Calculate the q-hat value, which is the (1 - alpha) quantile of the scores
        q_level = np.ceil((1 - alpha) * (len(nonconformity_scores) + 1)) / len(nonconformity_scores)
        q_hat = np.quantile(nonconformity_scores, q_level)

        return q_hat

    def get_calibrated_interval(self, x, q_hat, n_samples=100):
        """
        Get a calibrated prediction interval for a new data point.
        """
        point_estimate, _, _ = self.predict_with_uncertainty(x, n_samples)

        # The calibrated interval is the point estimate +/- the calibration score
        interval = (point_estimate - q_hat, point_estimate + q_hat)

        return interval
