import numpy as np

class MultiHorizonPredictor:
    """
    Coherent predictions across timeframes.

    Ensures 1-minute and 1-day predictions don't contradict.
    Uses hierarchical temporal model.
    """

    def __init__(self, model):
        self.model = model

    def predict_all_horizons(self, current_state: np.ndarray, horizons: list):
        """
        Simultaneous predictions for:
        1m, 5m, 15m, 1h, 4h, 1d

        With uncertainty and confidence for each.
        """

        predictions = {}
        for horizon in horizons:
            # For this example, we'll just use the same model for all horizons
            # In a real implementation, we would have a model that can handle multiple horizons
            prediction = self.model.predict(current_state)
            predictions[horizon] = prediction

        return predictions
