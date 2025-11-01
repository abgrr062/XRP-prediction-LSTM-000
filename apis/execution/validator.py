import numpy as np

def validate_predictions(predictions: dict, actuals: dict):
    """
    Validates the predictions.
    """

    errors = {}
    for horizon, prediction in predictions.items():
        error = np.mean((prediction - actuals[horizon])**2)
        errors[horizon] = error

    return errors
