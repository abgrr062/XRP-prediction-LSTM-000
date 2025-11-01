from hmmlearn import hmm
import numpy as np

class RegimeDetector:
    """
    Identify distinct market states.

    Regimes: trending, mean-reverting, volatile, quiet, crisis
    Each regime needs different strategy.
    """

    def __init__(self, n_regimes=5):
        self.hmm = hmm.GaussianHMM(n_components=n_regimes, covariance_type="full", n_iter=100)
        self.regime_strategies = {}

    def detect_current_regime(self, recent_data: np.ndarray):
        """
        Classify current market state.
        Returns: regime_id, confidence, characteristics
        """
        # Fit the HMM model
        self.hmm.fit(recent_data)

        # Predict the current regime
        current_regime = self.hmm.predict(recent_data)[-1]

        # Get the confidence of the prediction
        confidence = self.hmm.score(recent_data)

        # Get the characteristics of the regime
        characteristics = {
            "mean": self.hmm.means_[current_regime],
            "covariance": self.hmm.covars_[current_regime]
        }

        return current_regime, confidence, characteristics

    def predict_regime_shift(self, data: np.ndarray):
        """
        Early warning of regime changes.
        Critical for avoiding whiplash.
        """
        # Predict the probability of each regime for the next step
        regime_probabilities = self.hmm.predict_proba(data)

        return regime_probabilities
