import numpy as np

class MetaController:
    """
    The conscious decision maker.

    Responsibilities:
    1. Monitor system performance continuously
    2. Detect when regime changes occur
    3. Decide when to:
       - Collect more data
       - Retrain models
       - Modify architecture
       - Switch strategies
       - Wait for more information
    4. Optimize for long-term learning, not short-term gains
    """

    def __init__(self):
        self.performance_history = []
        self.current_regime = None
        self.exploration_rate = 0.1

    def decide_next_action(self, current_state: dict):
        """
        Metacognitive decision making.
        Returns: action to take ("collect", "train", "predict", "wait", "evolve")
        """

        # Simple rule-based system for now
        if len(self.performance_history) > 10:
            # If performance is degrading, retrain
            if self.performance_history[-1] < self.performance_history[-2]:
                return "train"

        # If there is no model, train
        if not current_state.get("model"):
            return "train"

        # If there is a model, predict
        return "predict"

    def should_explore(self):
        """
        Balance exploration vs exploitation.
        More exploration when uncertain, less when confident.
        """

        # Simple exploration strategy
        if np.random.rand() < self.exploration_rate:
            return True
        else:
            return False
