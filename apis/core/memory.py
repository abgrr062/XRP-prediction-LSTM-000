import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class AdaptiveMemory:
    """
    Sophisticated memory system.

    Three types:
    1. Episodic: Specific events (like "2020 COVID crash")
    2. Semantic: Abstract concepts (like "volatility clustering")
    3. Procedural: Strategies that work (like "wait during uncertainty")
    """

    def __init__(self):
        self.memory = []

    def store_episode(self, context, action, outcome):
        """Compress and store important experiences."""

        self.memory.append({
            "context": context,
            "action": action,
            "outcome": outcome
        })

    def retrieve_similar(self, current_context, k=5):
        """
        Find most relevant memories for current situation.
        Uses learned embedding space.
        """

        if not self.memory:
            return []

        # Get the contexts of all memories
        contexts = [m["context"] for m in self.memory]

        # Calculate the cosine similarity between the current context and all memories
        similarities = cosine_similarity([current_context], contexts)[0]

        # Get the indices of the most similar memories
        similar_indices = np.argsort(similarities)[::-1]

        # Return the most similar memories
        return [self.memory[i] for i in similar_indices[:k]]

    def consolidate(self):
        """
        Compress memories overnight.
        Keep important patterns, forget noise.
        """
        raise NotImplementedError
