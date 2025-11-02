import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

class AdaptiveMemory:
    """
    A sophisticated, multi-layered memory system.
    - Episodic: Stores specific, timestamped events.
    - Semantic: Stores abstract concepts and knowledge.
    - Procedural: Stores learned strategies and actions.
    """

    def __init__(self, embedding_model='all-MiniLM-L6-v2'):
        # Using a sentence transformer for creating context embeddings
        self.embedding_model = SentenceTransformer(embedding_model)
        self.episodic_memory = [] # For storing events
        self.semantic_memory = {} # For storing concepts
        self.procedural_memory = {} # For storing strategies

    def _get_embedding(self, text):
        """Generate a vector embedding for a given text."""
        return self.embedding_model.encode(text, convert_to_tensor=False)

    def store_episode(self, context_text, action, outcome, timestamp):
        """
        Store a new episode in the episodic memory.
        Context is converted into a dense vector embedding.
        """
        context_embedding = self._get_embedding(context_text)
        self.episodic_memory.append({
            "timestamp": timestamp,
            "context_text": context_text,
            "context_embedding": context_embedding,
            "action": action,
            "outcome": outcome
        })

    def retrieve_similar_episodes(self, current_context_text, k=5):
        """
        Retrieve the k most similar episodes from memory based on context.
        """
        if not self.episodic_memory:
            return []

        current_embedding = self._get_embedding(current_context_text)

        # Get embeddings of all stored episodes
        stored_embeddings = np.array([m["context_embedding"] for m in self.episodic_memory])

        # Calculate cosine similarity
        similarities = cosine_similarity([current_embedding], stored_embeddings)[0]

        # Get the indices of the top k most similar episodes
        top_k_indices = np.argsort(similarities)[-k:][::-1]

        # Return the most similar episodes
        return [self.episodic_memory[i] for i in top_k_indices]

    def add_semantic_concept(self, concept_name, definition):
        """
        Add a new concept to the semantic memory.
        """
        self.semantic_memory[concept_name] = {
            "definition": definition,
            "embedding": self._get_embedding(definition)
        }

    def get_semantic_concept(self, concept_name):
        """
        Retrieve a concept from semantic memory.
        """
        return self.semantic_memory.get(concept_name)

    def add_procedural_strategy(self, strategy_name, steps):
        """
        Add a new strategy to the procedural memory.
        """
        self.procedural_memory[strategy_name] = steps

    def get_procedural_strategy(self, strategy_name):
        """
        Retrieve a strategy from procedural memory.
        """
        return self.procedural_memory.get(strategy_name)

    def consolidate(self):
        """
        A placeholder for a future memory consolidation process.
        This could involve summarizing old episodes, identifying patterns,
        and transferring knowledge from episodic to semantic/procedural memory.
        """
        print("Consolidating memory...")
        # In a real implementation, this would be a complex process.
        # For now, we'll just leave it as a placeholder.
        pass
