from dowhy import CausalModel
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.GraphUtils import GraphUtils
from causallearn.graph.Edge import Edge
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.Node import Node

class CausalDiscoveryEngine:
    """
    Discovers cause-effect relationships.

    Methods:
    - Granger causality: Does X predict Y?
    - Transfer entropy: Information flow from X to Y
    - Structural learning: Build causal graph
    - Counterfactual reasoning: What if X changed?
    """

    def discover_causal_graph(self, data: pd.DataFrame):
        """
        Build directed acyclic graph of causality using the PC algorithm.

        Returns: Graph where edges mean "causes"
        Example: {
            'interest_rates': ['stock_prices', 'currency'],
            'stock_prices': ['volatility'],
            ...
        }
        """
        # The PC algorithm requires data to be in a numpy array.
        data_np = data.to_numpy()

        # Run the PC algorithm
        cg = pc(data_np)

        # Get the causal graph
        graph = {}
        nodes = data.columns
        for i in range(len(nodes)):
            graph[nodes[i]] = []

        # Convert the causal graph to the desired format
        for edge in cg.G.get_graph_edges():
            source_node = edge.get_node1()
            sink_node = edge.get_node2()
            source_name = source_node.get_name()
            sink_name = sink_node.get_name()
            source_index = int(source_name.replace("X", "")) - 1
            sink_index = int(sink_name.replace("X", "")) - 1
            source = nodes[source_index]
            sink = nodes[sink_index]
            graph[source].append(sink)

        return graph

    def test_intervention(self, data: pd.DataFrame, causal_graph: dict, variable: str, change: float):
        """
        Simulate: What happens if we change X?
        Uses causal graph for reasoning.
        """

        # Convert the graph to GML format for DoWhy
        gml_graph = "graph [directed 1\n"
        for node in causal_graph:
            gml_graph += f"  node [id \"{node}\" label \"{node}\"]\n"
        for node, edges in causal_graph.items():
            for edge in edges:
                gml_graph += f"  edge [source \"{node}\" target \"{edge}\"]\n"
        gml_graph += "]"

        # Create a CausalModel
        model = CausalModel(
            data=data,
            treatment=variable,
            outcome=data.columns[-1],
            graph=gml_graph
        )

        # Estimate the causal effect
        identified_estimand = model.identify_effect()
        causal_estimate = model.estimate_effect(
            identified_estimand,
            method_name="backdoor.linear_regression",
            test_significance=True
        )

        return causal_estimate
