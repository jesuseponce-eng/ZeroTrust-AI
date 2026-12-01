import networkx as nx
from typing import Optional


# ==========================================================
# 1 Network Graph Analyzer
# ==========================================================

class NetworkGraphAnalyzer:

    def __init__(self, graph: nx.DiGraph):

        if not isinstance(graph, nx.DiGraph):
            raise TypeError(
                "Se necesita un grafo dirigido de NetworkX."
            )

        self.graph = graph

    # ======================================================
    # 2 Build Network-Only Graph
    # ======================================================

    def get_network_graph(
        self,
        authorized_only: bool = False,
        blocked_edges: Optional[set] = None
    ) -> nx.DiGraph:

        network_graph = nx.DiGraph()

        blocked_edges = blocked_edges or set()

        # Include only network assets and connections.
        for node_id, attributes in self.graph.nodes(data=True):

            if attributes.get("node_type") in (
                "device",
                "server",
                "service",
                "database"
            ):

                network_graph.add_node(
                    node_id,
                    **attributes
                )

        # Include only actual network connections.
        for source, target, attributes in self.graph.edges(data=True):

            if attributes.get("relation") != "network_connection":
                continue

            if not attributes.get("reachable", False):
                continue

            if authorized_only and not attributes.get(
                "authorized",
                False
            ):
                continue

            if (source, target) in blocked_edges:
                continue

            network_graph.add_edge(
                source,
                target,
                **attributes
            )

        return network_graph

    # ======================================================
    # 3 Find Potential and Authorized Paths
    # ======================================================

    def analyze_paths(
        self,
        source: str,
        target: str,
        max_paths: int = 10,
        blocked_pairs: Optional[set] = None,
        blocked_edges: Optional[set] = None
    ) -> dict:

        if source not in self.graph:
            raise ValueError(
                f"El nodo de origen no existe: {source}"
            )

        if target not in self.graph:
            raise ValueError(
                f"El nodo de destino no existe: {target}"
            )

        if max_paths < 1:
            raise ValueError(
                "max_paths debe ser mayor que cero."
            )

        blocked_pairs = blocked_pairs or set()
        blocked_edges = blocked_edges or set()

        potential_graph = self.get_network_graph(
            authorized_only=False,
            blocked_edges=blocked_edges
        )

        authorized_graph = self.get_network_graph(
            authorized_only=True,
            blocked_edges=blocked_edges
        )

        # Check whether the complete source-target access
        # has been restricted by a simulated response.
        pair_is_blocked = (source, target) in blocked_pairs

        potential_reachable = nx.has_path(
            potential_graph,
            source,
            target
        )

        authorized_reachable = nx.has_path(
            authorized_graph,
            source,
            target
        )

        potential_paths = []
        authorized_paths = []

        if potential_reachable:

            potential_paths = list(
                nx.all_simple_paths(
                    potential_graph,
                    source,
                    target,
                    cutoff=5
                )
            )[:max_paths]

        if authorized_reachable:

            authorized_paths = list(
                nx.all_simple_paths(
                    authorized_graph,
                    source,
                    target,
                    cutoff=5
                )
            )[:max_paths]

        shortest_path = None

        if potential_reachable:

            shortest_path = nx.shortest_path(
                potential_graph,
                source,
                target
            )

        return {
            "source": source,
            "target": target,

            "potential_reachable": potential_reachable,

            "authorized_reachable": authorized_reachable,

            "potential_paths": potential_paths,

            "authorized_paths": authorized_paths,

            "shortest_potential_path": shortest_path,

            "simulated_restriction_active": pair_is_blocked,

            "effective_access_reachable": (
                potential_reachable and not pair_is_blocked
            )
        }

    # ======================================================
    # 4 Calculate Betweenness Centrality
    # ======================================================

    def calculate_betweenness(
        self,
        authorized_only: bool = False
    ) -> dict:

        network_graph = self.get_network_graph(
            authorized_only=authorized_only
        )

        centrality = nx.betweenness_centrality(
            network_graph,
            normalized=True
        )

        return dict(
            sorted(
                centrality.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

    # ======================================================
    # 5 Calculate Degree Centrality
    # ======================================================

    def calculate_degree_centrality(
        self,
        authorized_only: bool = False
    ) -> dict:

        network_graph = self.get_network_graph(
            authorized_only=authorized_only
        )

        centrality = nx.degree_centrality(
            network_graph
        )

        return dict(
            sorted(
                centrality.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

    # ======================================================
    # 6 Get Critical Assets
    # ======================================================

    def get_critical_assets(self) -> list:

        critical_assets = []

        for node_id, attributes in self.graph.nodes(data=True):

            if attributes.get("criticality") == "critical":

                critical_assets.append(node_id)

        return critical_assets

    # ======================================================
    # 7 Get Network Analysis Summary
    # ======================================================

    def get_summary(self) -> dict:

        potential_graph = self.get_network_graph(
            authorized_only=False
        )

        authorized_graph = self.get_network_graph(
            authorized_only=True
        )

        return {
            "network_nodes": potential_graph.number_of_nodes(),
            "potential_connections": potential_graph.number_of_edges(),
            "authorized_connections": authorized_graph.number_of_edges(),
            "unauthorized_connections": (
                potential_graph.number_of_edges()
                - authorized_graph.number_of_edges()
            ),
            "critical_assets": self.get_critical_assets()
        }


# ==========================================================
# 8 Main Execution
# ==========================================================

if __name__ == "__main__":

    from src.graph.construction import AcademicNetworkGraph

    network_builder = AcademicNetworkGraph()

    graph = network_builder.build()

    analyzer = NetworkGraphAnalyzer(graph)

    summary = analyzer.get_summary()

    print("\n=== ANALISIS DE LA RED ACADEMICA ===")

    print("\nNodos de red:", summary["network_nodes"])
    print(
        "Conexiones potenciales:",
        summary["potential_connections"]
    )
    print(
        "Conexiones autorizadas:",
        summary["authorized_connections"]
    )
    print(
        "Conexiones no autorizadas:",
        summary["unauthorized_connections"]
    )

    # ------------------------------------------------------
    # Analyze Student Access to DB-01
    # ------------------------------------------------------

    source = "PC-EST-01"
    target = "DB-01"

    result = analyzer.analyze_paths(
        source,
        target
    )

    print("\n=== ANALISIS DE ACCESO A DB-01 ===")

    print("Origen:", source)
    print("Destino:", target)

    print(
        "Alcanzabilidad potencial:",
        result["potential_reachable"]
    )

    print(
        "Alcanzabilidad autorizada:",
        result["authorized_reachable"]
    )

    print("\nRutas potenciales:")

    for path in result["potential_paths"]:
        print(" -> ".join(path))

    print("\nRutas autorizadas:")

    if result["authorized_paths"]:

        for path in result["authorized_paths"]:
            print(" -> ".join(path))

    else:
        print("- No existen rutas completamente autorizadas.")

    print(
        "\nCamino potencial mas corto:",
        result["shortest_potential_path"]
    )

    # ------------------------------------------------------
    # Simulate a Restriction
    # ------------------------------------------------------

    print("\n=== SIMULACION DE RESTRICCION ===")

    restricted_result = analyzer.analyze_paths(
        source,
        target,
        blocked_pairs={(source, target)}
    )

    print(
        "Restriccion simulada activa:",
        restricted_result["simulated_restriction_active"]
    )

    print(
        "Alcanzabilidad potencial:",
        restricted_result["potential_reachable"]
    )

    print(
        "Acceso efectivo disponible:",
        restricted_result["effective_access_reachable"]
    )

    # ------------------------------------------------------
    # Analyze Network Centrality
    # ------------------------------------------------------

    print("\n=== CENTRALIDAD DE INTERMEDIACION ===")

    betweenness = analyzer.calculate_betweenness()

    for node_id, value in betweenness.items():

        print(f"- {node_id}: {value:.4f}")

    print("\n=== ACTIVOS CRITICOS ===")

    for asset in analyzer.get_critical_assets():

        print("-", asset)

    print("\nAnalisis de red finalizado.")
