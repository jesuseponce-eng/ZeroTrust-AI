from typing import Any
from src.graph.analysis import NetworkGraphAnalyzer


# ==========================================================
# 1 Graph Context Analyzer
# ==========================================================

class GraphContextAnalyzer:

    def __init__(self, analyzer: NetworkGraphAnalyzer):

        self.analyzer = analyzer

    # ======================================================
    # 2 Validate Network Nodes
    # ======================================================

    def _validate_network_nodes(
        self,
        src_device: str,
        destination_asset: str
    ) -> None:

        network_graph = self.analyzer.get_network_graph(
            authorized_only=False
        )

        if src_device not in network_graph:
            raise ValueError(
                f"El dispositivo de origen no existe en la red: "
                f"{src_device}"
            )

        if destination_asset not in network_graph:
            raise ValueError(
                f"El activo de destino no existe en la red: "
                f"{destination_asset}"
            )

    # ======================================================
    # 3 Analyze Source and Destination
    # ======================================================

    def evaluate(
        self,
        src_device: str,
        destination_asset: str
    ) -> dict[str, Any]:

        self._validate_network_nodes(
            src_device,
            destination_asset
        )

        path_result = self.analyzer.analyze_paths(
            source=src_device,
            target=destination_asset
        )

        critical_assets = self.analyzer.get_critical_assets()

        network_graph = self.analyzer.get_network_graph(
            authorized_only=False
        )

        critical_assets_reachable = []

        for asset in critical_assets:

            if asset not in network_graph:
                continue

            if asset == src_device:
                continue

            asset_result = self.analyzer.analyze_paths(
                source=src_device,
                target=asset
            )

            if asset_result["potential_reachable"]:
                critical_assets_reachable.append(asset)

        shortest_path = path_result["shortest_potential_path"]

        shortest_path_hops = (
            len(shortest_path) - 1
            if shortest_path is not None
            else None
        )

        destination_is_critical = (
            destination_asset in critical_assets
        )

        critical_path_exposure = bool(
            critical_assets_reachable
        )

        return {
            "source": src_device,
            "destination": destination_asset,

            "potential_reachable": path_result[
                "potential_reachable"
            ],

            "authorized_reachable": path_result[
                "authorized_reachable"
            ],

            "critical_path_exposure": critical_path_exposure,

            "destination_is_critical": destination_is_critical,

            "critical_assets_reachable": critical_assets_reachable,

            "shortest_path": shortest_path,

            "shortest_path_hops": shortest_path_hops,

            "potential_paths": path_result["potential_paths"],

            "authorized_paths": path_result["authorized_paths"]
        }


# ==========================================================
# 4 Main Execution
# ==========================================================

if __name__ == "__main__":

    from src.graph.construction import AcademicNetworkGraph

    network_builder = AcademicNetworkGraph()

    graph = network_builder.build()

    graph_analyzer = NetworkGraphAnalyzer(graph)

    context_analyzer = GraphContextAnalyzer(
        graph_analyzer
    )

    result = context_analyzer.evaluate(
        src_device="PC-EST-01",
        destination_asset="SRV-INV-01"
    )

    print("\n=== CONTEXTO DE RED PARA RIESGO ===")

    print("Origen:", result["source"])
    print("Destino:", result["destination"])

    print(
        "\nAlcanzabilidad potencial:",
        result["potential_reachable"]
    )

    print(
        "Alcanzabilidad autorizada:",
        result["authorized_reachable"]
    )

    print(
        "Destino critico:",
        result["destination_is_critical"]
    )

    print(
        "Exposicion a activos criticos:",
        result["critical_path_exposure"]
    )

    print(
        "Activos criticos alcanzables:",
        result["critical_assets_reachable"]
    )

    print(
        "Saltos del camino mas corto:",
        result["shortest_path_hops"]
    )

    print("\nCamino potencial:")

    if result["shortest_path"]:
        print(" -> ".join(result["shortest_path"]))
    else:
        print("- No existe un camino potencial.")

    print("\nRutas autorizadas:")

    if result["authorized_paths"]:

        for path in result["authorized_paths"]:
            print(" -> ".join(path))

    else:
        print("- No existen rutas completamente autorizadas.")

    print("\nAnalisis contextual finalizado.")
