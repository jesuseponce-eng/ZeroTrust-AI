
import networkx as nx


# ==========================================================
# 1 Academic Network Graph
# ==========================================================

class AcademicNetworkGraph:

    def __init__(self):

        self.graph = nx.DiGraph()

    # ======================================================
    # 2 Build Complete Network
    # ======================================================

    def build(self) -> nx.DiGraph:

        self._add_nodes()
        self._add_identity_relationships()
        self._add_subnet_relationships()
        self._add_network_connections()
        self._validate_graph()

        return self.graph

    # ======================================================
    # 3 Add Users, Devices, Subnets and Assets
    # ======================================================

    def _add_nodes(self) -> None:

        nodes = [

            # Users
            {
                "node_id": "USR-EST-01",
                "node_type": "user",
                "role": "student",
                "criticality": "low"
            },
            {
                "node_id": "USR-PROF-01",
                "node_type": "user",
                "role": "professor",
                "criticality": "medium"
            },
            {
                "node_id": "USR-ADMIN-01",
                "node_type": "user",
                "role": "administrator",
                "criticality": "high"
            },

            # Devices
            {
                "node_id": "PC-EST-01",
                "node_type": "device",
                "owner": "USR-EST-01",
                "criticality": "low"
            },
            {
                "node_id": "PC-PROF-01",
                "node_type": "device",
                "owner": "USR-PROF-01",
                "criticality": "medium"
            },
            {
                "node_id": "PC-ADMIN-01",
                "node_type": "device",
                "owner": "USR-ADMIN-01",
                "criticality": "high"
            },

            # Subnets
            {
                "node_id": "NET-STUDENT",
                "node_type": "subnet",
                "description": "Student network",
                "criticality": "low"
            },
            {
                "node_id": "NET-STAFF",
                "node_type": "subnet",
                "description": "Professor network",
                "criticality": "medium"
            },
            {
                "node_id": "NET-ADMIN",
                "node_type": "subnet",
                "description": "Administrative network",
                "criticality": "high"
            },
            {
                "node_id": "NET-SERVERS",
                "node_type": "subnet",
                "description": "Server network",
                "criticality": "critical"
            },
            {
                "node_id": "NET-LAB",
                "node_type": "subnet",
                "description": "Testing network",
                "criticality": "low"
            },

            # Servers and services
            {
                "node_id": "WEB-01",
                "node_type": "service",
                "description": "Academic web portal",
                "criticality": "medium"
            },
            {
                "node_id": "SRV-INV-01",
                "node_type": "server",
                "description": "Research server",
                "criticality": "high"
            },
            {
                "node_id": "DB-01",
                "node_type": "database",
                "description": "Research database",
                "criticality": "critical"
            },
            {
                "node_id": "TEST-01",
                "node_type": "server",
                "description": "Testing server",
                "criticality": "low"
            }
        ]

        for node in nodes:

            node_id = node["node_id"]

            attributes = {
                key: value
                for key, value in node.items()
                if key != "node_id"
            }

            self.graph.add_node(
                node_id,
                **attributes
            )

    # ======================================================
    # 4 Add Identity Relationships
    # ======================================================

    def _add_identity_relationships(self) -> None:

        relationships = [
            ("USR-EST-01", "PC-EST-01"),
            ("USR-PROF-01", "PC-PROF-01"),
            ("USR-ADMIN-01", "PC-ADMIN-01")
        ]

        for user_id, device_id in relationships:

            self.graph.add_edge(
                user_id,
                device_id,
                relation="uses_device",
                network_path=False
            )

    # ======================================================
    # 5 Add Subnet Membership Relationships
    # ======================================================

    def _add_subnet_relationships(self) -> None:

        memberships = [

            ("PC-EST-01", "NET-STUDENT"),

            ("PC-PROF-01", "NET-STAFF"),

            ("PC-ADMIN-01", "NET-ADMIN"),

            ("WEB-01", "NET-SERVERS"),
            ("SRV-INV-01", "NET-SERVERS"),
            ("DB-01", "NET-SERVERS"),

            ("TEST-01", "NET-LAB")
        ]

        for node_id, subnet_id in memberships:

            self.graph.add_edge(
                node_id,
                subnet_id,
                relation="belongs_to_subnet",
                network_path=False
            )

    # ======================================================
    # 6 Add Network Connections
    # ======================================================

    def _add_network_connections(self) -> None:

        connections = [

            {
                "source": "PC-EST-01",
                "target": "WEB-01",
                "protocol": "TCP",
                "port": 443,
                "authorized": True
            },
            {
                "source": "PC-PROF-01",
                "target": "WEB-01",
                "protocol": "TCP",
                "port": 443,
                "authorized": True
            },
            {
                "source": "PC-ADMIN-01",
                "target": "WEB-01",
                "protocol": "TCP",
                "port": 443,
                "authorized": True
            },

            {
                "source": "PC-ADMIN-01",
                "target": "SRV-INV-01",
                "protocol": "TCP",
                "port": 22,
                "authorized": True
            },

            {
                "source": "PC-EST-01",
                "target": "SRV-INV-01",
                "protocol": "TCP",
                "port": 22,
                "authorized": False
            },
            {
                "source": "PC-PROF-01",
                "target": "SRV-INV-01",
                "protocol": "TCP",
                "port": 22,
                "authorized": False
            },

            {
                "source": "SRV-INV-01",
                "target": "DB-01",
                "protocol": "TCP",
                "port": 5432,
                "authorized": True
            },

            {
                "source": "PC-ADMIN-01",
                "target": "TEST-01",
                "protocol": "TCP",
                "port": 22,
                "authorized": True
            }
        ]

        for connection in connections:

            source = connection["source"]
            target = connection["target"]

            if (
                source not in self.graph
                or target not in self.graph
            ):
                raise ValueError(
                    f"Conexion con nodo inexistente: {source} -> {target}"
                )

            self.graph.add_edge(
                source,
                target,
                relation="network_connection",
                network_path=True,
                reachable=True,
                authorized=connection["authorized"],
                protocol=connection["protocol"],
                port=connection["port"]
            )

    # ======================================================
    # 7 Validate Graph Structure
    # ======================================================

    def _validate_graph(self) -> None:

        for node_id, attributes in self.graph.nodes(data=True):

            if "node_type" not in attributes:
                raise ValueError(
                    f"El nodo {node_id} no tiene node_type."
                )

        for source, target, attributes in self.graph.edges(data=True):

            if "relation" not in attributes:
                raise ValueError(
                    f"La conexion {source} -> {target} no tiene relacion."
                )

            if attributes["relation"] == "network_connection":

                required_fields = [
                    "network_path",
                    "reachable",
                    "authorized",
                    "protocol",
                    "port"
                ]

                for field in required_fields:

                    if field not in attributes:
                        raise ValueError(
                            f"Falta {field} en la conexion "
                            f"{source} -> {target}."
                        )

    # ======================================================
    # 8 Get Graph Summary
    # ======================================================

    def get_summary(self) -> dict:

        node_type_counts = {}

        for _, attributes in self.graph.nodes(data=True):

            node_type = attributes["node_type"]

            node_type_counts[node_type] = (
                node_type_counts.get(node_type, 0) + 1
            )

        network_connections = [
            (source, target, attributes)
            for source, target, attributes
            in self.graph.edges(data=True)
            if attributes["relation"] == "network_connection"
        ]

        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "node_type_counts": node_type_counts,
            "network_connections": len(network_connections)
        }


# ==========================================================
# 9 Main Execution
# ==========================================================

if __name__ == "__main__":

    network_builder = AcademicNetworkGraph()

    graph = network_builder.build()

    summary = network_builder.get_summary()

    print("\n=== CONSTRUCCION DEL GRAFO ACADEMICO ===")

    print("\nTotal de nodos:", summary["total_nodes"])
    print("Total de relaciones:", summary["total_edges"])

    print("\nDistribucion de nodos:")

    for node_type, count in summary["node_type_counts"].items():

        print(f"- {node_type}: {count}")

    print(
        "\nConexiones de red:",
        summary["network_connections"]
    )

    print("\nActivos criticos:")

    for node_id, attributes in graph.nodes(data=True):

        if attributes.get("criticality") == "critical":

            print("-", node_id)

    print("\nGrafo construido y validado correctamente.")
