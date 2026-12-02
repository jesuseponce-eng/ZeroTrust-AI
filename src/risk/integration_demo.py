from src.graph.construction import AcademicNetworkGraph
from src.graph.analysis import NetworkGraphAnalyzer
from src.risk.graph_context import GraphContextAnalyzer
from src.risk.scoring import RiskEngine


# ==========================================================
# 1 Initialize Project Components
# ==========================================================

network_builder = AcademicNetworkGraph()

graph = network_builder.build()

graph_analyzer = NetworkGraphAnalyzer(graph)

context_analyzer = GraphContextAnalyzer(
    graph_analyzer
)

risk_engine = RiskEngine()


# ==========================================================
# 2 Define Integrated Test Scenario
# ==========================================================

detection = {
    "rf_prediction": 1,
    "if_prediction": 1
}

features = {
    "failed_login_count": 8,
    "denied_count": 6,
    "unique_destinations": 5,
    "db01_attempt_count": 0
}

context = {
    "user_id": "USR-EST-01",
    "src_device": "PC-EST-01",
    "destination_asset": "SRV-INV-01",
    "asset_criticality": "high",
    "access_authorized": False
}


# ==========================================================
# 3 Analyze Network Context
# ==========================================================

graph_context = context_analyzer.evaluate(
    src_device=context["src_device"],
    destination_asset=context["destination_asset"]
)


# ==========================================================
# 4 Calculate Contextual Risk
# ==========================================================

risk_result = risk_engine.evaluate(
    detection=detection,
    features=features,
    context=context,
    graph_context=graph_context
)


# ==========================================================
# 5 Display Integrated Results
# ==========================================================

print("\n=== ZERO TRUST AI: INTEGRATED RISK ANALYSIS ===")

print("\nUsuario:", context["user_id"])
print("Dispositivo:", context["src_device"])
print("Destino:", context["destination_asset"])

print("\n--- Machine Learning ---")

print(
    "Random Forest:",
    detection["rf_prediction"]
)

print(
    "Isolation Forest:",
    detection["if_prediction"]
)

print("\n--- Network Graph ---")

print(
    "Ruta potencial:",
    graph_context["potential_reachable"]
)

print(
    "Ruta autorizada:",
    graph_context["authorized_reachable"]
)

print(
    "Exposicion a activos criticos:",
    graph_context["critical_path_exposure"]
)

print(
    "Activos criticos alcanzables:",
    graph_context["critical_assets_reachable"]
)

print("\n--- Risk Engine ---")

print("Puntuacion:", risk_result["risk_score"])
print("Nivel:", risk_result["risk_level"])

print("\nMotivos:")

for reason in risk_result["reasons"]:
    print("-", reason)

print("\nRecomendacion:")
print(risk_result["recommendation"])

print("\nAnalisis integrado finalizado.")
