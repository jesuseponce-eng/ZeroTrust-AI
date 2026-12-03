from pathlib import Path
import hashlib
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import train_test_split
from src.detection.rules import RuleBasedDetector
from src.detection.model_integration import (
    ModelIntegrator,
    RF_MODEL_PATH,
    IF_MODEL_PATH,
    DATASET_PATH,
    FEATURES
)
from src.graph.construction import AcademicNetworkGraph
from src.graph.analysis import NetworkGraphAnalyzer
from src.risk.graph_context import GraphContextAnalyzer
from src.risk.scoring import RiskEngine


# ==========================================================
# 1 PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "evaluation"
)

TARGET = "label"
SCENARIO_ID = "scenario_ids"

TEST_SIZE = 0.20
RANDOM_STATE = 42

RISK_THRESHOLD = 40

BOOTSTRAP_ITERATIONS = 500

SOURCE_DEVICE = "PC-EST-01"
CRITICAL_DESTINATION = "DB-01"
LEGITIMATE_SERVICE = "WEB-01"


# ==========================================================
# 2 SYNTHETIC NETWORK CONTEXT CONFIGURATION
# ==========================================================

NETWORK_ROLES = [
    {
        "role": "student",
        "user_id": "USR-EST-01",
        "src_device": "PC-EST-01"
    },
    {
        "role": "professor",
        "user_id": "USR-PROF-01",
        "src_device": "PC-PROF-01"
    },
    {
        "role": "administrator",
        "user_id": "USR-ADMIN-01",
        "src_device": "PC-ADMIN-01"
    }
]

DESTINATION_ASSETS = [
    "WEB-01",
    "SRV-INV-01",
    "TEST-01"
]

ASSET_CRITICALITY = {
    "WEB-01": "low",
    "SRV-INV-01": "high",
    "DB-01": "critical",
    "TEST-01": "medium"
}

ACCESS_POLICIES = {
    "student": {
        "WEB-01"
    },
    "professor": {
        "WEB-01",
        "SRV-INV-01"
    },
    "administrator": {
        "WEB-01",
        "SRV-INV-01",
        "DB-01",
        "TEST-01"
    }
}


# ==========================================================
# 3 LOAD AND VALIDATE DATASET
# ==========================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el dataset: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = (
        FEATURES
        + [TARGET, SCENARIO_ID]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Faltan columnas necesarias: {missing_columns}"
        )

    for feature in FEATURES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Existen valores faltantes o no numericos."
        )

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError(
            "Las etiquetas deben contener unicamente 0 y 1."
        )

    if df[SCENARIO_ID].duplicated().any():
        raise ValueError(
            "Los identificadores de escenario deben ser unicos."
        )

    df[TARGET] = df[TARGET].astype(int)

    print("\n=== DATASET DE EVALUACION ===")

    print("Total de ventanas:", len(df))

    print("\nDistribucion de etiquetas:")
    print(df[TARGET].value_counts().sort_index())

    return df


# ==========================================================
# 4 CREATE REPRODUCIBLE TRAIN AND TEST SPLIT
# ==========================================================

def split_dataset(df):

    indexes = np.arange(len(df))

    _, test_indexes = train_test_split(
        indexes,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET]
    )

    test_df = (
        df.iloc[test_indexes]
        .copy()
        .reset_index(drop=True)
    )

    print("\n=== DIVISION DE EVALUACION ===")

    print("Registros de prueba:", len(test_df))

    print("\nDistribucion del conjunto de prueba:")
    print(test_df[TARGET].value_counts().sort_index())

    return test_df


# ==========================================================
# 5 BUILD INDEPENDENT SYNTHETIC CONTEXT
# ==========================================================

def build_network_context(row):

    scenario_identifier = str(row[SCENARIO_ID])

    digest = hashlib.sha256(
        scenario_identifier.encode("utf-8")
    ).digest()

    role_index = digest[0] % len(NETWORK_ROLES)

    role_data = NETWORK_ROLES[role_index]

    if int(row["db01_attempt_count"]) > 0:

        destination = "DB-01"

    else:

        destination_index = (
            digest[1] % len(DESTINATION_ASSETS)
        )

        destination = DESTINATION_ASSETS[
            destination_index
        ]

    role = role_data["role"]

    authorized_destinations = ACCESS_POLICIES[role]

    access_authorized = (
        destination in authorized_destinations
    )

    context = {
        "user_id": role_data["user_id"],
        "src_device": role_data["src_device"],
        "destination_asset": destination,
        "asset_criticality": ASSET_CRITICALITY[destination],
        "access_authorized": bool(access_authorized)
    }

    return context


# ==========================================================
# 6 BOOTSTRAP CONFIDENCE INTERVAL
# ==========================================================

def calculate_f1_confidence_interval(
    y_true,
    y_prediction
):

    y_true = np.asarray(y_true)
    y_prediction = np.asarray(y_prediction)

    rng = np.random.default_rng(RANDOM_STATE)

    bootstrap_scores = []

    sample_size = len(y_true)

    for _ in range(BOOTSTRAP_ITERATIONS):

        indexes = rng.integers(
            0,
            sample_size,
            size=sample_size
        )

        sampled_true = y_true[indexes]
        sampled_prediction = y_prediction[indexes]

        if len(np.unique(sampled_true)) < 2:
            continue

        score = f1_score(
            sampled_true,
            sampled_prediction,
            zero_division=0
        )

        bootstrap_scores.append(score)

    if not bootstrap_scores:
        return np.nan, np.nan

    lower = np.percentile(
        bootstrap_scores,
        2.5
    )

    upper = np.percentile(
        bootstrap_scores,
        97.5
    )

    return float(lower), float(upper)


# ==========================================================
# 7 CALCULATE CLASSIFICATION METRICS
# ==========================================================

def calculate_metrics(
    method_name,
    y_true,
    y_prediction,
    ranking_score,
    latency_seconds,
    cpu_seconds
):

    matrix = confusion_matrix(
        y_true,
        y_prediction,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    precision = precision_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_true,
        y_prediction
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    pr_auc = average_precision_score(
        y_true,
        ranking_score
    )

    f1_lower, f1_upper = (
        calculate_f1_confidence_interval(
            y_true,
            y_prediction
        )
    )

    return {
        "method": method_name,
        "test_samples": len(y_true),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "f1_ci_95_low": f1_lower,
        "f1_ci_95_high": f1_upper,
        "pr_auc_average_precision": pr_auc,
        "false_positive_rate": false_positive_rate,
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "detection_latency_ms_per_window": (
            latency_seconds / len(y_true) * 1000
        ),
        "cpu_seconds_total": cpu_seconds
    }


# ==========================================================
# 8 EVALUATE RULE-BASED DETECTOR
# ==========================================================

def evaluate_rules(X_test):

    detector = RuleBasedDetector()

    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    rule_scores = detector.decision_function(
        X_test
    )

    rule_predictions = detector.predict(
        X_test
    )

    explanations = detector.explain(
        X_test
    )

    wall_elapsed = (
        time.perf_counter() - wall_start
    )

    cpu_elapsed = (
        time.process_time() - cpu_start
    )

    return (
        rule_predictions,
        rule_scores,
        explanations,
        wall_elapsed,
        cpu_elapsed
    )


# ==========================================================
# 9 EVALUATE MACHINE LEARNING WITHOUT GRAPH
# ==========================================================

def evaluate_machine_learning(X_test, integrator):

    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    ml_results = integrator.predict(
        X_test
    )

    wall_elapsed = (
        time.perf_counter() - wall_start
    )

    cpu_elapsed = (
        time.process_time() - cpu_start
    )

    ml_results = ml_results.reset_index(
        drop=True
    )

    ml_predictions = (
        (ml_results["rf_prediction"] == 1)
        | (ml_results["if_prediction"] == 1)
    ).astype(int).to_numpy()

    rf_score = (
        ml_results["rf_suspicious_probability"]
        .to_numpy(dtype=float)
    )

    if_anomaly_rank = (
        pd.Series(
            -ml_results["if_anomaly_score"]
        )
        .rank(pct=True)
        .to_numpy(dtype=float)
    )

    ml_ranking_score = (
        0.5 * rf_score
        + 0.5 * if_anomaly_rank
    )

    return (
        ml_results,
        ml_predictions,
        ml_ranking_score,
        wall_elapsed,
        cpu_elapsed
    )


# ==========================================================
# 10 EVALUATE COMPLETE ZEROTRUST-AI
# ==========================================================

def evaluate_complete_system(
    test_df,
    ml_results,
    graph_context_analyzer,
    risk_engine,
    ml_wall_elapsed,
    ml_cpu_elapsed
):

    contextual_predictions = []
    contextual_scores = []
    contextual_details = []

    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    for index, row in test_df.iterrows():


        features = {
            feature: int(row[feature])
            for feature in FEATURES
        }


        detection_row = ml_results.iloc[index]

        detection = {
            "rf_prediction": int(
                detection_row["rf_prediction"]
            ),
            "if_prediction": int(
                detection_row["if_prediction"]
            )
        }


        context = build_network_context(row)

        graph_context = graph_context_analyzer.evaluate(
            src_device=context["src_device"],
            destination_asset=context["destination_asset"]
        )


        risk_result = risk_engine.evaluate(
            detection=detection,
            features=features,
            context=context,
            graph_context=graph_context
        )

        risk_score = int(
            risk_result["risk_score"]
        )

        prediction = int(
            risk_score >= RISK_THRESHOLD
        )

        contextual_predictions.append(prediction)

        contextual_scores.append(risk_score)

        contextual_details.append({
            "source_user": context["user_id"],
            "source_device": context["src_device"],
            "destination_asset": context["destination_asset"],
            "asset_criticality": context["asset_criticality"],
            "access_authorized": context["access_authorized"],
            "potential_reachable": graph_context[
                "potential_reachable"
            ],
            "authorized_reachable": graph_context[
                "authorized_reachable"
            ],
            "critical_path_exposure": graph_context[
                "critical_path_exposure"
            ],
            "critical_assets_reachable": ", ".join(
                graph_context["critical_assets_reachable"]
            ),
            "risk_score": risk_score,
            "risk_level": risk_result["risk_level"],
            "requires_review": risk_result["requires_review"],
            "recommendation": risk_result["recommendation"],
            "risk_reasons": " | ".join(
                risk_result["reasons"]
            )
        })

    contextual_wall_elapsed = (
        time.perf_counter() - wall_start
    )

    contextual_cpu_elapsed = (
        time.process_time() - cpu_start
    )

    total_wall_elapsed = (
        ml_wall_elapsed
        + contextual_wall_elapsed
    )

    total_cpu_elapsed = (
        ml_cpu_elapsed
        + contextual_cpu_elapsed
    )

    return (
        np.asarray(contextual_predictions, dtype=int),
        np.asarray(contextual_scores, dtype=float),
        pd.DataFrame(contextual_details),
        total_wall_elapsed,
        total_cpu_elapsed
    )


# ==========================================================
# 11 SIMULATE CRITICAL ROUTE CONTAINMENT
# ==========================================================

def count_paths(result):

    paths = result.get(
        "potential_paths",
        []
    )

    if isinstance(paths, (list, tuple, set)):
        return len(paths)

    return int(
        bool(result.get("potential_reachable", False))
    )


def simulate_route_containment(graph_analyzer):

    source = SOURCE_DEVICE
    destination = CRITICAL_DESTINATION


    before = graph_analyzer.analyze_paths(
        source,
        destination,
        max_paths=50
    )

    routes_before = count_paths(before)


    blocked_pair = {
        (source, destination)
    }

    containment_start = time.perf_counter()

    after = graph_analyzer.analyze_paths(
        source,
        destination,
        max_paths=50,
        blocked_pairs=blocked_pair
    )

    containment_elapsed = (
        time.perf_counter() - containment_start
    )

    if "effective_access_reachable" not in after:
        raise KeyError(
            "El analisis del grafo no devolvio "
            "effective_access_reachable."
        )

    effective_reachable_after = bool(
        after["effective_access_reachable"]
    )

    potential_routes_after = count_paths(after)

    routes_after = (
        potential_routes_after
        if effective_reachable_after
        else 0
    )

    route_reduction = (
        (
            (routes_before - routes_after)
            / routes_before
        ) * 100
        if routes_before > 0
        else 0.0
    )


    legitimate_result = graph_analyzer.analyze_paths(
        source,
        LEGITIMATE_SERVICE,
        max_paths=50
    )

    legitimate_service_available = bool(
        legitimate_result.get(
            "effective_access_reachable",
            False
        )
    )

    return {
        "source": source,
        "critical_destination": destination,
        "routes_before": routes_before,
        "routes_after": routes_after,
        "effective_access_after": effective_reachable_after,
        "route_reduction_percent": route_reduction,
        "containment_simulation_time_ms": (
            containment_elapsed * 1000
        ),
        "legitimate_service": LEGITIMATE_SERVICE,
        "legitimate_service_available": (
            legitimate_service_available
        ),
        "containment_type": (
            "Logical source-destination pair restriction"
        )
    }


# ==========================================================
# 12 SAVE EXPERIMENTAL RESULTS
# ==========================================================

def save_results(
    metrics,
    predictions,
    route_results
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_path = (
        OUTPUT_DIR
        / "comparison_metrics.csv"
    )

    predictions_path = (
        OUTPUT_DIR
        / "window_predictions.csv"
    )

    routes_path = (
        OUTPUT_DIR
        / "route_containment_comparison.csv"
    )

    metrics.to_csv(
        metrics_path,
        index=False
    )

    predictions.to_csv(
        predictions_path,
        index=False
    )

    pd.DataFrame([
        route_results
    ]).to_csv(
        routes_path,
        index=False
    )

    print("\n=== ARCHIVOS DE EVALUACION GUARDADOS ===")

    print(metrics_path)
    print(predictions_path)
    print(routes_path)


# ==========================================================
# 13 MAIN EXECUTION
# ==========================================================

def main():

    print("\n============================================")
    print(" ZERO TRUST AI - EXPERIMENTAL COMPARISON")
    print("============================================")


    df = load_dataset()

    test_df = split_dataset(df)

    X_test = test_df[FEATURES]

    y_test = test_df[TARGET].to_numpy(dtype=int)


    integrator = ModelIntegrator(
        RF_MODEL_PATH,
        IF_MODEL_PATH
    )

    integrator.load_models()


    (
        rule_predictions,
        rule_scores,
        rule_explanations,
        rule_wall_time,
        rule_cpu_time
    ) = evaluate_rules(X_test)


    (
        ml_results,
        ml_predictions,
        ml_ranking_score,
        ml_wall_time,
        ml_cpu_time
    ) = evaluate_machine_learning(
        X_test,
        integrator
    )


    network_builder = AcademicNetworkGraph()

    graph = network_builder.build()

    graph_analyzer = NetworkGraphAnalyzer(
        graph
    )

    graph_context_analyzer = GraphContextAnalyzer(
        graph_analyzer
    )

    risk_engine = RiskEngine()


    (
        contextual_predictions,
        contextual_scores,
        contextual_details,
        contextual_wall_time,
        contextual_cpu_time
    ) = evaluate_complete_system(
        test_df,
        ml_results,
        graph_context_analyzer,
        risk_engine,
        ml_wall_time,
        ml_cpu_time
    )


    metrics_rows = []

    metrics_rows.append(
        calculate_metrics(
            "A_RULE_BASED_IDS",
            y_test,
            rule_predictions,
            rule_scores,
            rule_wall_time,
            rule_cpu_time
        )
    )

    metrics_rows.append(
        calculate_metrics(
            "B_MACHINE_LEARNING_NO_GRAPH",
            y_test,
            ml_predictions,
            ml_ranking_score,
            ml_wall_time,
            ml_cpu_time
        )
    )

    metrics_rows.append(
        calculate_metrics(
            "C_ZEROTRUST_AI_COMPLETE",
            y_test,
            contextual_predictions,
            contextual_scores,
            contextual_wall_time,
            contextual_cpu_time
        )
    )

    metrics_df = pd.DataFrame(
        metrics_rows
    )


    predictions_df = pd.DataFrame({
        "scenario_id": test_df[SCENARIO_ID],
        "scenario_type": test_df.get(
            "scenario_type",
            pd.Series(["unknown"] * len(test_df))
        ),
        "actual_label": y_test,
        "rule_prediction": rule_predictions,
        "rule_score": rule_scores,
        "rule_explanation": (
            rule_explanations["triggered_rules"].to_numpy()
        ),
        "rf_prediction": ml_results[
            "rf_prediction"
        ].to_numpy(),
        "if_prediction": ml_results[
            "if_prediction"
        ].to_numpy(),
        "ml_prediction": ml_predictions,
        "ml_ranking_score": ml_ranking_score,
        "risk_prediction": contextual_predictions,
        "risk_score": contextual_scores
    })

    predictions_df = pd.concat(
        [
            predictions_df,
            contextual_details
        ],
        axis=1
    )


    route_results = simulate_route_containment(
        graph_analyzer
    )


    save_results(
        metrics_df,
        predictions_df,
        route_results
    )


    print("\n=== COMPARACION DE METRICAS ===")

    display_columns = [
        "method",
        "precision",
        "recall",
        "f1_score",
        "pr_auc_average_precision",
        "false_positive_rate",
        "detection_latency_ms_per_window"
    ]

    print(
        metrics_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== MATRICES DE CONFUSION ===")

    for method_name, predictions in [
        ("A - REGLAS", rule_predictions),
        ("B - MACHINE LEARNING", ml_predictions),
        ("C - ZEROTRUST-AI", contextual_predictions)
    ]:

        print(f"\n{method_name}")

        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )
        )

    print("\n=== SIMULACION DE CONTENCION ===")

    print(
        "Origen:",
        route_results["source"]
    )

    print(
        "Destino critico:",
        route_results["critical_destination"]
    )

    print(
        "Rutas efectivas antes:",
        route_results["routes_before"]
    )

    print(
        "Rutas efectivas despues:",
        route_results["routes_after"]
    )

    print(
        "Reduccion de rutas:",
        round(
            route_results["route_reduction_percent"],
            2
        ),
        "%"
    )

    print(
        "Servicio WEB-01 disponible:",
        route_results["legitimate_service_available"]
    )

    print(
        "Tiempo de simulacion de restriccion:",
        round(
            route_results["containment_simulation_time_ms"],
            4
        ),
        "ms"
    )

    print("\nEvaluacion experimental finalizada.")


if __name__ == "__main__":
    main()
