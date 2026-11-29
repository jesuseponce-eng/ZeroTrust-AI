
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import confusion_matrix, classification_report


# ==========================================================
# 1 CONFIGURATION
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT_DIR
    / "data"
    / "scenarios"
    / "synthetic_training_windows.csv"
)

FEATURES = [
    "failed_login_count",
    "connection_count",
    "unique_destinations",
    "unique_ports",
    "denied_count",
    "db01_attempt_count"
]

TARGET = "label"

HOLDOUT_SCENARIOS = [
    "normal_maintenance",
    "suspicious_lateral_movement"
]


# ==========================================================
# 2 LOAD AND VALIDATE DATA
# ==========================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

required_columns = FEATURES + [TARGET, "scenario_type"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isna().any().any():
    raise ValueError("El Dataset contiene valores vacios.")

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target debe contener solo 0 y 1.")


# ==========================================================
# 3 SCENARIO-BASED SPLIT
# ==========================================================

test_mask = df["scenario_type"].isin(HOLDOUT_SCENARIOS)

train_df = df.loc[~test_mask].copy()
test_df = df.loc[test_mask].copy()

if train_df.empty or test_df.empty:
    raise ValueError("El dataset de entranamiento o test esta vacio.")

if set(train_df[TARGET].unique()) != {0, 1}:
    raise ValueError("El dataset de entranamiento debe contener ambas clases.")

if set(test_df[TARGET].unique()) != {0, 1}:
    raise ValueError("El dataset de test debe contener ambas clases.")

X_train = train_df[FEATURES]
y_train = train_df[TARGET].astype(int)

X_test = test_df[FEATURES]
y_test = test_df[TARGET].astype(int)


print("\n=== ESCENARIOS-BASADOS EN EVALUACION ===")

print("\nDimensiones del entrenamiento:", train_df.shape)
print("Dimensiones del testing:", test_df.shape)

print("\nEscenarios de entrenamiento:")
print(train_df["scenario_type"].value_counts())

print("\nEscenarios de Testing:")
print(test_df["scenario_type"].value_counts())


# ==========================================================
# 4 RANDOM FOREST
# ==========================================================

print("\n=== RANDOM FOREST ===")

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("\nMatriz de Confusion:")
print(
    confusion_matrix(
        y_test,
        rf_predictions,
        labels=[0, 1]
    )
)

print("\nReporte de clasificacion:")
print(
    classification_report(
        y_test,
        rf_predictions,
        labels=[0, 1],
        target_names=["Normal", "Suspicious"],
        zero_division=0
    )
)


# ==========================================================
# 5 ISOLATION FOREST
# ==========================================================

print("\n=== ISOLATION FOREST ===")

X_train_normal = X_train.loc[y_train == 0]

if X_train_normal.empty:
    raise ValueError("No ejemplos normales disponibles para Isolation Forest.")

if_model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    max_samples="auto",
    random_state=42,
    n_jobs=-1
)

if_model.fit(X_train_normal)

raw_predictions = if_model.predict(X_test)

if_predictions = np.where(
    raw_predictions == -1,
    1,
    0
)

if_scores = if_model.decision_function(X_test)

print("\nMatriz de confusion:")
print(
    confusion_matrix(
        y_test,
        if_predictions,
        labels=[0, 1]
    )
)

print("\nReporte de clasificacion:")
print(
    classification_report(
        y_test,
        if_predictions,
        labels=[0, 1],
        target_names=["Normal", "Suspicious"],
        zero_division=0
    )
)


# ==========================================================
# 6 ANALYZE RESULTS BY SCENARIO
# ==========================================================

results = test_df[["scenario_type", TARGET]].copy()

results["rf_prediction"] = rf_predictions
results["if_prediction"] = if_predictions
results["if_score"] = if_scores

print("\n=== RESULTADOS POR ESCENARIO ===")

print(
    results.groupby("scenario_type").agg(
        windows=(TARGET, "size"),
        actual_suspicious=(TARGET, "mean"),
        rf_suspicious=("rf_prediction", "mean"),
        if_suspicious=("if_prediction", "mean"),
        mean_if_score=("if_score", "mean")
    ).round(3)
)

print("\nEvalucion externa de escenario completa.")
