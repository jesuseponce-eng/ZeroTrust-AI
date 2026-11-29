
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ==========================================================
# 1 CONFIGURATION
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

RF_MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "supervised"
    / "artifacts"
    / "random_forest.joblib"
)

IF_MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "unsupervised"
    / "artifacts"
    / "isolation_forest.joblib"
)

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


# ==========================================================
# 2 MODEL INTEGRATION CLASS
# ==========================================================

class ModelIntegrator:

    def __init__(self, rf_path, if_path):

        self.rf_path = Path(rf_path)
        self.if_path = Path(if_path)

        self.rf_model = None
        self.if_model = None

        self.features = None


    def load_models(self):

        if not self.rf_path.exists():
            raise FileNotFoundError(
                f"No se encontro Random Forest: {self.rf_path}"
            )

        if not self.if_path.exists():
            raise FileNotFoundError(
                f"No se encontro Isolation Forest: {self.if_path}"
            )

        rf_artifact = joblib.load(self.rf_path)
        if_artifact = joblib.load(self.if_path)

        self.rf_model = rf_artifact["model"]
        self.if_model = if_artifact["model"]

        rf_features = rf_artifact["features"]
        if_features = if_artifact["features"]

        if rf_features != if_features:
            raise ValueError(
                "Los modelos utilizan caracteristicas diferentes."
            )

        self.features = rf_features

        print("\nModelos cargados correctamente.")
        print("Caracteristicas:", self.features)


    def validate_input(self, data):

        if self.rf_model is None or self.if_model is None:
            raise RuntimeError(
                "Primero debes cargar los modelos."
            )

        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "La entrada debe ser un DataFrame de pandas."
            )

        missing_features = [
            feature
            for feature in self.features
            if feature not in data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Faltan caracteristicas: {missing_features}"
            )

        X = data[self.features].copy()

        if X.isna().any().any():
            raise ValueError(
                "La entrada contiene valores faltantes."
            )

        if not all(
            pd.api.types.is_numeric_dtype(X[col])
            for col in self.features
        ):
            raise TypeError(
                "Todas las caracteristicas deben ser numericas."
            )

        return X


    def predict(self, data):

        X = self.validate_input(data)

        # Random Forest predictions
        rf_predictions = self.rf_model.predict(X)

        suspicious_class_index = list(
            self.rf_model.classes_
        ).index(1)

        rf_probabilities = self.rf_model.predict_proba(X)[
            :, suspicious_class_index
        ]

        # Isolation Forest predictions
        if_raw_predictions = self.if_model.predict(X)

        if_predictions = np.where(
            if_raw_predictions == -1,
            1,
            0
        )

        if_scores = self.if_model.decision_function(X)

        # Integrate model results
        results = pd.DataFrame(index=X.index)

        results["rf_prediction"] = rf_predictions
        results["rf_suspicious_probability"] = rf_probabilities

        results["if_prediction"] = if_predictions
        results["if_anomaly_score"] = if_scores

        results["agreement"] = (
            results["rf_prediction"]
            == results["if_prediction"]
        )

        results["detection_status"] = results.apply(
            self._get_detection_status,
            axis=1
        )

        return results


    @staticmethod
    def _get_detection_status(row):

        rf_prediction = row["rf_prediction"]
        if_prediction = row["if_prediction"]

        if rf_prediction == 0 and if_prediction == 0:
            return "NORMAL: AMBOS MODELOS"

        if rf_prediction == 1 and if_prediction == 1:
            return "SOSPECHOSO: AMBOS MODELOS"

        if rf_prediction == 1 and if_prediction == 0:
            return "DESACUERDO: SOLO RANDOM FOREST"

        return "ANOMALIA: SOLO ISOLATION FOREST"


# ==========================================================
# 3 INTEGRATION TEST
# ==========================================================

if __name__ == "__main__":

    integrator = ModelIntegrator(
        RF_MODEL_PATH,
        IF_MODEL_PATH
    )

    integrator.load_models()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el dataset: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = FEATURES + ["label"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Faltan columnas en el dataset: {missing_columns}"
        )

    normal_samples = df.loc[
        df["label"] == 0
    ].sample(
        n=min(5, (df["label"] == 0).sum()),
        random_state=42
    )

    suspicious_samples = df.loc[
        df["label"] == 1
    ].sample(
        n=min(5, (df["label"] == 1).sum()),
        random_state=42
    )

    test_samples = pd.concat(
        [normal_samples, suspicious_samples]
    )

    results = integrator.predict(
        test_samples[FEATURES]
    )

    results.insert(
        0,
        "etiqueta_real",
        test_samples["label"].values
    )

    print("\n=== RESULTADOS DE INTEGRACION ===")

    print(
        results.round(3).to_string()
    )

    print("\n=== RESUMEN DE DETECCIONES ===")

    print(
        results["detection_status"].value_counts()
    )

    print("\nPrueba de integracion finalizada.")
