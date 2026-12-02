
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


# ==========================================================
# 1 Project Configuration
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "supervised"
    / "artifacts"
    / "random_forest.joblib"
)

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "synthetic_training_windows.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

OUTPUT_PATH = OUTPUT_DIR / "shap_explanations.csv"

FEATURES = [
    "failed_login_count",
    "connection_count",
    "unique_destinations",
    "unique_ports",
    "denied_count",
    "db01_attempt_count"
]

TARGET = "label"


# ==========================================================
# 2 Extract Predictive Model
# ==========================================================

def extract_predictive_model(artifact):
    """Extract the trained estimator from a saved artifact."""

    if hasattr(artifact, "predict"):
        return artifact

    if isinstance(artifact, dict):

        if "model" in artifact:
            model = artifact["model"]

            if hasattr(model, "predict"):
                return model

    raise TypeError(
        "No se encontro un estimador compatible "
        "dentro del artefacto del modelo."
    )


# ==========================================================
# 3 Load Model and Dataset
# ==========================================================

def load_resources():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el modelo: {MODEL_PATH}"
        )

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el dataset: {DATASET_PATH}"
        )

    # ==========================================================
    # 3.1 Load Trained Model Artifact
    # ==========================================================

    artifact = joblib.load(MODEL_PATH)

    print("\nTipo de archivo cargado:", type(artifact))

    if isinstance(artifact, dict):

        print("\nClaves disponibles en el artefacto:")

        for key, value in artifact.items():
            print(f"- {key}: {type(value)}")

    model = extract_predictive_model(artifact)

    print("\nModelo cargado correctamente:", type(model))

    # ==========================================================
    # 3.2 Validate Model Features
    # ==========================================================

    artifact_features = (
        artifact.get("features")
        if isinstance(artifact, dict)
        else None
    )

    if artifact_features is not None:

        if list(artifact_features) != FEATURES:
            raise ValueError(
                "Las características del artefacto "
                "no coinciden con FEATURES."
            )

    # ==========================================================
    # 3.3 Load Dataset
    # ==========================================================

    df = pd.read_csv(DATASET_PATH)

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Faltan columnas en el dataset: {missing_columns}"
        )

    print("\nDataset cargado correctamente.")
    print("Registros disponibles:", len(df))

    return model, df


# ==========================================================
# 4 Select a Suspicious Sample
# ==========================================================

def select_sample(df):

    suspicious_samples = df[
        df[TARGET] == 1
    ]

    if suspicious_samples.empty:
        raise ValueError(
            "No existen ventanas sospechosas en el dataset."
        )

    sample = suspicious_samples.iloc[[0]][FEATURES]

    print("\nMuestra seleccionada correctamente.")

    return sample


# ==========================================================
# 5 Calculate SHAP Values
# ==========================================================

def calculate_shap_values(model, sample):

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(sample)

    class_index = list(model.classes_).index(1)

    # ==========================================================
    # 5.1 Handle SHAP Output Formats
    # ==========================================================

    if isinstance(shap_values, list):

        selected_values = np.asarray(
            shap_values[class_index]
        )[0]

    else:

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:

            # Supports both common 3D SHAP layouts.
            if shap_values.shape[1] == len(FEATURES):

                selected_values = shap_values[
                    0, :, class_index
                ]

            elif shap_values.shape[2] == len(FEATURES):

                selected_values = shap_values[
                    0, class_index, :
                ]

            else:

                raise ValueError(
                    "No se pudo identificar el eje "
                    "de las caracteristicas en SHAP."
                )

        elif shap_values.ndim == 2:

            selected_values = shap_values[0]

        else:

            raise ValueError(
                "Formato de valores SHAP no reconocido."
            )

    # ==========================================================
    # 5.2 Extract Base Value
    # ==========================================================

    base_values = np.asarray(
        explainer.expected_value
    )

    if base_values.ndim == 0:

        base_value = float(base_values)

    else:

        base_value = float(
            base_values[class_index]
        )

    if len(selected_values) != len(FEATURES):
        raise ValueError(
            "La cantidad de valores SHAP no coincide "
            "con la cantidad de caracteristicas."
        )

    return selected_values, base_value


# ==========================================================
# 6 Build Explanation DataFrame
# ==========================================================

def build_explanation(sample, shap_values):

    explanation = pd.DataFrame({
        "feature": FEATURES,
        "feature_value": sample.iloc[0].values,
        "shap_value": shap_values
    })

    explanation["absolute_shap"] = (
        explanation["shap_value"].abs()
    )

    explanation["contribution"] = np.where(
        explanation["shap_value"] > 0,
        "INCREASES_SUSPICIOUS_CLASS",
        np.where(
            explanation["shap_value"] < 0,
            "DECREASES_SUSPICIOUS_CLASS",
            "NO_CONTRIBUTION"
        )
    )

    explanation = explanation.sort_values(
        by="absolute_shap",
        ascending=False
    )

    return explanation


# ==========================================================
# 7 Main Execution
# ==========================================================

if __name__ == "__main__":

    print("\n=== EXPLICABILIDAD CON SHAP ===")

    # ==========================================================
    # 7.1 Load Resources
    # ==========================================================

    model, df = load_resources()

    # ==========================================================
    # 7.2 Select Sample
    # ==========================================================

    sample = select_sample(df)

    # ==========================================================
    # 7.3 Generate Model Prediction
    # ==========================================================

    prediction = model.predict(sample)[0]

    class_index = list(model.classes_).index(1)

    suspicious_probability = model.predict_proba(
        sample
    )[0][class_index]

    # ==========================================================
    # 7.4 Calculate SHAP Explanation
    # ==========================================================

    shap_values, base_value = calculate_shap_values(
        model,
        sample
    )

    explanation = build_explanation(
        sample,
        shap_values
    )

    # ==========================================================
    # 7.5 Save Explanation
    # ==========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    explanation.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # ==========================================================
    # 7.6 Display Results
    # ==========================================================

    print("\n=== RESULTADOS DEL MODELO ===")

    print("Prediccion del modelo:", prediction)

    print(
        "Probabilidad estimada de clase sospechosa:",
        round(float(suspicious_probability), 4)
    )

    print(
        "Valor base SHAP:",
        round(base_value, 4)
    )

    print("\n=== CONTRIBUCIONES SHAP ===")

    for _, row in explanation.iterrows():

        print(
            f"- {row['feature']}: "
            f"valor={row['feature_value']}, "
            f"SHAP={row['shap_value']:.4f}, "
            f"contribucion={row['contribution']}"
        )

    print("\nExplicacion guardada en:")
    print(OUTPUT_PATH)

    print("\nAnalisis SHAP finalizado.")
