
from pathlib import Path
import pandas as pd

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


# ==========================================================
# 2 LOADING DATASET
# ==========================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"No se encontro el dataset: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print("\n=== AUDITORIA DEL DATASET ===")

print("\nDimensiones:", df.shape)

print("\nColumnas:")
print(df.columns)


# ==========================================================
# 3 DATA VALIDATE
# ==========================================================

required_columns = FEATURES + [TARGET, "scenario_type"]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Faltan columnas: {missing}"
    )

print("\nValores faltantes:")
print(df[required_columns].isna().sum())

print("\nRegistros duplicados en todas las columnas:")
print(df.duplicated().sum())

print("\nRegistros duplicados en las features:")
print(df.duplicated(subset=FEATURES).sum())

#------
print("\n=== INVESTIGACION DE DUPLICADOS ===")

# Identify rows with the same features
duplicated_features = df[
    df.duplicated(subset=FEATURES, keep=False)
].copy()

print("Filas involucradas en duplicados:")
print(len(duplicated_features))

# Prove if the same features have different targets
label_variation = (
    duplicated_features
    .groupby(FEATURES)["label"]
    .nunique()
)

conflicting_groups = label_variation[label_variation > 1]

print("\nGrupos con características idénticas y etiquetas diferentes:")
print(len(conflicting_groups))

# Show examples of possible conflicts
if not conflicting_groups.empty:
    print("\nEjemplos:")
    print(
        duplicated_features[
            duplicated_features.set_index(FEATURES).index.isin(
                conflicting_groups.index
            )
        ][FEATURES + ["scenario_type", "label"]]
    )
else:
    print("No se encontraron etiquetas contradictorias.")


# ==========================================================
# 4 CLASS DISTRIBUTION
# ==========================================================

print("\n=== DISTRIBUCION DE ETIQUETAS ===")

print(df[TARGET].value_counts().sort_index())

print("\n=== TIPOS DE ESCENARIOS ===")

print(
    df.groupby(
        ["scenario_type", TARGET]
    ).size()
)


# ==========================================================
# 5 STADISTICS PER CLASS
# ==========================================================

print("\n=== ESTADISTICAS POR CLASE ===")

for label in sorted(df[TARGET].unique()): 

    subset = df[df[TARGET] == label]

    class_name = (
        "NORMAL" if label == 0 else "SOSPECHOSO"
    )

    print(f"\n--- {class_name} ---")

    print(
        subset[FEATURES].agg(
            ["min", "median", "max", "mean"]
        ).round(2)
    )


# ==========================================================
# 6 SCENARIO COMPARATION
# ==========================================================

print("\n=== PROMEDIOS POR ESCENARIO ===")

print(
    df.groupby("scenario_type")[FEATURES]
    .mean()
    .round(2)
)


# ==========================================================
# 7 VALIDATE GENERATOR RULES
# ==========================================================

print("\n=== VALIDACION DE REGLAS ===")

normal_db_attempts = df.loc[
    df[TARGET] == 0,
    "db01_attempt_count"
]

print(
    "Ventanas normales con intentos a DB-01:",
    (normal_db_attempts > 0).sum()
)

suspicious_db_attempts = df.loc[
    df[TARGET] == 1,
    "db01_attempt_count"
]

print(
    "Ventanas sospechosas con intentos a DB-01:",
    (suspicious_db_attempts > 0).sum()
)

print("\nAuditoria finalizada.")
