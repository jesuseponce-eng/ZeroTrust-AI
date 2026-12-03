import numpy as np
import pandas as pd


# ==========================================================
# 1 RULE CONFIGURATION
# ==========================================================

FEATURES = [
    "failed_login_count",
    "connection_count",
    "unique_destinations",
    "unique_ports",
    "denied_count",
    "db01_attempt_count"
]

RULE_THRESHOLDS = {
    "brute_force": {
        "feature": "failed_login_count",
        "operator": ">=",
        "threshold": 5
    },
    "multiple_denied_access": {
        "feature": "denied_count",
        "operator": ">=",
        "threshold": 5
    },
    "destination_scan": {
        "feature": "unique_destinations",
        "operator": ">=",
        "threshold": 9
    },
    "port_scan": {
        "feature": "unique_ports",
        "operator": ">=",
        "threshold": 13
    },
    "database_access_attempt": {
        "feature": "db01_attempt_count",
        "operator": ">=",
        "threshold": 1
    }
}


# ==========================================================
# 2 RULE-BASED DETECTOR
# ==========================================================

class RuleBasedDetector:

    def __init__(self):
        self.rules = RULE_THRESHOLDS


    def validate_input(self, data):

        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "La entrada debe ser un DataFrame de pandas."
            )

        missing_features = [
            feature
            for feature in FEATURES
            if feature not in data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Faltan caracteristicas: {missing_features}"
            )

        X = data[FEATURES].copy()

        for column in FEATURES:

            X[column] = pd.to_numeric(
                X[column],
                errors="coerce"
            )

        if X.isna().any().any():
            raise ValueError(
                "Existen valores faltantes o no numericos."
            )

        if (X < 0).any().any():
            raise ValueError(
                "Las caracteristicas no pueden ser negativas."
            )

        return X


    def evaluate_rules(self, data):

        X = self.validate_input(data)

        results = pd.DataFrame(index=X.index)

        for rule_name, rule in self.rules.items():

            feature = rule["feature"]
            threshold = rule["threshold"]

            if rule["operator"] == ">=":

                results[rule_name] = (
                    X[feature] >= threshold
                )

            else:

                raise ValueError(
                    f"Operador no soportado: {rule['operator']}"
                )

        return results


    def decision_function(self, data):

        rule_results = self.evaluate_rules(data)

        return rule_results.sum(axis=1).to_numpy(dtype=int)


    def predict(self, data):

        rule_scores = self.decision_function(data)

        predictions = np.where(
            rule_scores > 0,
            1,
            0
        )

        return predictions


    def explain(self, data):

        rule_results = self.evaluate_rules(data)

        explanations = []

        for index, row in rule_results.iterrows():

            triggered_rules = [
                rule_name
                for rule_name, triggered in row.items()
                if triggered
            ]

            explanations.append({
                "index": index,
                "rule_count": len(triggered_rules),
                "triggered_rules": ", ".join(triggered_rules),
                "prediction": int(len(triggered_rules) > 0)
            })

        return pd.DataFrame(explanations)


# ==========================================================
# 3 RULE-BASED DETECTOR TEST
# ==========================================================

if __name__ == "__main__":

    detector = RuleBasedDetector()

    test_data = pd.DataFrame([
        {
            "failed_login_count": 0,
            "connection_count": 8,
            "unique_destinations": 2,
            "unique_ports": 3,
            "denied_count": 0,
            "db01_attempt_count": 0
        },
        {
            "failed_login_count": 10,
            "connection_count": 20,
            "unique_destinations": 3,
            "unique_ports": 4,
            "denied_count": 8,
            "db01_attempt_count": 0
        },
        {
            "failed_login_count": 1,
            "connection_count": 35,
            "unique_destinations": 12,
            "unique_ports": 16,
            "denied_count": 4,
            "db01_attempt_count": 0
        }
    ])

    predictions = detector.predict(test_data)

    explanations = detector.explain(test_data)

    print("\n=== PRUEBA DEL IDS BASADO EN REGLAS ===")

    for index, prediction in enumerate(predictions):

        status = (
            "SOSPECHOSO"
            if prediction == 1
            else "NORMAL"
        )

        print(f"\nEscenario {index + 1}")
        print("Clasificacion:", status)

        print(
            "Reglas activadas:",
            explanations.iloc[index]["triggered_rules"]
            or "Ninguna"
        )

    print("\nPrueba del detector basada en reglas finalizada.")
