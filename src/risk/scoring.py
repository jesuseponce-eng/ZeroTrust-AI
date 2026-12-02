from typing import Any


# ==========================================================
# 1 RISK ENGINE
# ==========================================================

class RiskEngine:

    CRITICALITY_POINTS = {
        "low": 0,
        "medium": 5,
        "high": 10,
        "critical": 15
    }

    def evaluate(
        self,
        detection: dict[str, Any],
        features: dict[str, Any], 
        context: dict[str, Any],
        graph_context: dict[str, Any] | None = None
    ) -> dict[str, Any]:

        required_detection = [
            "rf_prediction",
            "if_prediction"
        ]

        required_features = [
            "failed_login_count",
            "denied_count",
            "unique_destinations",
            "db01_attempt_count"
        ]

        required_context = [
            "user_id",
            "src_device",
            "destination_asset",
            "asset_criticality",
            "access_authorized"
        ]

        for field in required_detection:
            if field not in detection:
                raise ValueError(
                    f"Falta el dato de deteccion: {field}"
                )

        for field in required_features:
            if field not in features:
                raise ValueError(
                    f"Falta la caracteristica: {field}"
                )

        for field in required_context:
            if field not in context:
                raise ValueError(
                    f"Falta el dato de contexto: {field}"
                )

        if detection["rf_prediction"] not in (0, 1):
            raise ValueError("Prediccion de RF no valida.")

        if detection["if_prediction"] not in (0, 1):
            raise ValueError("Prediccion de IF no valida.")

        if not isinstance(context["access_authorized"], bool):
            raise TypeError(
                "access_authorized debe ser True o False."
            )

        criticality = context["asset_criticality"].lower()

        if criticality not in self.CRITICALITY_POINTS:
            raise ValueError(
                "Nivel de criticidad no valido."
            )

        numeric_fields = required_features

        for field in numeric_fields:
            value = features[field]

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise ValueError(
                    f"Valor numerico no valido: {field}"
                )

        score = 0
        reasons = []

        # ======================================================
        # 2.1 Graph Context Risk Contribution
        # ======================================================

        if graph_context is not None:

            required_graph_fields = [
                "potential_reachable",
                "authorized_reachable",
                "critical_path_exposure",
                "critical_assets_reachable",
                "shortest_path_hops"
            ]

            for field in required_graph_fields:

                if field not in graph_context:
                    raise ValueError(
                        f"Falta el dato del grafo: {field}"
                    )

            if (
                not isinstance(graph_context["potential_reachable"], bool)
                or not isinstance(graph_context["authorized_reachable"], bool)
                or not isinstance(graph_context["critical_path_exposure"], bool)
            ):
                raise TypeError(
                    "Los indicadores del grafo deben ser booleanos."
                )

            critical_assets = graph_context["critical_assets_reachable"]

            if not isinstance(critical_assets, list):
                raise TypeError(
                    "critical_assets_reachable debe ser una lista."
                )

            if graph_context["critical_path_exposure"]:

                reasons.append(
                    "El dispositivo tiene una ruta potencial hacia "
                    "uno o mas activos criticos."
                )

                if critical_assets:

                    reasons.append(
                        "Activos criticos alcanzables: "
                        + ", ".join(critical_assets)
                    )

                if (
                    features["db01_attempt_count"] == 0
                    and "DB-01" in critical_assets
                ):

                    score += 10

                    reasons.append(
                        "Exposicion adicional a DB-01 mediante "
                        "la topologia de red."
                    )

            if (
                graph_context["potential_reachable"]
                and not graph_context["authorized_reachable"]
            ):

                reasons.append(
                    "Existe una ruta potencial, pero no una ruta "
                    "completamente autorizada hacia el destino."
                )



        if detection["rf_prediction"] == 1:
            score += 20
            reasons.append(
                "Random Forest detecto actividad sospechosa."
            )

        if detection["if_prediction"] == 1:
            score += 15
            reasons.append(
                "Isolation Forest detecto una anomalia."
            )

        if not context["access_authorized"]:
            score += 30
            reasons.append(
                "El acceso no esta autorizado."
            )

        criticality_points = self.CRITICALITY_POINTS[
            criticality
        ]

        if criticality_points > 0:
            score += criticality_points
            reasons.append(
                f"Activo con criticidad {criticality}."
            )

        db_attempts = features["db01_attempt_count"]

        if db_attempts > 0:

            if context["access_authorized"]:
                score += 5
                reasons.append(
                    "Se detectaron accesos autorizados a DB-01."
                )

            else:
                score += 15
                reasons.append(
                    "Se detectaron intentos no autorizados a DB-01."
                )

        if features["failed_login_count"] >= 5:
            score += 10
            reasons.append(
                "Se detectaron cinco o mas inicios de sesion fallidos."
            )

        if features["denied_count"] >= 5:
            score += 5
            reasons.append(
                "Se detectaron cinco o mas accesos denegados."
            )

        if features["unique_destinations"] >= 10:
            score += 5
            reasons.append(
                "Se detectaron diez o mas destinos diferentes."
            )

        score = min(score, 100)

        if score >= 70:
            risk_level = "CRITICO"

        elif score >= 40:
            risk_level = "ALTO"

        elif score >= 20:
            risk_level = "MEDIO"

        else:
            risk_level = "BAJO"

        if (
            not context["access_authorized"]
            and context["destination_asset"] == "DB-01"
        ):
            recommendation = (
                "Revisar inmediatamente y recomendar denegar "
                "el acceso no autorizado a DB-01."
            )

        elif risk_level in ("CRITICO", "ALTO"):
            recommendation = (
                "Priorizar la revision del administrador "
                "y evaluar medidas de contencion."
            )

        elif risk_level == "MEDIO":
            recommendation = (
                "Solicitar revision contextual del administrador."
            )

        else:
            recommendation = (
                "Continuar monitoreando la actividad."
            )

        requires_review = (
            score >= 20
            or detection["rf_prediction"] == 1
            or detection["if_prediction"] == 1
            or not context["access_authorized"]
        )

        return {
            "risk_score": score,
            "risk_level": risk_level,
            "requires_review": requires_review,
            "reasons": reasons,
            "recommendation": recommendation
        }


# ==========================================================
# 2 TEST SCENARIOS
# ==========================================================

if __name__ == "__main__":

    engine = RiskEngine()

    scenarios = [

        {
            "name": "Intento de acceso a DB-01",
            "detection": {
                "rf_prediction": 1,
                "if_prediction": 1
            },
            "features": {
                "failed_login_count": 12,
                "denied_count": 9,
                "unique_destinations": 3,
                "db01_attempt_count": 4
            },
            "context": {
                "user_id": "USR-EST-01",
                "src_device": "PC-EST-01",
                "destination_asset": "DB-01",
                "asset_criticality": "critical",
                "access_authorized": False
            }
        },

        {
            "name": "Mantenimiento autorizado",
            "detection": {
                "rf_prediction": 0,
                "if_prediction": 1
            },
            "features": {
                "failed_login_count": 0,
                "denied_count": 1,
                "unique_destinations": 8,
                "db01_attempt_count": 0
            },
            "context": {
                "user_id": "USR-ADMIN-01",
                "src_device": "PC-ADMIN-01",
                "destination_asset": "TEST-01",
                "asset_criticality": "medium",
                "access_authorized": True
            }
        },

        {
            "name": "Acceso habitual al portal",
            "detection": {
                "rf_prediction": 0,
                "if_prediction": 0
            },
            "features": {
                "failed_login_count": 0,
                "denied_count": 0,
                "unique_destinations": 2,
                "db01_attempt_count": 0
            },
            "context": {
                "user_id": "USR-EST-01",
                "src_device": "PC-EST-01",
                "destination_asset": "WEB-01",
                "asset_criticality": "low",
                "access_authorized": True
            }
        }
    ]

    print("\n=== EVALUACION DEL MOTOR DE RIESGO ===")

    for scenario in scenarios:

        result = engine.evaluate(
            scenario["detection"],
            scenario["features"],
            scenario["context"]
        )

        print("\n----------------------------------------")
        print("Escenario:", scenario["name"])
        print("Usuario:", scenario["context"]["user_id"])
        print("Dispositivo:", scenario["context"]["src_device"])
        print(
            "Destino:",
            scenario["context"]["destination_asset"]
        )
        print("Puntuacion de riesgo:", result["risk_score"])
        print("Nivel de riesgo:", result["risk_level"])
        print(
            "Requiere revision:",
            result["requires_review"]
        )

        print("\nMotivos:")

        if result["reasons"]:
            for reason in result["reasons"]:
                print("-", reason)
        else:
            print("- No se identificaron senales relevantes.")

        print("\nRecomendacion:")
        print(result["recommendation"])

    print("\nEvaluacion del motor finalizada.")
