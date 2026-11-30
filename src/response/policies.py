
from typing import Any


class ResponsePolicy:

    VALID_ACTIONS = {
        "DENY_ACCESS",
        "REVIEW",
        "MONITOR"
    }

    VALID_DECISIONS = {
        "APPROVE_ACTION",
        "REJECT_ACTION",
        "DEFER_ACTION"
    }

    def suggest_action(
        self,
        risk_result: dict[str, Any],
        context: dict[str, Any]
    ) -> str:

        required_risk_fields = [
            "risk_level",
            "requires_review"
        ]

        for field in required_risk_fields:
            if field not in risk_result:
                raise ValueError(
                    f"Falta el dato de riesgo: {field}"
                )

        if "access_authorized" not in context:
            raise ValueError(
                "Falta el dato de autorizacion del acceso."
            )

        if not isinstance(context["access_authorized"], bool):
            raise TypeError(
                "access_authorized debe ser True o False."
            )

        if not isinstance(risk_result["requires_review"], bool):
            raise TypeError(
                "requires_review debe ser True o False."
            )

        risk_level = risk_result["risk_level"]

        if risk_level not in (
            "BAJO",
            "MEDIO",
            "ALTO",
            "CRITICO"
        ):
            raise ValueError(
                "Nivel de riesgo no valido."
            )

        if not context["access_authorized"]:
            return "DENY_ACCESS"

        if (
            risk_level in ("ALTO", "CRITICO")
            or risk_level == "MEDIO"
            or risk_result["requires_review"]
        ):
            return "REVIEW"

        return "MONITOR"

    def resolve_decision(
        self,
        suggested_action: str,
        admin_decision: str
    ) -> str:

        if suggested_action not in self.VALID_ACTIONS:
            raise ValueError(
                "Accion recomendada no valida."
            )

        if admin_decision not in self.VALID_DECISIONS:
            raise ValueError(
                "Decision del administrador no valida."
            )

        if admin_decision == "DEFER_ACTION":
            return "AWAITING_MORE_INFORMATION"

        if admin_decision == "REJECT_ACTION":
            return "RECOMMENDATION_REJECTED_NO_ACCESS_CHANGE"

        if suggested_action == "DENY_ACCESS":
            return "SIMULATED_DENIAL_APPROVED"

        if suggested_action == "REVIEW":
            return "REVIEW_APPROVED"

        return "MONITORING_CONTINUED"
