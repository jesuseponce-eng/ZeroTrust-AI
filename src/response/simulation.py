import csv
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4
from src.response.policies import ResponsePolicy


ALERT_FIELDS = [
    "alert_id",
    "scenario_id",
    "created_at",
    "user_id",
    "src_device",
    "destination_asset",
    "access_authorized",
    "risk_score",
    "risk_level",
    "requires_review",
    "rf_prediction",
    "if_prediction",
    "suggested_action",
    "recommendation",
    "reasons",
    "status",
    "admin_decision",
    "decision_at",
    "response_status",
    "simulated_restriction_active",
    "network_action_executed",
    "rollback_at"
]

AUDIT_FIELDS = [
    "timestamp",
    "alert_id",
    "event_type",
    "admin_decision",
    "status",
    "response_status",
    "details"
]


class ResponseSimulator:

    def __init__(
        self,
        storage_dir: Optional[Path] = None
    ):

        project_root = Path(__file__).resolve().parents[2]

        if storage_dir is None:
            storage_dir = project_root / "data" / "processed"

        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.alerts_file = self.storage_dir / "alerts.csv"
        self.audit_file = self.storage_dir / "audit_log.csv"

        self.policy = ResponsePolicy()

        self.alerts: dict[str, dict[str, Any]] = {}

        self.simulated_restrictions: dict[
            tuple[str, str], set[str]
        ] = {}
        self._load_existing_state()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        )
    
    # ==========================================================
    # 1.1 RESTORE PREVIOUS SIMULATION STATE
    # ==========================================================

    @staticmethod
    def _parse_bool(value: Any) -> bool:

        if isinstance(value, bool):
            return value

        return str(value).strip().lower() in (
            "true",
            "1",
            "yes"
        )


    def _load_existing_state(self) -> None:

        if not self.alerts_file.exists():
            return

        with open(
            self.alerts_file,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                alert_id = row.get("alert_id")

                if not alert_id:
                    continue

                try:
                    reasons = json.loads(
                        row.get("reasons") or "[]"
                    )
                except json.JSONDecodeError:
                    reasons = []

                row["reasons"] = reasons

                try:
                    row["risk_score"] = float(
                        row.get("risk_score") or 0
                    )
                except (TypeError, ValueError):
                    row["risk_score"] = 0.0

                for field in (
                    "access_authorized",
                    "requires_review",
                    "simulated_restriction_active",
                    "network_action_executed"
                ):
                    row[field] = self._parse_bool(
                        row.get(field, False)
                    )

                self.alerts[alert_id] = row

                if row["simulated_restriction_active"]:

                    restriction_key = (
                        row["src_device"],
                        row["destination_asset"]
                    )

                    self.simulated_restrictions.setdefault(
                        restriction_key,
                        set()
                    ).add(alert_id)

        print(
            "\nAlertas anteriores recuperadas:",
            len(self.alerts)
        )

    def create_alert(
        self,
        risk_result: dict[str, Any],
        context: dict[str, Any],
        detection: Optional[dict[str, Any]] = None,
        scenario_id: Optional[str] = None
    ) -> dict[str, Any]:

        required_context = [
            "user_id",
            "src_device",
            "destination_asset",
            "access_authorized"
        ]

        required_risk = [
            "risk_score",
            "risk_level",
            "requires_review",
            "reasons",
            "recommendation"
        ]

        for field in required_context:
            if field not in context:
                raise ValueError(
                    f"Falta el dato de contexto: {field}"
                )

        for field in required_risk:
            if field not in risk_result:
                raise ValueError(
                    f"Falta el resultado de riesgo: {field}"
                )

        if not isinstance(context["access_authorized"], bool):
            raise TypeError(
                "access_authorized debe ser True o False."
            )

        if (
            isinstance(risk_result["risk_score"], bool)
            or not isinstance(risk_result["risk_score"], (int, float))
            or not 0 <= risk_result["risk_score"] <= 100
        ):
            raise ValueError(
                "La puntuacion de riesgo debe estar entre 0 y 100."
            )

        if not isinstance(risk_result["reasons"], list):
            raise TypeError(
                "reasons debe ser una lista."
            )

        if detection is None:
            detection = {}

        suggested_action = self.policy.suggest_action(
            risk_result,
            context
        )

        alert_id = f"ZTA-{uuid4().hex[:8].upper()}"

        alert = {
            "alert_id": alert_id,
            "scenario_id": scenario_id or "",
            "created_at": self._timestamp(),

            "user_id": context["user_id"],
            "src_device": context["src_device"],
            "destination_asset": context["destination_asset"],
            "access_authorized": context["access_authorized"],

            "risk_score": risk_result["risk_score"],
            "risk_level": risk_result["risk_level"],
            "requires_review": risk_result["requires_review"],

            "rf_prediction": detection.get(
                "rf_prediction",
                "NO_DISPONIBLE"
            ),

            "if_prediction": detection.get(
                "if_prediction",
                "NO_DISPONIBLE"
            ),

            "suggested_action": suggested_action,
            "recommendation": risk_result["recommendation"],
            "reasons": risk_result["reasons"].copy(),

            "status": "PENDING",
            "admin_decision": "PENDING",
            "decision_at": "",
            "response_status": "AWAITING_ADMIN_DECISION",

            "simulated_restriction_active": False,

            "network_action_executed": False,

            "rollback_at": ""
        }

        self.alerts[alert_id] = alert

        self._save_alert(alert)

        self._append_audit_event(
            alert,
            "ALERT_CREATED",
            {
                "suggested_action": suggested_action,
                "risk_score": risk_result["risk_score"]
            }
        )

        return deepcopy(alert)

    def process_decision(
        self,
        alert_id: str,
        admin_decision: str
    ) -> dict[str, Any]:

        if alert_id not in self.alerts:
            raise KeyError(
                "No se encontro la alerta solicitada."
            )

        alert = self.alerts[alert_id]

        if alert["status"] not in ("PENDING", "DEFERRED"):
            raise ValueError(
                "Esta alerta ya tiene una decision final."
            )

        response_status = self.policy.resolve_decision(
            alert["suggested_action"],
            admin_decision
        )

        if (
            admin_decision == "APPROVE_ACTION"
            and alert["suggested_action"] == "DENY_ACCESS"
        ):

            restriction_key = (
                alert["src_device"],
                alert["destination_asset"]
            )

            self.simulated_restrictions.setdefault(
                restriction_key,
                set()
            ).add(alert_id)

            alert["simulated_restriction_active"] = True

        alert["admin_decision"] = admin_decision
        alert["decision_at"] = self._timestamp()
        alert["response_status"] = response_status

        if admin_decision == "DEFER_ACTION":
            alert["status"] = "DEFERRED"
        else:
            alert["status"] = "RESOLVED"

        # No action is ever executed on a real network.
        alert["network_action_executed"] = False

        self._save_alert(alert)

        self._append_audit_event(
            alert,
            "ADMIN_DECISION_RECORDED",
            {
                "suggested_action": alert["suggested_action"],
                "admin_decision": admin_decision,
                "simulated_restriction_active":
                    alert["simulated_restriction_active"],
                "network_action_executed": False
            }
        )

        return deepcopy(alert)

    def rollback(
        self,
        alert_id: str
    ) -> dict[str, Any]:

        if alert_id not in self.alerts:
            raise KeyError(
                "No se encontro la alerta solicitada."
            )

        alert = self.alerts[alert_id]

        if not alert["simulated_restriction_active"]:
            raise ValueError(
                "No existe una restriccion simulada que revertir."
            )

        restriction_key = (
            alert["src_device"],
            alert["destination_asset"]
        )

        active_alerts = self.simulated_restrictions.get(
            restriction_key,
            set()
        )

        active_alerts.discard(alert_id)

        if not active_alerts:
            self.simulated_restrictions.pop(
                restriction_key,
                None
            )

        alert["simulated_restriction_active"] = False
        alert["status"] = "ROLLED_BACK"
        alert["response_status"] = "SIMULATED_RESTRICTION_REVERTED"
        alert["rollback_at"] = self._timestamp()

        self._save_alert(alert)

        self._append_audit_event(
            alert,
            "ROLLBACK_EXECUTED",
            {
                "src_device": alert["src_device"],
                "destination_asset": alert["destination_asset"],
                "network_action_executed": False
            }
        )

        return deepcopy(alert)

    def is_access_restricted(
        self,
        src_device: str,
        destination_asset: str
    ) -> bool:

        restriction_key = (
            src_device,
            destination_asset
        )

        return bool(
            self.simulated_restrictions.get(
                restriction_key,
                set()
            )
        )

    def _save_alert(
        self,
        alert: dict[str, Any]
    ) -> None:

        row = {
            field: alert.get(field, "")
            for field in ALERT_FIELDS
        }

        row["reasons"] = json.dumps(
            alert["reasons"],
            ensure_ascii=False
        )

        existing_rows = []

        if self.alerts_file.exists():
            with open(
                self.alerts_file,
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                existing_rows = list(
                    csv.DictReader(file)
                )

        alert_found = False

        for index, existing_row in enumerate(existing_rows):

            if existing_row["alert_id"] == alert["alert_id"]:
                existing_rows[index] = row
                alert_found = True
                break

        if not alert_found:
            existing_rows.append(row)

        with open(
            self.alerts_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=ALERT_FIELDS
            )

            writer.writeheader()
            writer.writerows(existing_rows)

    def _append_audit_event(
        self,
        alert: dict[str, Any],
        event_type: str,
        details: dict[str, Any]
    ) -> None:

        file_exists = self.audit_file.exists()

        with open(
            self.audit_file,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=AUDIT_FIELDS
            )

            if not file_exists:
                writer.writeheader()

            writer.writerow({
                "timestamp": self._timestamp(),
                "alert_id": alert["alert_id"],
                "event_type": event_type,
                "admin_decision": alert["admin_decision"],
                "status": alert["status"],
                "response_status": alert["response_status"],
                "details": json.dumps(
                    details,
                    ensure_ascii=False
                )
            })


def run_demo() -> None:

    from src.risk.scoring import RiskEngine

    engine = RiskEngine()
    simulator = ResponseSimulator()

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
            },

            "admin_decision": "APPROVE_ACTION"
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
            },

            "admin_decision": "DEFER_ACTION"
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
            },

            "admin_decision": "APPROVE_ACTION"
        }
    ]

    created_alerts = {}

    print("\n=== SIMULACION DE RESPUESTA ZERO TRUST ===")

    for scenario in scenarios:

        risk_result = engine.evaluate(
            scenario["detection"],
            scenario["features"],
            scenario["context"]
        )

        alert = simulator.create_alert(
            risk_result,
            scenario["context"],
            scenario["detection"]
        )

        created_alerts[scenario["name"]] = alert

        print("\n----------------------------------------")
        print("Escenario:", scenario["name"])
        print("Alerta:", alert["alert_id"])
        print("Usuario:", alert["user_id"])
        print("Dispositivo:", alert["src_device"])
        print("Destino:", alert["destination_asset"])
        print("Riesgo:", alert["risk_level"])
        print("Puntuacion:", alert["risk_score"])
        print("Accion recomendada:", alert["suggested_action"])

        print("\nMotivos:")

        if alert["reasons"]:
            for reason in alert["reasons"]:
                print("-", reason)
        else:
            print("- No se identificaron senales relevantes.")

        print("\nRecomendacion:")
        print(alert["recommendation"])

        admin_decision = scenario["admin_decision"]

        print("\nDecision del administrador (simulada):")
        print(admin_decision)

        updated_alert = simulator.process_decision(
            alert["alert_id"],
            admin_decision
        )

        print("Estado:", updated_alert["status"])
        print("Resultado:", updated_alert["response_status"])
        print(
            "Accion sobre una red real:",
            updated_alert["network_action_executed"]
        )

        if updated_alert["simulated_restriction_active"]:
            print(
                "Restriccion simulada activa:",
                simulator.is_access_restricted(
                    alert["src_device"],
                    alert["destination_asset"]
                )
            )

    db_alert = created_alerts["Intento de acceso a DB-01"]

    print("\n----------------------------------------")
    print("=== DEMOSTRACION DE ROLLBACK ===")

    rollback_result = simulator.rollback(
        db_alert["alert_id"]
    )

    print("Alerta:", rollback_result["alert_id"])
    print("Nuevo estado:", rollback_result["status"])
    print("Resultado:", rollback_result["response_status"])
    print(
        "Restriccion simulada activa:",
        simulator.is_access_restricted(
            db_alert["src_device"],
            db_alert["destination_asset"]
        )
    )

    print("\n=== SIMULACION FINALIZADA ===")
    print("Alertas guardadas en:", simulator.alerts_file)
    print("Bitacora guardada en:", simulator.audit_file)


if __name__ == "__main__":
    run_demo()
