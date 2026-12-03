from pathlib import Path
import sys
import altair as alt
import pandas as pd
import streamlit as st
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.response.simulation import ResponseSimulator
from src.graph.construction import AcademicNetworkGraph
from src.graph.analysis import NetworkGraphAnalyzer


# ==========================================================
# 1 PROJECT CONFIGURATION
# ==========================================================

EVALUATION_DIR = (
    PROJECT_ROOT
    / "reports"
    / "evaluation"
)

METRICS_PATH = EVALUATION_DIR / "comparison_metrics.csv"
PREDICTIONS_PATH = EVALUATION_DIR / "window_predictions.csv"
ROUTES_PATH = EVALUATION_DIR / "route_containment_comparison.csv"

SHAP_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "shap_explanations.csv"
)


# ==========================================================
# 2 STREAMLIT CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="ZeroTrust-AI Dashboard",
    page_icon="🛡️",
    layout="wide"
)


# ==========================================================
# 3 LOAD DATA AND SIMULATION COMPONENTS
# ==========================================================

@st.cache_data
def load_csv(file_path):

    path = Path(file_path)

    if not path.exists():
        return None

    return pd.read_csv(path)


@st.cache_resource
def load_graph_analyzer():

    network_builder = AcademicNetworkGraph()

    graph = network_builder.build()

    return NetworkGraphAnalyzer(graph)


def refresh_data():

    st.cache_data.clear()


def parse_bool(value):

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in (
        "true",
        "1",
        "yes"
    )


metrics_df = load_csv(METRICS_PATH)
predictions_df = load_csv(PREDICTIONS_PATH)
routes_df = load_csv(ROUTES_PATH)
shap_df = load_csv(SHAP_PATH)

if "response_simulator" not in st.session_state:

    st.session_state["response_simulator"] = (
        ResponseSimulator()
    )

simulator = st.session_state["response_simulator"]

graph_analyzer = load_graph_analyzer()


# ==========================================================
# 4 SIDEBAR
# ==========================================================

st.sidebar.title("🛡️ ZeroTrust-AI")

st.sidebar.caption(
    "Sistema académico de detección contextual "
    "y respuesta simulada."
)

st.sidebar.divider()

st.sidebar.subheader("Fuentes de información")

file_status = {
    "Métricas experimentales": metrics_df,
    "Predicciones": predictions_df,
    "Contención experimental": routes_df,
    "Explicabilidad SHAP": shap_df
}

for file_name, data in file_status.items():

    if data is not None:
        st.sidebar.success(f"{file_name}: disponible")
    else:
        st.sidebar.warning(f"{file_name}: pendiente")

st.sidebar.metric(
    "Alertas registradas",
    len(simulator.alerts)
)

if st.sidebar.button(
    "Actualizar información",
    use_container_width=True
):
    refresh_data()
    st.rerun()


# ==========================================================
# 5 DASHBOARD HEADER
# ==========================================================

st.title("🛡️ ZeroTrust-AI")

st.subheader(
    "Detección contextual de amenazas en redes académicas"
)

st.caption(
    "Prototipo experimental con datos sintéticos, "
    "análisis de grafos y respuesta supervisada simulada."
)

st.warning(
    "Este dashboard representa un entorno académico simulado. "
    "No monitorea ni bloquea una red real."
)


# ==========================================================
# 6 DASHBOARD TABS
# ==========================================================

(
    overview_tab,
    alerts_tab,
    response_tab,
    graph_tab,
    shap_tab
) = st.tabs([
    "Resumen",
    "Alertas",
    "Respuesta humana",
    "Grafo y contención",
    "Explicabilidad SHAP"
])


# ==========================================================
# 7 OVERVIEW TAB
# ==========================================================

with overview_tab:

    st.header("Resumen del sistema")

    if metrics_df is None:

        st.info(
            "No existen métricas. Ejecuta primero "
            "la comparación experimental."
        )

    else:

        required_columns = [
            "method",
            "precision",
            "recall",
            "f1_score",
            "false_positives"
        ]

        missing = [
            col for col in required_columns
            if col not in metrics_df.columns
        ]

        if missing:

            st.error(
                f"Faltan columnas en las métricas: {missing}"
            )

        else:

            best_f1 = metrics_df.loc[
                metrics_df["f1_score"].idxmax()
            ]

            total_samples = int(
                metrics_df["test_samples"].iloc[0]
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Ventanas evaluadas",
                total_samples
            )

            col2.metric(
                "Métodos comparados",
                len(metrics_df)
            )

            col3.metric(
                "Mayor F1 observado",
                f"{best_f1['f1_score']:.3f}"
            )

            complete_method = metrics_df[
                metrics_df["method"]
                == "C_ZEROTRUST_AI_COMPLETE"
            ]

            complete_false_positives = (
                int(complete_method["false_positives"].iloc[0])
                if not complete_method.empty
                else 0
            )

            col4.metric(
                "Falsos positivos (ML + grafo)",
                complete_false_positives
            )

            st.divider()

            st.subheader("Comparación de métodos")

            chart_columns = [
                "precision",
                "recall",
                "f1_score",
                "pr_auc_average_precision"
            ]

            available_chart_columns = [
                col for col in chart_columns
                if col in metrics_df.columns
            ]

            if available_chart_columns:

                chart_data = metrics_df[
                    ["method"] + available_chart_columns
                ].melt(
                    id_vars="method",
                    var_name="metric",
                    value_name="value"
                )

                chart = (
                    alt.Chart(chart_data)
                    .mark_bar()
                    .encode(
                        x=alt.X(
                            "method:N",
                            title="Método de detección",
                            axis=alt.Axis(labelAngle=-15)
                        ),
                        y=alt.Y(
                            "value:Q",
                            title="Puntuación",
                            scale=alt.Scale(domain=[0, 1])
                        ),
                        xOffset="metric:N",
                        color=alt.Color(
                            "metric:N",
                            title="Métrica"
                        ),
                        tooltip=[
                            alt.Tooltip(
                                "method:N",
                                title="Método"
                            ),
                            alt.Tooltip(
                                "metric:N",
                                title="Métrica"
                            ),
                            alt.Tooltip(
                                "value:Q",
                                title="Valor",
                                format=".4f"
                            )
                        ]
                    )
                    .properties(height=420)
                )

                st.altair_chart(
                    chart,
                    use_container_width=True
                )

            st.subheader("Tabla de métricas")

            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Descargar métricas CSV",
                data=metrics_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="comparison_metrics.csv",
                mime="text/csv"
            )

            st.caption(
                "Los resultados describen únicamente el conjunto "
                "sintético y la configuración experimental actual."
            )


# ==========================================================
# 8 ALERTS TAB
# ==========================================================

with alerts_tab:

    st.header("Eventos y alertas")

    if predictions_df is None or predictions_df.empty:

        st.info(
            "No existen predicciones disponibles. "
            "Ejecuta primero la evaluación experimental."
        )

    else:

        if "requires_review" in predictions_df.columns:

            review_mask = predictions_df[
                "requires_review"
            ].apply(parse_bool)

            review_df = predictions_df[
                review_mask
            ].copy()

        else:

            review_df = predictions_df[
                predictions_df["risk_prediction"] == 1
            ].copy()

        st.metric(
            "Eventos que requieren revisión",
            len(review_df)
        )

        if not review_df.empty:

            if "risk_level" in review_df.columns:

                levels = sorted(
                    review_df["risk_level"]
                    .dropna()
                    .astype(str)
                    .unique()
                )

                selected_level = st.selectbox(
                    "Filtrar por nivel de riesgo",
                    ["TODOS"] + levels
                )

                if selected_level != "TODOS":

                    review_df = review_df[
                        review_df["risk_level"]
                        == selected_level
                    ]

            if "risk_score" in review_df.columns:

                review_df = review_df.sort_values(
                    by="risk_score",
                    ascending=False
                )

            display_columns = [
                "scenario_id",
                "source_user",
                "source_device",
                "destination_asset",
                "risk_score",
                "risk_level",
                "recommendation"
            ]

            available_columns = [
                col for col in display_columns
                if col in review_df.columns
            ]

            st.dataframe(
                review_df[available_columns],
                use_container_width=True,
                hide_index=True
            )

        st.divider()


        st.subheader("Generar alerta para revisión humana")

        if "scenario_id" not in predictions_df.columns:

            st.error(
                "El archivo de predicciones no contiene scenario_id."
            )

        else:

            scenario_options = (
                predictions_df["scenario_id"]
                .astype(str)
                .tolist()
            )

            selected_scenario = st.selectbox(
                "Seleccionar escenario",
                scenario_options,
                key="selected_scenario"
            )

            selected_event = predictions_df.loc[
                predictions_df["scenario_id"].astype(str)
                == selected_scenario
            ].iloc[0]

            col1, col2 = st.columns(2)

            with col1:

                st.write("**Identidad y dispositivo**")

                st.write(
                    "Usuario:",
                    selected_event["source_user"]
                )

                st.write(
                    "Dispositivo:",
                    selected_event["source_device"]
                )

                st.write(
                    "Destino:",
                    selected_event["destination_asset"]
                )

                st.write(
                    "Acceso autorizado:",
                    parse_bool(
                        selected_event["access_authorized"]
                    )
                )

            with col2:

                st.write("**Evaluación contextual**")

                st.metric(
                    "Puntuación de riesgo",
                    int(selected_event["risk_score"])
                )

                st.write(
                    "Nivel:",
                    selected_event["risk_level"]
                )

                st.write(
                    "Requiere revisión:",
                    parse_bool(
                        selected_event["requires_review"]
                    )
                )

            st.write("**Motivos del riesgo**")

            reason_text = str(
                selected_event.get("risk_reasons", "")
            )

            if reason_text and reason_text.lower() != "nan":

                for reason in reason_text.split(" | "):
                    st.write("-", reason)

            else:

                st.write("No se registraron motivos adicionales.")

            st.write("**Recomendación**")

            st.info(
                str(selected_event["recommendation"])
            )


            existing_alert = next(
                (
                    alert
                    for alert in simulator.alerts.values()
                    if str(alert.get("scenario_id", ""))
                    == selected_scenario
                ),
                None
            )

            if existing_alert is not None:

                st.success(
                    "Este escenario ya tiene una alerta registrada."
                )

                st.write(
                    "ID de alerta:",
                    existing_alert["alert_id"]
                )

                st.write(
                    "Estado:",
                    existing_alert["status"]
                )

            else:

                if st.button(
                    "Crear alerta para el administrador",
                    type="primary",
                    use_container_width=True
                ):

                    context = {
                        "user_id": str(
                            selected_event["source_user"]
                        ),
                        "src_device": str(
                            selected_event["source_device"]
                        ),
                        "destination_asset": str(
                            selected_event["destination_asset"]
                        ),
                        "access_authorized": parse_bool(
                            selected_event["access_authorized"]
                        )
                    }

                    reasons = (
                        reason_text.split(" | ")
                        if reason_text
                        and reason_text.lower() != "nan"
                        else []
                    )

                    risk_result = {
                        "risk_score": float(
                            selected_event["risk_score"]
                        ),
                        "risk_level": str(
                            selected_event["risk_level"]
                        ),
                        "requires_review": parse_bool(
                            selected_event["requires_review"]
                        ),
                        "reasons": reasons,
                        "recommendation": str(
                            selected_event["recommendation"]
                        )
                    }

                    detection = {
                        "rf_prediction": int(
                            selected_event["rf_prediction"]
                        ),
                        "if_prediction": int(
                            selected_event["if_prediction"]
                        )
                    }

                    alert = simulator.create_alert(
                        risk_result=risk_result,
                        context=context,
                        detection=detection,
                        scenario_id=selected_scenario
                    )

                    st.success(
                        f"Alerta creada correctamente: "
                        f"{alert['alert_id']}"
                    )

                    st.rerun()


# ==========================================================
# 9 HUMAN RESPONSE TAB
# ==========================================================

with response_tab:

    st.header("Centro de respuesta supervisada")

    st.write(
        "El administrador revisa la alerta y decide "
        "si aprueba, rechaza o pospone la acción recomendada."
    )

    alert_options = list(
        simulator.alerts.keys()
    )

    if not alert_options:

        st.info(
            "Todavía no existen alertas. "
            "Selecciona un escenario en la pestaña Alertas "
            "y genera una alerta."
        )

    else:

        selected_alert_id = st.selectbox(
            "Seleccionar alerta",
            alert_options,
            format_func=lambda alert_id: (
                f"{alert_id} | "
                f"{simulator.alerts[alert_id]['destination_asset']} | "
                f"{simulator.alerts[alert_id]['risk_level']} | "
                f"{simulator.alerts[alert_id]['status']}"
            ),
            key="response_alert_selector"
        )

        alert = simulator.alerts[selected_alert_id]

        st.divider()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Riesgo",
            alert["risk_level"]
        )

        col2.metric(
            "Puntuación",
            round(float(alert["risk_score"]), 1)
        )

        col3.metric(
            "Estado",
            alert["status"]
        )

        st.subheader("Información del incidente")

        st.write(
            f"**Usuario:** {alert['user_id']}"
        )

        st.write(
            f"**Dispositivo:** {alert['src_device']}"
        )

        st.write(
            f"**Destino:** {alert['destination_asset']}"
        )

        st.write(
            f"**Acceso autorizado:** "
            f"{alert['access_authorized']}"
        )

        st.write(
            f"**Acción recomendada:** "
            f"{alert['suggested_action']}"
        )

        st.info(
            alert["recommendation"]
        )

        st.write("**Motivos registrados:**")

        for reason in alert["reasons"]:

            st.write("-", reason)

        st.divider()


        if alert["status"] in ("PENDING", "DEFERRED"):

            st.subheader("Decisión del administrador")

            decision_labels = {
                "APROBAR ACCIÓN": "APPROVE_ACTION",
                "RECHAZAR ACCIÓN": "REJECT_ACTION",
                "POSPONER DECISIÓN": "DEFER_ACTION"
            }

            selected_decision_label = st.radio(
                "Selecciona una decisión",
                list(decision_labels.keys()),
                key="admin_decision_radio"
            )

            selected_decision = decision_labels[
                selected_decision_label
            ]

            st.caption(
                "Aprobar DENY_ACCESS significa aprobar "
                "la restricción simulada; no significa "
                "aprobar el acceso del usuario."
            )

            if st.button(
                "Registrar decisión",
                type="primary",
                use_container_width=True
            ):

                updated_alert = simulator.process_decision(
                    alert_id=selected_alert_id,
                    admin_decision=selected_decision
                )

                st.success(
                    "Decisión registrada correctamente."
                )

                st.write(
                    "Nuevo estado:",
                    updated_alert["status"]
                )

                st.write(
                    "Resultado:",
                    updated_alert["response_status"]
                )

                st.rerun()

        else:

            st.subheader("Resultado de la decisión")

            st.write(
                "Decisión registrada:",
                alert["admin_decision"]
            )

            st.write(
                "Resultado:",
                alert["response_status"]
            )


        st.divider()

        st.subheader("Estado de la restricción simulada")

        restriction_active = bool(
            alert["simulated_restriction_active"]
        )

        if restriction_active:

            st.warning(
                "Existe una restricción simulada activa "
                "para este origen y destino."
            )

            st.write(
                "La red real no ha sido modificada:",
                not alert["network_action_executed"]
            )

            if st.button(
                "Ejecutar rollback simulado",
                use_container_width=True
            ):

                rollback_result = simulator.rollback(
                    selected_alert_id
                )

                st.success(
                    "La restricción simulada fue revertida."
                )

                st.write(
                    "Nuevo estado:",
                    rollback_result["status"]
                )

                st.rerun()

        else:

            st.info(
                "No existe una restricción simulada activa "
                "para esta alerta."
            )


# ==========================================================
# 10 GRAPH AND CONTAINMENT TAB
# ==========================================================

with graph_tab:

    st.header("Alcanzabilidad y contención")

    st.write(
        "Selecciona una intervención registrada para consultar "
        "su efecto sobre las rutas de acceso de la red simulada."
    )


    def classify_intervention(alert):

        status = str(
            alert.get("status", "")
        ).upper()

        decision = str(
            alert.get("admin_decision", "")
        ).upper()

        response_status = str(
            alert.get("response_status", "")
        ).upper()

        restriction_active = parse_bool(
            alert.get("simulated_restriction_active", False)
        )

        if (
            "ROLLBACK" in status
            or "ROLLBACK" in response_status
            or "REVERT" in status
            or "REVERT" in response_status
        ):
            return "REVERTIDA", "reverted"

        if (
            decision == "REJECT_ACTION"
            or "REJECT" in status
            or "REJECT" in response_status
            or "DENIED" in status
            or "DENIED" in response_status
        ):
            return "DENEGADA", "denied"

        if (
            decision == "DEFER_ACTION"
            or status in ("PENDING", "DEFERRED")
            or "DEFER" in response_status
        ):
            return "PENDIENTE", "pending"

        if restriction_active:
            return "APROBADA · RESTRICCIÓN ACTIVA", "active"

        if (
            decision == "APPROVE_ACTION"
            or "APPROVED" in status
        ):
            return "APROBADA · SIN RESTRICCIÓN ACTIVA", "approved_inactive"

        return status or "SIN DECISIÓN", "unknown"


    def build_route_diagram(
        source,
        destination,
        database_paths,
        web_paths,
        pair_is_blocked
    ):

        dot_lines = [
            "digraph AcademicNetwork {",
            '    rankdir="LR";',
            '    graph [bgcolor="transparent", pad="0.3"];',
            '    node [shape="box", style="rounded,filled", '
            'fontname="Arial", color="#64748b"];',
            '    edge [fontname="Arial", fontsize="10"];'
        ]

        dot_lines.append(
            f'"{source}" [fillcolor="#bfdbfe"];'
        )

        dot_lines.append(
            f'"{destination}" [fillcolor="#fde68a"];'
        )

        database_edges = set()

        for path in database_paths:

            for index in range(len(path) - 1):

                database_edges.add(
                    (path[index], path[index + 1])
                )

        if pair_is_blocked:

            database_color = "#dc2626"
            database_style = "dashed"
            database_label = "Restringida"

        else:

            database_color = "#2563eb"
            database_style = "solid"
            database_label = "Ruta efectiva"

        for edge_source, edge_target in database_edges:

            dot_lines.append(
                f'"{edge_source}" -> "{edge_target}" '
                f'[color="{database_color}", '
                f'style="{database_style}", penwidth="2", '
                f'label="{database_label}"];'
            )

        web_edges = set()

        for path in web_paths:

            for index in range(len(path) - 1):

                web_edges.add(
                    (path[index], path[index + 1])
                )

        for edge_source, edge_target in web_edges:

            dot_lines.append(
                f'"{edge_source}" -> "{edge_target}" '
                '[color="#16a34a", style="solid", '
                'penwidth="2", label="Servicio legítimo"];'
            )

        if not database_edges:

            dot_lines.append(
                f'"{source}" -> "{destination}" '
                '[style="dotted", color="gray", label="Sin ruta"];'
            )

        if web_paths:

            dot_lines.append(
                '"WEB-01" [fillcolor="#bbf7d0"];'
            )

        dot_lines.append("}")

        return "\n".join(dot_lines)


    with st.expander(
        "Comparación experimental de rutas",
        expanded=False
    ):

        if routes_df is None or routes_df.empty:

            st.info(
                "No existe un archivo de comparación experimental "
                "de rutas."
            )

        else:

            route = routes_df.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Rutas antes",
                int(route["routes_before"])
            )

            col2.metric(
                "Rutas después",
                int(route["routes_after"])
            )

            col3.metric(
                "Reducción experimental",
                f"{float(route['route_reduction_percent']):.2f}%"
            )

            st.caption(
                "Este resultado pertenece al experimento guardado "
                "en route_containment_comparison.csv. "
                "No representa necesariamente la intervención "
                "seleccionada abajo."
            )

    st.divider()


    alert_options = list(
        reversed(list(simulator.alerts.keys()))
    )

    if not alert_options:

        st.warning(
            "No existen intervenciones registradas. "
            "Primero genera una alerta desde la pestaña Alertas."
        )

    else:

        selected_graph_alert_id = st.selectbox(
            "Seleccionar intervención para analizar",
            alert_options,
            format_func=lambda alert_id: (
                f"{alert_id} | "
                f"{simulator.alerts[alert_id].get('src_device', 'N/A')} "
                f"→ "
                f"{simulator.alerts[alert_id].get('destination_asset', 'N/A')} "
                f"| "
                f"{simulator.alerts[alert_id].get('status', 'N/A')}"
            ),
            key="graph_intervention_selector"
        )

        selected_alert = simulator.alerts[
            selected_graph_alert_id
        ]

        source = str(
            selected_alert.get("src_device", "")
        ).strip()

        destination = str(
            selected_alert.get("destination_asset", "")
        ).strip()

        scenario_id = str(
            selected_alert.get("scenario_id", "N/A")
        )

        intervention_label, intervention_state = (
            classify_intervention(selected_alert)
        )

        if not source or not destination:

            st.error(
                "La intervención no contiene un dispositivo "
                "de origen o un activo de destino válido."
            )

        elif (
            source not in graph_analyzer.graph
            or destination not in graph_analyzer.graph
        ):

            st.error(
                f"No se encontraron los nodos {source} y/o "
                f"{destination} en la topología del grafo."
            )

        else:

            st.subheader("Intervención seleccionada")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Identificador",
                selected_graph_alert_id
            )

            col2.metric(
                "Escenario",
                scenario_id
            )

            col3.metric(
                "Estado de la intervención",
                intervention_label
            )

            st.write(
                f"**Origen:** {source}"
            )

            st.write(
                f"**Destino:** {destination}"
            )

            st.write(
                f"**Decisión del administrador:** "
                f"{selected_alert.get('admin_decision', 'Sin decisión')}"
            )

            st.write(
                f"**Resultado de respuesta:** "
                f"{selected_alert.get('response_status', 'Sin resultado')}"
            )

            if intervention_state == "active":

                st.success(
                    "La intervención fue aprobada y tiene "
                    "una restricción simulada activa."
                )

            elif intervention_state == "pending":

                st.warning(
                    "La intervención todavía no ha sido autorizada. "
                    "La conectividad actual se conserva."
                )

            elif intervention_state == "denied":

                st.error(
                    "El administrador rechazó la acción. "
                    "Esta intervención no debe aplicar una restricción."
                )

            elif intervention_state == "reverted":

                st.info(
                    "La intervención fue revertida. "
                    "La restricción de esta acción ya no debe permanecer activa."
                )

            elif intervention_state == "approved_inactive":

                st.warning(
                    "La acción aparece como aprobada, pero no se detecta "
                    "una restricción activa en el registro de la alerta. "
                    "Revisa el estado del simulador."
                )

            st.divider()


            st.subheader("Análisis de alcanzabilidad")

            active_restrictions = (
                simulator.simulated_restrictions
            )

            blocked_pairs = set(
                active_restrictions.keys()
            )

            baseline_result = graph_analyzer.analyze_paths(
                source=source,
                target=destination,
                max_paths=50
            )

            current_result = graph_analyzer.analyze_paths(
                source=source,
                target=destination,
                max_paths=50,
                blocked_pairs=blocked_pairs
            )

            routes_before = len(
                baseline_result.get("potential_paths", [])
            )

            current_access = bool(
                current_result.get(
                    "effective_access_reachable",
                    current_result.get(
                        "potential_reachable",
                        False
                    )
                )
            )

            current_effective_paths = (
                current_result.get("potential_paths", [])
                if current_access
                else []
            )

            routes_after = len(
                current_effective_paths
            )

            current_reduction = (
                (
                    (routes_before - routes_after)
                    / routes_before
                ) * 100
                if routes_before > 0
                else 0.0
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Rutas originales identificadas",
                routes_before
            )

            col2.metric(
                "Rutas efectivas actuales",
                routes_after
            )

            col3.metric(
                "Reducción actual",
                f"{current_reduction:.2f}%"
            )

            st.caption(
                "El cálculo actual considera todas las restricciones "
                "simuladas que permanecen activas. "
                "El número de rutas está limitado a 50 por consulta."
            )


            if intervention_state == "pending":

                preview_result = graph_analyzer.analyze_paths(
                    source=source,
                    target=destination,
                    max_paths=50,
                    blocked_pairs=blocked_pairs | {
                        (source, destination)
                    }
                )

                preview_access = bool(
                    preview_result.get(
                        "effective_access_reachable",
                        False
                    )
                )

                preview_routes = (
                    len(preview_result.get("potential_paths", []))
                    if preview_access
                    else 0
                )

                preview_reduction = (
                    (
                        (routes_before - preview_routes)
                        / routes_before
                    ) * 100
                    if routes_before > 0
                    else 0.0
                )

                st.info(
                    "Vista previa: este es el efecto que tendría "
                    "la restricción sobre el par seleccionado "
                    "si el administrador aprobara la acción. "
                    "Todavía no se ha aplicado."
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Rutas después si se aprueba",
                    preview_routes
                )

                col2.metric(
                    "Reducción potencial",
                    f"{preview_reduction:.2f}%"
                )


            pair_is_blocked = simulator.is_access_restricted(
                source,
                destination
            )

            selected_alert_active = parse_bool(
                selected_alert.get(
                    "simulated_restriction_active",
                    False
                )
            )

            if pair_is_blocked:

                st.success(
                    f"El acceso simulado de {source} hacia "
                    f"{destination} está actualmente restringido."
                )

            else:

                st.warning(
                    f"El acceso simulado de {source} hacia "
                    f"{destination} continúa disponible."
                )

            if (
                selected_alert_active
                and not pair_is_blocked
            ):

                st.error(
                    "Inconsistencia: la alerta indica que su restricción "
                    "está activa, pero el simulador no reporta el par "
                    "como restringido."
                )


            web_result = graph_analyzer.analyze_paths(
                source=source,
                target="WEB-01",
                max_paths=50,
                blocked_pairs=blocked_pairs
            )

            web_available = bool(
                web_result.get(
                    "effective_access_reachable",
                    web_result.get(
                        "potential_reachable",
                        False
                    )
                )
            )

            web_paths = (
                web_result.get("potential_paths", [])
                if web_available
                else []
            )

            if web_available:

                st.success(
                    "El servicio legítimo WEB-01 continúa siendo "
                    "alcanzable desde el dispositivo seleccionado."
                )

            else:

                st.warning(
                    "No se confirmó la alcanzabilidad de WEB-01 "
                    "desde el dispositivo seleccionado."
                )


            st.subheader("Representación de las rutas")

            dot_diagram = build_route_diagram(
                source=source,
                destination=destination,
                database_paths=baseline_result.get(
                    "potential_paths", []
                ),
                web_paths=web_paths,
                pair_is_blocked=pair_is_blocked
            )

            st.graphviz_chart(
                dot_diagram,
                use_container_width=True
            )

            st.caption(
                "Azul: ruta potencial original hacia el activo crítico. "
                "Rojo discontinuo: ruta restringida por una política "
                "simulada. Verde: ruta hacia el servicio legítimo WEB-01. "
                "La restricción es lógica para el par origen-destino; "
                "no elimina físicamente las conexiones."
            )


            st.divider()

            st.subheader("Todas las restricciones simuladas activas")

            if active_restrictions:

                restriction_rows = []

                for pair, alert_ids in active_restrictions.items():

                    if isinstance(
                        alert_ids,
                        (set, list, tuple)
                    ):

                        alert_id_text = ", ".join(
                            sorted(map(str, alert_ids))
                        )

                    else:

                        alert_id_text = str(alert_ids)

                    restriction_rows.append({
                        "source": pair[0],
                        "destination": pair[1],
                        "active_alerts": alert_id_text
                    })

                restrictions_df = pd.DataFrame(
                    restriction_rows
                )

                st.dataframe(
                    restrictions_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No existen restricciones simuladas activas."
                )


            with st.expander(
                "Consultar rutas originales identificadas"
            ):

                original_paths = baseline_result.get(
                    "potential_paths",
                    []
                )

                if original_paths:

                    for index, path in enumerate(
                        original_paths,
                        start=1
                    ):

                        st.write(
                            f"**Ruta {index}:** "
                            + " → ".join(path)
                        )

                else:

                    st.info(
                        "No se encontraron rutas potenciales "
                        "entre el origen y el destino."
                    )


            st.divider()

            st.subheader("Interpretación")

            st.write(
                "La topología representa las conexiones potenciales "
                "entre dispositivos y activos. Las restricciones "
                "simuladas se superponen como políticas de acceso "
                "para evaluar la alcanzabilidad efectiva."
            )

            st.write(
                "Una reducción de rutas no significa que se hayan "
                "eliminado conexiones físicas ni que se haya "
                "modificado una red institucional real."
            )


# ==========================================================
# 11 SHAP EXPLAINABILITY TAB
# ==========================================================

with shap_tab:

    st.header("Explicabilidad del modelo")

    if shap_df is None:

        st.info(
            "No existe el archivo de explicabilidad SHAP. "
            "Ejecuta src.evaluation.explainability."
        )

    else:

        required_columns = [
            "feature",
            "feature_value",
            "shap_value",
            "contribution"
        ]

        missing = [
            col for col in required_columns
            if col not in shap_df.columns
        ]

        if missing:

            st.error(
                f"Faltan columnas SHAP: {missing}"
            )

        else:

            st.write(
                "Contribuciones de las características "
                "para la muestra explicada."
            )

            chart_data = shap_df.sort_values(
                "shap_value"
            ).set_index("feature")[["shap_value"]]

            st.bar_chart(
                chart_data,
                horizontal=True
            )

            st.subheader(
                "Detalle de contribuciones"
            )

            st.dataframe(
                shap_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Un valor SHAP positivo impulsa la salida hacia "
                "la clase sospechosa; uno negativo la aleja. "
                "Estos valores explican una muestra específica "
                "y no equivalen al riesgo global del incidente."
            )

            st.download_button(
                "Descargar explicaciones SHAP",
                data=shap_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="shap_explanations.csv",
                mime="text/csv"
            )


# ==========================================================
# 12 FOOTER
# ==========================================================

st.divider()

st.caption(
    "ZeroTrust-AI | Prototipo académico | "
    "Datos sintéticos | Respuestas simuladas con supervisión humana"
)
