from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st


# ==========================================================
# 1 PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVALUATION_DIR = (
    PROJECT_ROOT
    / "reports"
    / "evaluation"
)

METRICS_PATH = (
    EVALUATION_DIR
    / "comparison_metrics.csv"
)

PREDICTIONS_PATH = (
    EVALUATION_DIR
    / "window_predictions.csv"
)

ROUTES_PATH = (
    EVALUATION_DIR
    / "route_containment_comparison.csv"
)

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
# 3 LOAD EXPERIMENTAL DATA
# ==========================================================

@st.cache_data
def load_csv(file_path):

    path = Path(file_path)

    if not path.exists():
        return None

    return pd.read_csv(path)


def refresh_data():

    st.cache_data.clear()


metrics_df = load_csv(METRICS_PATH)
predictions_df = load_csv(PREDICTIONS_PATH)
routes_df = load_csv(ROUTES_PATH)
shap_df = load_csv(SHAP_PATH)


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
    "Contención simulada": routes_df,
    "Explicabilidad SHAP": shap_df
}

for file_name, data in file_status.items():

    if data is not None:
        st.sidebar.success(f"{file_name}: disponible")
    else:
        st.sidebar.warning(f"{file_name}: pendiente")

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

overview_tab, alerts_tab, graph_tab, shap_tab = st.tabs([
    "Resumen",
    "Alertas",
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

            col4.metric(
                "Falsos positivos (ML + grafo)",
                int(
                    metrics_df.loc[
                        metrics_df["method"]
                        == "C_ZEROTRUST_AI_COMPLETE",
                        "false_positives"
                    ].iloc[0]
                )
                if (
                    metrics_df["method"]
                    == "C_ZEROTRUST_AI_COMPLETE"
                ).any()
                else 0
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
                            alt.Tooltip("method:N", title="Método"),
                            alt.Tooltip("metric:N", title="Métrica"),
                            alt.Tooltip("value:Q", title="Valor", format=".4f")
                        ]
                    )
                    .properties(
                        height=420
                    )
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

    if predictions_df is None:

        st.info(
            "No existe información de predicciones."
        )

    else:

        if "requires_review" in predictions_df.columns:

            review_df = predictions_df[
                predictions_df["requires_review"].astype(bool)
            ].copy()

        elif "risk_prediction" in predictions_df.columns:

            review_df = predictions_df[
                predictions_df["risk_prediction"] == 1
            ].copy()

        else:

            review_df = pd.DataFrame()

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

            st.download_button(
                "Descargar alertas CSV",
                data=review_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="filtered_alerts.csv",
                mime="text/csv"
            )

        else:

            st.success(
                "No hay eventos que requieran revisión."
            )

        st.divider()

        st.subheader("Detalle de un escenario")

        if not predictions_df.empty:

            scenario_options = predictions_df.index.tolist()

            selected_index = st.selectbox(
                "Seleccionar registro",
                scenario_options
            )

            selected_event = predictions_df.loc[
                selected_index
            ]

            col1, col2 = st.columns(2)

            with col1:

                st.write("**Identidad y dispositivo**")

                for field in [
                    "source_user",
                    "source_device",
                    "destination_asset",
                    "access_authorized"
                ]:

                    if field in selected_event.index:
                        st.write(
                            f"{field}: {selected_event[field]}"
                        )

            with col2:

                st.write("**Resultado contextual**")

                for field in [
                    "risk_score",
                    "risk_level",
                    "potential_reachable",
                    "critical_path_exposure"
                ]:

                    if field in selected_event.index:
                        st.write(
                            f"{field}: {selected_event[field]}"
                        )

            if "risk_reasons" in selected_event.index:

                st.write("**Motivos del riesgo**")

                st.write(
                    selected_event["risk_reasons"]
                )

            if "recommendation" in selected_event.index:

                st.write("**Recomendación**")

                st.info(
                    selected_event["recommendation"]
                )


# ==========================================================
# 9 GRAPH AND CONTAINMENT TAB
# ==========================================================

with graph_tab:

    st.header("Alcanzabilidad y contención")

    if routes_df is None:

        st.info(
            "No existen resultados de contención."
        )

    else:

        route = routes_df.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Rutas efectivas antes",
            int(route["routes_before"])
        )

        col2.metric(
            "Rutas efectivas después",
            int(route["routes_after"])
        )

        col3.metric(
            "Reducción de acceso",
            f"{route['route_reduction_percent']:.2f}%"
        )

        st.divider()

        st.subheader("Restricción simulada")

        st.write(
            f"**Origen:** {route['source']}"
        )

        st.write(
            f"**Destino crítico:** "
            f"{route['critical_destination']}"
        )

        st.write(
            f"**Tipo de restricción:** "
            f"{route['containment_type']}"
        )

        service_available = bool(
            route["legitimate_service_available"]
        )

        if service_available:

            st.success(
                f"El servicio legítimo "
                f"{route['legitimate_service']} "
                "continúa siendo alcanzable."
            )

        else:

            st.warning(
                "No se confirmó la alcanzabilidad "
                "del servicio legítimo."
            )

        st.metric(
            "Tiempo de simulación de restricción",
            f"{route['containment_simulation_time_ms']:.4f} ms"
        )

        st.dataframe(
            routes_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "La restricción modela el acceso efectivo del par "
            "origen-destino. No elimina físicamente conexiones "
            "ni demuestra la disponibilidad de servicios reales."
        )


# ==========================================================
# 10 SHAP EXPLAINABILITY TAB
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

            chart_data = shap_df.set_index(
                "feature"
            )[["shap_value"]]

            st.bar_chart(chart_data)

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
# 11 FOOTER
# ==========================================================

st.divider()

st.caption(
    "Derechos Reservados a Jesus E. Ponce Gutierrez |ZeroTrust-AI | Prototipo académico | "
    "Datos sintéticos | Respuestas simuladas con supervisión humana"
)
