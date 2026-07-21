"""Streamlit dashboard for automated and exploratory data analysis."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
import streamlit as st

from ai_engine import AIEngine
from analyzer import DataAnalyzer
from data_processor import DataProcessingError, DataProcessor
from visualizer import DataVisualizer


st.set_page_config(
    page_title="Sistema Inteligente de Analisis de Datos",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def process_uploaded_file(file_bytes: bytes, filename: str) -> tuple[pd.DataFrame, Any, dict[str, Any]]:
    """Load, type, and clean an uploaded dataset using cached file bytes."""
    processor = DataProcessor()
    file_like = io.BytesIO(file_bytes)
    file_like.name = filename
    raw_df = processor.load_file(file_like)
    column_types = processor.infer_column_types(raw_df)
    clean_df, cleaning_report = processor.clean_data(raw_df, column_types)
    column_types = processor.infer_column_types(clean_df)
    return clean_df, column_types, cleaning_report


def main() -> None:
    """Render the Streamlit application and coordinate analysis workflows."""
    st.title("Sistema Inteligente para el Analisis Automatizado y Exploratorio de Datos")
    st.caption("Carga un CSV o Excel para generar limpieza, visualizaciones, IA e insights automaticamente.")

    uploaded_file = st.file_uploader(
        "Arrastra y suelta un archivo CSV o Excel",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=False,
    )

    if uploaded_file is None:
        render_empty_state()
        return

    file_bytes = uploaded_file.getvalue()
    file_id = f"{uploaded_file.name}:{len(file_bytes)}"
    if st.session_state.get("file_id") != file_id:
        st.session_state["file_id"] = file_id
        st.session_state["ai_results"] = {"clustering": None, "outliers": None}

    try:
        df, column_types, cleaning_report = process_uploaded_file(file_bytes, uploaded_file.name)
    except DataProcessingError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Ocurrio un error inesperado al preparar el archivo: {exc}")
        return

    analyzer = DataAnalyzer()
    ai_engine = AIEngine()
    visualizer = DataVisualizer()

    render_dataset_overview(df, column_types, cleaning_report)

    ai_results = render_ai_panel(df, column_types, ai_engine)
    enriched_df = ai_engine.add_results_to_dataframe(
        df,
        clustering_result=ai_results.get("clustering"),
        outlier_result=ai_results.get("outliers"),
    )

    render_analysis_tabs(enriched_df, column_types, analyzer, visualizer, ai_results)


def render_empty_state() -> None:
    """Render instructions shown before a user uploads data."""
    st.info(
        "Sube un archivo tabular para iniciar. El sistema detectara variables "
        "numericas, categoricas y temporales, luego generara analisis automaticos."
    )


def render_dataset_overview(
    df: pd.DataFrame, column_types: Any, cleaning_report: dict[str, Any]
) -> None:
    """Display dataset health, detected types, and preview rows."""
    st.subheader("Resumen del dataset")

    metric_cols = st.columns(4)
    metric_cols[0].metric("Filas", f"{df.shape[0]:,}")
    metric_cols[1].metric("Columnas", f"{df.shape[1]:,}")
    metric_cols[2].metric("Nulos restantes", f"{cleaning_report['missing_values_after']:,}")
    metric_cols[3].metric("Duplicados removidos", f"{cleaning_report['duplicates_removed']:,}")

    type_cols = st.columns(3)
    type_cols[0].write("**Numericas**")
    type_cols[0].write(column_types.numeric or "Ninguna")
    type_cols[1].write("**Categoricas**")
    type_cols[1].write(column_types.categorical or "Ninguna")
    type_cols[2].write("**Temporales**")
    type_cols[2].write(column_types.temporal or "Ninguna")

    with st.expander("Ver reporte de limpieza"):
        st.json(cleaning_report)

    with st.expander("Vista previa de datos limpios", expanded=True):
        st.dataframe(df.head(100), use_container_width=True)


def render_ai_panel(df: pd.DataFrame, column_types: Any, ai_engine: AIEngine) -> dict[str, Any]:
    """Render controls for clustering and anomaly detection."""
    st.subheader("Motor de IA")

    results: dict[str, Any] = st.session_state.get(
        "ai_results", {"clustering": None, "outliers": None}
    )
    controls = st.columns(3)

    clustering_method = controls[0].selectbox(
        "Clustering",
        options=["K-Means automatico", "DBSCAN"],
        index=0,
    )
    outlier_method = controls[1].selectbox(
        "Outliers",
        options=["Isolation Forest", "IQR"],
        index=0,
    )
    run_models = controls[2].button("Ejecutar IA", type="primary", use_container_width=True)

    if not column_types.numeric:
        st.warning("Se necesitan columnas numericas para ejecutar modelos de IA.")
        return results

    if run_models:
        with st.spinner("Ejecutando modelos automaticos..."):
            if clustering_method == "K-Means automatico":
                results["clustering"] = ai_engine.run_kmeans_auto(df, column_types.numeric)
            else:
                results["clustering"] = ai_engine.run_dbscan(df, column_types.numeric)

            if outlier_method == "Isolation Forest":
                results["outliers"] = ai_engine.detect_outliers_isolation_forest(
                    df, column_types.numeric
                )
            else:
                results["outliers"] = ai_engine.detect_outliers_iqr(df, column_types.numeric)

        st.session_state["ai_results"] = results

    render_ai_results(results)
    return results


def render_ai_results(results: dict[str, Any]) -> None:
    """Display success or warning messages for AI results."""
    clustering = results.get("clustering")
    outliers = results.get("outliers")

    result_cols = st.columns(2)
    with result_cols[0]:
        if clustering:
            if clustering.get("success"):
                st.success(
                    f"{clustering['method']}: {clustering['cluster_count']} clusters detectados."
                )
                if clustering.get("silhouette_score") is not None:
                    st.metric("Silhouette", f"{clustering['silhouette_score']:.3f}")
            else:
                st.warning(clustering.get("error"))

    with result_cols[1]:
        if outliers:
            if outliers.get("success"):
                st.success(
                    f"{outliers['method']}: {outliers['outlier_count']} outliers "
                    f"({outliers['outlier_percentage']:.2f}%)."
                )
            else:
                st.warning(outliers.get("error"))


def render_analysis_tabs(
    df: pd.DataFrame,
    column_types: Any,
    analyzer: DataAnalyzer,
    visualizer: DataVisualizer,
    ai_results: dict[str, Any],
) -> None:
    """Render EDA, visual, insight, and export tabs."""
    tabs = st.tabs(["Estadisticas", "Visualizaciones", "Insights", "Exportar"])

    correlations = analyzer.correlation_matrix(df, column_types.numeric)

    with tabs[0]:
        render_statistics(df, column_types, analyzer, correlations)

    with tabs[1]:
        render_visualizations(df, column_types, visualizer, correlations)

    with tabs[2]:
        insights = analyzer.generate_insights(df, column_types, correlations, ai_results)
        for insight in insights:
            st.write(f"- {insight}")

    with tabs[3]:
        render_export(df)


def render_statistics(
    df: pd.DataFrame,
    column_types: Any,
    analyzer: DataAnalyzer,
    correlations: pd.DataFrame,
) -> None:
    """Render descriptive and bivariate statistical tables."""
    summaries = analyzer.descriptive_statistics(df, column_types)
    relationships = analyzer.bivariate_relationships(df, column_types)

    if not summaries:
        st.warning("No hay columnas suficientes para estadisticas descriptivas.")

    for name, summary in summaries.items():
        st.write(f"**Resumen {name}**")
        st.dataframe(summary, use_container_width=True)

    if not correlations.empty:
        st.write("**Matriz de correlacion**")
        st.dataframe(correlations, use_container_width=True)

    for name, relationship_df in relationships.items():
        st.write(f"**Relaciones {name}**")
        st.dataframe(relationship_df, use_container_width=True)


def render_visualizations(
    df: pd.DataFrame,
    column_types: Any,
    visualizer: DataVisualizer,
    correlations: pd.DataFrame,
) -> None:
    """Render automated Plotly charts with user-selectable variables."""
    st.plotly_chart(visualizer.correlation_heatmap(correlations), use_container_width=True)

    if not column_types.numeric:
        st.warning("No hay columnas numericas para graficos de distribucion o dispersion.")
        return

    chart_cols = st.columns(2)
    selected_box = chart_cols[0].selectbox("Variable para boxplot", column_types.numeric)
    selected_hist = chart_cols[1].selectbox("Variable para histograma", column_types.numeric)

    color_options = ["Ninguno"] + [
        column for column in ["cluster", "is_outlier"] + column_types.categorical if column in df.columns
    ]
    color_choice = st.selectbox("Color por", color_options)
    color_column = None if color_choice == "Ninguno" else color_choice

    plot_cols = st.columns(2)
    plot_cols[0].plotly_chart(
        visualizer.boxplot(df, selected_box, color_column=color_column),
        use_container_width=True,
    )
    plot_cols[1].plotly_chart(visualizer.histogram(df, selected_hist), use_container_width=True)

    if len(column_types.numeric) >= 2:
        scatter_cols = st.columns(2)
        x_column = scatter_cols[0].selectbox("Eje X", column_types.numeric, index=0)
        y_column = scatter_cols[1].selectbox("Eje Y", column_types.numeric, index=1)
        st.plotly_chart(
            visualizer.scatter(df, x_column, y_column, color_column=color_column),
            use_container_width=True,
        )


def render_export(df: pd.DataFrame) -> None:
    """Provide a CSV download containing clean data and generated labels."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Descargar dataset enriquecido",
        data=csv_bytes,
        file_name="dataset_enriquecido.csv",
        mime="text/csv",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
