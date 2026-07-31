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

from io import BytesIO
from html import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)
def generate_pdf_report(
    df: pd.DataFrame,
    column_types: Any,
    cleaning_report: dict[str, Any],
    summaries: dict[str, pd.DataFrame],
    correlations: pd.DataFrame,
    insights: list[str],
    ai_results: dict[str, Any],
) -> bytes:
    """Genera un reporte PDF con los resultados principales del análisis."""

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="Reporte de análisis de datos",
        author="Analizador Inteligente de Datos",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=20,
        leading=24,
        spaceAfter=18,
    )

    heading_style = ParagraphStyle(
        name="ReportHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=17,
        spaceBefore=12,
        spaceAfter=10,
    )

    normal_style = ParagraphStyle(
        name="ReportNormal",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
        spaceAfter=6,
    )

    story = []

    def safe_text(value: Any) -> str:
        """Convierte valores a texto seguro para ReportLab."""

        if value is None:
            return "No disponible"

        return escape(str(value))

    def create_table(
        table_data: list[list[Any]],
        column_widths: list[float] | None = None,
    ) -> Table:
        """Crea una tabla con un formato uniforme."""

        formatted_data = []

        for row in table_data:
            formatted_row = [
                Paragraph(safe_text(value), normal_style)
                for value in row
            ]
            formatted_data.append(formatted_row)

        table = Table(
            formatted_data,
            colWidths=column_widths,
            repeatRows=1,
            hAlign="LEFT",
        )

        table.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#D9EAF7"),
                    ),
                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#1F1F1F"),
                    ),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )

        return table

    def dataframe_to_table(
        dataframe: pd.DataFrame,
        max_rows: int = 30,
        max_columns: int = 12,
    ) -> Table | Paragraph:
        """Convierte un DataFrame en una tabla adecuada para el PDF."""

        if dataframe is None or dataframe.empty:
            return Paragraph(
                "No hay información disponible.",
                normal_style,
            )

        limited_df = dataframe.iloc[:max_rows, :max_columns].copy()
        limited_df = limited_df.reset_index()

        table_data = [limited_df.columns.tolist()]

        for row in limited_df.itertuples(index=False, name=None):
            formatted_row = []

            for value in row:
                if isinstance(value, float):
                    formatted_row.append(f"{value:.4f}")
                else:
                    formatted_row.append(value)

            table_data.append(formatted_row)

        available_width = landscape(A4)[0] - 3 * cm
        column_width = available_width / len(limited_df.columns)

        return create_table(
            table_data,
            [column_width] * len(limited_df.columns),
        )

    # Título

    story.append(
        Paragraph(
            "Reporte automatizado de análisis de datos",
            title_style,
        )
    )

    story.append(
        Paragraph(
            "Este reporte presenta los principales resultados obtenidos "
            "durante la limpieza, exploración y análisis del conjunto de datos.",
            normal_style,
        )
    )

    story.append(Spacer(1, 12))

    # Resumen general


    story.append(Paragraph("1. Resumen del dataset", heading_style))

    summary_data = [
        ["Métrica", "Resultado"],
        ["Cantidad de filas", df.shape[0]],
        ["Cantidad de columnas", df.shape[1]],
        [
            "Duplicados eliminados",
            cleaning_report.get("duplicates_removed", 0),
        ],
        [
            "Valores nulos restantes",
            cleaning_report.get("missing_values_after", 0),
        ],
    ]

    story.append(
        create_table(
            summary_data,
            [7 * cm, 7 * cm],
        )
    )

    story.append(Spacer(1, 12))


    # Tipos de variables


    story.append(
        Paragraph(
            "2. Tipos de variables detectados",
            heading_style,
        )
    )

    numeric_columns = (
        ", ".join(column_types.numeric)
        if column_types.numeric
        else "Ninguna"
    )

    categorical_columns = (
        ", ".join(column_types.categorical)
        if column_types.categorical
        else "Ninguna"
    )

    temporal_columns = (
        ", ".join(column_types.temporal)
        if column_types.temporal
        else "Ninguna"
    )

    variable_data = [
        ["Tipo", "Columnas detectadas"],
        ["Numéricas", numeric_columns],
        ["Categóricas", categorical_columns],
        ["Temporales", temporal_columns],
    ]

    story.append(
        create_table(
            variable_data,
            [5 * cm, 19 * cm],
        )
    )

    story.append(PageBreak())


    # Estadísticas descriptivas


    story.append(
        Paragraph(
            "3. Estadísticas descriptivas",
            heading_style,
        )
    )

    if summaries:
        for summary_name, summary_df in summaries.items():
            story.append(
                Paragraph(
                    f"Resumen: {safe_text(summary_name)}",
                    styles["Heading3"],
                )
            )

            story.append(dataframe_to_table(summary_df))
            story.append(Spacer(1, 15))
    else:
        story.append(
            Paragraph(
                "No se generaron estadísticas descriptivas.",
                normal_style,
            )
        )

    story.append(PageBreak())


    # Correlaciones

    story.append(
        Paragraph(
            "4. Matriz de correlación",
            heading_style,
        )
    )

    if correlations is not None and not correlations.empty:
        story.append(
            dataframe_to_table(
                correlations,
                max_rows=20,
                max_columns=12,
            )
        )

        if len(correlations.columns) > 12:
            story.append(
                Paragraph(
                    "Nota: la tabla fue limitada a las primeras "
                    "12 variables para facilitar su lectura.",
                    normal_style,
                )
            )
    else:
        story.append(
            Paragraph(
                "No hay suficientes variables numéricas para calcular "
                "una matriz de correlación.",
                normal_style,
            )
        )

    story.append(Spacer(1, 15))


    # Clustering


    story.append(
        Paragraph(
            "5. Resultados de clustering",
            heading_style,
        )
    )

    clustering = ai_results.get("clustering", {})

    if clustering and clustering.get("success"):
        clustering_data = [
            ["Métrica", "Resultado"],
            ["Método", clustering.get("method", "No disponible")],
            [
                "Clusters detectados",
                clustering.get("cluster_count", "No disponible"),
            ],
            [
                "Silhouette score",
                clustering.get("silhouette_score", "No disponible"),
            ],
        ]

        story.append(
            create_table(
                clustering_data,
                [7 * cm, 9 * cm],
            )
        )
    else:
        story.append(
            Paragraph(
                "No se ejecutó el análisis de clustering o no fue posible "
                "obtener un resultado válido.",
                normal_style,
            )
        )

    story.append(Spacer(1, 15))


    # Outliers
  

    story.append(
        Paragraph(
            "6. Detección de valores atípicos",
            heading_style,
        )
    )

    outliers = ai_results.get("outliers", {})

    if outliers and outliers.get("success"):
        outlier_percentage = outliers.get(
            "outlier_percentage",
            "No disponible",
        )

        if isinstance(outlier_percentage, (int, float)):
            outlier_percentage = f"{outlier_percentage:.2f}%"

        outlier_data = [
            ["Métrica", "Resultado"],
            ["Método", outliers.get("method", "No disponible")],
            [
                "Outliers detectados",
                outliers.get("outlier_count", "No disponible"),
            ],
            ["Porcentaje", outlier_percentage],
        ]

        story.append(
            create_table(
                outlier_data,
                [7 * cm, 9 * cm],
            )
        )
    else:
        story.append(
            Paragraph(
                "No se ejecutó la detección de valores atípicos o no fue "
                "posible obtener un resultado válido.",
                normal_style,
            )
        )

    story.append(PageBreak())

    # Insights


    story.append(
        Paragraph(
            "7. Insights automáticos",
            heading_style,
        )
    )

    if insights:
        for index, insight in enumerate(insights, start=1):
            story.append(
                Paragraph(
                    f"<b>{index}.</b> {safe_text(insight)}",
                    normal_style,
                )
            )
            story.append(Spacer(1, 4))
    else:
        story.append(
            Paragraph(
                "No se generaron insights automáticos.",
                normal_style,
            )
        )

    document.build(story)

    pdf_bytes = buffer.getvalue()
    buffer.close()

    return pdf_bytes

def generate_html_report(
    df: pd.DataFrame,
    column_types: Any,
    cleaning_report: dict[str, Any],
    summaries: dict[str, pd.DataFrame],
    correlations: pd.DataFrame,
    insights: list[str],
    ai_results: dict[str, Any],
) -> str:
    """Genera un reporte HTML con los resultados principales del análisis."""

    numeric_columns = ", ".join(column_types.numeric) or "Ninguna"
    categorical_columns = ", ".join(column_types.categorical) or "Ninguna"
    temporal_columns = ", ".join(column_types.temporal) or "Ninguna"

    insights_html = "".join(
        f"<li>{insight}</li>"
        for insight in insights
    )

    summaries_html = ""

    for name, summary in summaries.items():
        summaries_html += f"<h3>Resumen {name}</h3>"
        summaries_html += summary.to_html(
            index=True,
            border=0,
            classes="data-table",
        )

    if correlations.empty:
        correlations_html = (
            "<p>No hay suficientes variables numéricas "
            "para calcular correlaciones.</p>"
        )
    else:
        correlations_html = correlations.to_html(
            index=True,
            border=0,
            classes="data-table",
        )

    clustering = ai_results.get("clustering")
    outliers = ai_results.get("outliers")

    if clustering and clustering.get("success"):
        clustering_html = f"""
        <p><strong>Método:</strong> {clustering.get("method")}</p>
        <p><strong>Clusters detectados:</strong>
        {clustering.get("cluster_count")}</p>
        <p><strong>Silhouette:</strong>
        {clustering.get("silhouette_score", "No disponible")}</p>
        """
    else:
        clustering_html = "<p>No se ejecutó clustering.</p>"

    if outliers and outliers.get("success"):
        outliers_html = f"""
        <p><strong>Método:</strong> {outliers.get("method")}</p>
        <p><strong>Outliers detectados:</strong>
        {outliers.get("outlier_count")}</p>
        <p><strong>Porcentaje:</strong>
        {outliers.get("outlier_percentage", 0):.2f}%</p>
        """
    else:
        outliers_html = "<p>No se ejecutó la detección de outliers.</p>"

    report = f"""
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <title>Reporte de análisis de datos</title>

        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 40px;
                background-color: #f5f5f5;
                color: #222;
            }}

            .container {{
                max-width: 1100px;
                margin: auto;
                background-color: white;
                padding: 35px;
                border-radius: 10px;
            }}

            h1 {{
                text-align: center;
            }}

            h2 {{
                margin-top: 35px;
                border-bottom: 2px solid #ddd;
                padding-bottom: 8px;
            }}

            .metrics {{
                display: flex;
                gap: 20px;
                flex-wrap: wrap;
            }}

            .metric {{
                background-color: #eeeeee;
                padding: 15px;
                border-radius: 8px;
                min-width: 180px;
            }}

            .data-table {{
                border-collapse: collapse;
                width: 100%;
                margin-top: 15px;
            }}

            .data-table th,
            .data-table td {{
                border: 1px solid #cccccc;
                padding: 8px;
                text-align: left;
            }}

            .data-table th {{
                background-color: #eeeeee;
            }}
        </style>
    </head>

    <body>
        <div class="container">

            <h1>Reporte automatizado de análisis de datos</h1>

            <h2>Resumen del dataset</h2>

            <div class="metrics">
                <div class="metric">
                    <strong>Filas:</strong> {df.shape[0]}
                </div>

                <div class="metric">
                    <strong>Columnas:</strong> {df.shape[1]}
                </div>

                <div class="metric">
                    <strong>Duplicados removidos:</strong>
                    {cleaning_report.get("duplicates_removed", 0)}
                </div>

                <div class="metric">
                    <strong>Nulos restantes:</strong>
                    {cleaning_report.get("missing_values_after", 0)}
                </div>
            </div>

            <h2>Tipos de variables detectados</h2>

            <p><strong>Numéricas:</strong> {numeric_columns}</p>
            <p><strong>Categóricas:</strong> {categorical_columns}</p>
            <p><strong>Temporales:</strong> {temporal_columns}</p>

            <h2>Estadísticas descriptivas</h2>
            {summaries_html}

            <h2>Matriz de correlación</h2>
            {correlations_html}

            <h2>Resultados de clustering</h2>
            {clustering_html}

            <h2>Detección de valores atípicos</h2>
            {outliers_html}

            <h2>Insights automáticos</h2>

            <ul>
                {insights_html}
            </ul>

        </div>
    </body>
    </html>
    """

    return report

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

    render_analysis_tabs(enriched_df, column_types, analyzer, visualizer, ai_results, cleaning_report)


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
    cleaning_report: dict[str, Any],
) -> None:
    """Render EDA, visual, insight, and export tabs."""
    tabs = st.tabs(["Estadisticas", "Visualizaciones", "Insights", "Exportar"])

    correlations = analyzer.correlation_matrix(df, column_types.numeric)
    summaries = analyzer.descriptive_statistics(df, column_types)
    insights = analyzer.generate_insights(
        df,
        column_types,
        correlations,
        ai_results,)
    

    with tabs[0]:
        render_statistics(df, column_types, analyzer, correlations)

    with tabs[1]:
        render_visualizations(df, column_types, visualizer, correlations)

    with tabs[2]:
        for insight in insights:
            st.write(f"- {insight}")

    with tabs[3]:
        render_export(
        df,
        column_types,
        cleaning_report,
        summaries,
        correlations,
        insights,
        ai_results,
    )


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


def render_export(
    df: pd.DataFrame,
    column_types: Any,
    cleaning_report: dict[str, Any],
    summaries: dict[str, pd.DataFrame],
    correlations: pd.DataFrame,
    insights: list[str],
    ai_results: dict[str, Any],
) -> None:
    """Permite descargar el dataset y los reportes del análisis."""

    st.subheader("Exportar resultados")

    
    # Dataset CSV

    csv_bytes = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Descargar dataset enriquecido (CSV)",
        data=csv_bytes,
        file_name="dataset_enriquecido.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # Reporte HTML

    html_report = generate_html_report(
        df,
        column_types,
        cleaning_report,
        summaries,
        correlations,
        insights,
        ai_results,
    )

    st.download_button(
        "Descargar reporte del análisis (HTML)",
        data=html_report,
        file_name="reporte_analisis.html",
        mime="text/html",
        use_container_width=True,
    )

    # Reporte PDF

    pdf_report = generate_pdf_report(
        df,
        column_types,
        cleaning_report,
        summaries,
        correlations,
        insights,
        ai_results,
    )

    st.download_button(
        "Descargar reporte del análisis (PDF)",
        data=pdf_report,
        file_name="reporte_analisis.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

if __name__ == "__main__":
    main()
