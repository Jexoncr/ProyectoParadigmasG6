"""Plotly visualizations for automated exploratory data analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


class VisualizationError(Exception):
    """Raised when a visualization cannot be generated."""


class DataVisualizer:
    """Create interactive charts for correlations, distributions, and models."""

    def correlation_heatmap(self, correlation_matrix: pd.DataFrame) -> go.Figure:
        """Create an interactive heatmap from a correlation matrix."""
        try:
            if correlation_matrix.empty:
                return self.empty_figure("No hay suficientes columnas numericas.")

            fig = px.imshow(
                correlation_matrix,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Mapa de calor de correlaciones",
            )
            fig.update_layout(height=560, margin=dict(l=20, r=20, t=60, b=20))
            return fig
        except Exception as exc:
            raise VisualizationError(f"No se pudo crear el heatmap: {exc}") from exc

    def boxplot(self, df: pd.DataFrame, column: str, color_column: str | None = None) -> go.Figure:
        """Create a boxplot for a numeric column."""
        try:
            if column not in df.columns:
                return self.empty_figure("Selecciona una columna numerica valida.")

            fig = px.box(
                df,
                y=column,
                color=color_column if color_column in df.columns else None,
                points="outliers",
                title=f"Boxplot de {column}",
            )
            fig.update_layout(height=480, margin=dict(l=20, r=20, t=60, b=20))
            return fig
        except Exception as exc:
            raise VisualizationError(f"No se pudo crear el boxplot: {exc}") from exc

    def scatter(
        self,
        df: pd.DataFrame,
        x_column: str,
        y_column: str,
        color_column: str | None = None,
    ) -> go.Figure:
        """Create a scatter plot between two numeric variables."""
        try:
            if x_column not in df.columns or y_column not in df.columns:
                return self.empty_figure("Selecciona variables numericas validas.")

            fig = px.scatter(
                df,
                x=x_column,
                y=y_column,
                color=color_column if color_column in df.columns else None,
                opacity=0.78,
                title=f"Relacion entre {x_column} y {y_column}",
            )
            fig.update_layout(height=520, margin=dict(l=20, r=20, t=60, b=20))
            return fig
        except Exception as exc:
            raise VisualizationError(f"No se pudo crear la dispersion: {exc}") from exc

    def histogram(self, df: pd.DataFrame, column: str) -> go.Figure:
        """Create an interactive histogram for a numeric column."""
        try:
            if column not in df.columns:
                return self.empty_figure("Selecciona una columna valida.")

            fig = px.histogram(
                df,
                x=column,
                marginal="box",
                title=f"Distribucion de {column}",
            )
            fig.update_layout(height=480, margin=dict(l=20, r=20, t=60, b=20))
            return fig
        except Exception as exc:
            raise VisualizationError(f"No se pudo crear el histograma: {exc}") from exc

    def cluster_projection(
        self,
        df: pd.DataFrame,
        x_column: str,
        y_column: str,
        cluster_column: str = "cluster",
    ) -> go.Figure:
        """Create a two-dimensional cluster projection using chosen variables."""
        if cluster_column not in df.columns:
            return self.empty_figure("Ejecuta clustering para ver grupos.")
        return self.scatter(df, x_column, y_column, color_column=cluster_column)

    def empty_figure(self, message: str) -> go.Figure:
        """Return a blank Plotly figure with a helpful annotation."""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            x=0.5,
            y=0.5,
            showarrow=False,
            xref="paper",
            yref="paper",
            font=dict(size=16),
        )
        fig.update_layout(
            height=380,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        return fig
