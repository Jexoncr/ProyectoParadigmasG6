"""Exploratory analysis and natural-language insight generation."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from data_processor import ColumnTypes


class AnalysisError(Exception):
    """Raised when exploratory analysis cannot be completed."""


class DataAnalyzer:
    """Compute descriptive, correlation, and bivariate dataset analyses."""

    def descriptive_statistics(
        self, df: pd.DataFrame, column_types: ColumnTypes
    ) -> dict[str, pd.DataFrame]:
        """Build descriptive summaries for numeric and categorical columns."""
        try:
            summaries: dict[str, pd.DataFrame] = {}

            if column_types.numeric:
                numeric_summary = df[column_types.numeric].describe().T
                numeric_summary["missing"] = df[column_types.numeric].isna().sum()
                numeric_summary["skewness"] = df[column_types.numeric].skew(numeric_only=True)
                summaries["numeric"] = numeric_summary.round(3)

            if column_types.categorical:
                categorical_rows = []
                for column in column_types.categorical:
                    top_value = df[column].mode(dropna=True)
                    categorical_rows.append(
                        {
                            "column": column,
                            "unique_values": df[column].nunique(dropna=True),
                            "most_frequent": top_value.iloc[0] if not top_value.empty else None,
                            "missing": int(df[column].isna().sum()),
                        }
                    )
                summaries["categorical"] = pd.DataFrame(categorical_rows)

            if column_types.temporal:
                temporal_rows = []
                for column in column_types.temporal:
                    temporal_rows.append(
                        {
                            "column": column,
                            "min_date": df[column].min(),
                            "max_date": df[column].max(),
                            "missing": int(df[column].isna().sum()),
                        }
                    )
                summaries["temporal"] = pd.DataFrame(temporal_rows)

            return summaries
        except Exception as exc:
            raise AnalysisError(f"No se pudieron calcular estadisticas: {exc}") from exc

    def correlation_matrix(
        self, df: pd.DataFrame, numeric_columns: list[str]
    ) -> pd.DataFrame:
        """Compute a Pearson correlation matrix for numeric variables."""
        try:
            if len(numeric_columns) < 2:
                return pd.DataFrame()
            return df[numeric_columns].corr(numeric_only=True).round(3)
        except Exception as exc:
            raise AnalysisError(f"No se pudo calcular la correlacion: {exc}") from exc

    def bivariate_relationships(
        self, df: pd.DataFrame, column_types: ColumnTypes
    ) -> dict[str, pd.DataFrame]:
        """Analyze pairwise relationships between compatible variable types."""
        try:
            relationships: dict[str, pd.DataFrame] = {}
            numeric_pairs = self._numeric_pair_relationships(df, column_types.numeric)
            categorical_numeric = self._categorical_numeric_relationships(
                df, column_types.categorical, column_types.numeric
            )

            if not numeric_pairs.empty:
                relationships["numeric_pairs"] = numeric_pairs
            if not categorical_numeric.empty:
                relationships["categorical_numeric"] = categorical_numeric

            return relationships
        except Exception as exc:
            raise AnalysisError(f"No se pudieron analizar relaciones bivariadas: {exc}") from exc

    def generate_insights(
        self,
        df: pd.DataFrame,
        column_types: ColumnTypes,
        correlations: pd.DataFrame,
        ai_results: dict[str, Any] | None = None,
    ) -> list[str]:
        """Generate dynamic Spanish text insights from analysis outputs."""
        insights: list[str] = []
        row_count, column_count = df.shape
        insights.append(
            f"El dataset contiene {row_count:,} filas y {column_count:,} columnas "
            f"despues de la limpieza basica."
        )

        insights.extend(self._correlation_insights(correlations))
        insights.extend(self._distribution_insights(df, column_types.numeric))

        if ai_results:
            insights.extend(self._ai_insights(ai_results))

        if len(insights) == 1:
            insights.append(
                "No se encontraron suficientes variables numericas para generar "
                "correlaciones o modelos automaticos confiables."
            )

        return insights

    def _numeric_pair_relationships(
        self, df: pd.DataFrame, numeric_columns: list[str]
    ) -> pd.DataFrame:
        """Return sorted numeric pair correlations."""
        rows = []
        for left, right in combinations(numeric_columns, 2):
            correlation = df[left].corr(df[right])
            if pd.notna(correlation):
                rows.append(
                    {
                        "variable_a": left,
                        "variable_b": right,
                        "correlation": round(float(correlation), 3),
                        "absolute_correlation": round(abs(float(correlation)), 3),
                    }
                )
        return pd.DataFrame(rows).sort_values(
            by="absolute_correlation", ascending=False, ignore_index=True
        ) if rows else pd.DataFrame()

    def _categorical_numeric_relationships(
        self,
        df: pd.DataFrame,
        categorical_columns: list[str],
        numeric_columns: list[str],
        max_categories: int = 12,
    ) -> pd.DataFrame:
        """Summarize numeric means across manageable categorical groups."""
        rows = []
        for category in categorical_columns:
            if df[category].nunique(dropna=True) > max_categories:
                continue
            for numeric in numeric_columns:
                grouped = df.groupby(category, observed=True)[numeric].mean()
                if grouped.empty:
                    continue
                rows.append(
                    {
                        "categorical_variable": category,
                        "numeric_variable": numeric,
                        "min_group_mean": round(float(grouped.min()), 3),
                        "max_group_mean": round(float(grouped.max()), 3),
                        "range_between_groups": round(float(grouped.max() - grouped.min()), 3),
                    }
                )
        return pd.DataFrame(rows).sort_values(
            by="range_between_groups", ascending=False, ignore_index=True
        ) if rows else pd.DataFrame()

    def _correlation_insights(self, correlations: pd.DataFrame) -> list[str]:
        """Create textual conclusions from the strongest correlations."""
        if correlations.empty:
            return []

        insights = []
        mask = np.triu(np.ones(correlations.shape), k=1).astype(bool)
        stacked = correlations.where(mask).stack().sort_values(
            key=lambda values: values.abs(), ascending=False
        )

        for (left, right), value in stacked.head(3).items():
            strength = self._correlation_strength(float(value))
            direction = "positiva" if value > 0 else "negativa"
            insights.append(
                f"Existe una correlacion {strength} {direction} de r={value:.3f} "
                f"entre '{left}' y '{right}'."
            )

        return insights

    def _distribution_insights(
        self, df: pd.DataFrame, numeric_columns: list[str]
    ) -> list[str]:
        """Describe notable numeric distribution properties."""
        insights = []
        for column in numeric_columns[:6]:
            mean = df[column].mean()
            median = df[column].median()
            std = df[column].std()
            if pd.isna(std) or std == 0:
                continue

            skew_ratio = abs(mean - median) / std
            if skew_ratio >= 0.5:
                direction = "hacia valores altos" if mean > median else "hacia valores bajos"
                insights.append(
                    f"La variable '{column}' muestra asimetria {direction}: "
                    f"media={mean:.2f}, mediana={median:.2f}."
                )

        return insights[:3]

    def _ai_insights(self, ai_results: dict[str, Any]) -> list[str]:
        """Create textual conclusions from clustering and anomaly detection."""
        insights = []

        clustering = ai_results.get("clustering")
        if clustering and clustering.get("success"):
            method = clustering.get("method")
            cluster_count = clustering.get("cluster_count")
            silhouette = clustering.get("silhouette_score")
            silhouette_text = (
                f" con silhouette={silhouette:.3f}" if silhouette is not None else ""
            )
            insights.append(
                f"El modelo {method} identifico {cluster_count} grupos principales"
                f"{silhouette_text}."
            )

        outliers = ai_results.get("outliers")
        if outliers and outliers.get("success"):
            count = outliers.get("outlier_count", 0)
            percentage = outliers.get("outlier_percentage", 0)
            method = outliers.get("method", "modelo de outliers")
            insights.append(
                f"El metodo {method} detecto {count:,} filas anomalas "
                f"({percentage:.2f}% del dataset)."
            )

        return insights

    def _correlation_strength(self, value: float) -> str:
        """Convert a Pearson coefficient into a readable strength label."""
        absolute = abs(value)
        if absolute >= 0.8:
            return "muy fuerte"
        if absolute >= 0.6:
            return "fuerte"
        if absolute >= 0.4:
            return "moderada"
        return "debil"
