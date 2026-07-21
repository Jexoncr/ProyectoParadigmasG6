"""Machine learning utilities for clustering and anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any
import warnings

import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores.*",
    category=UserWarning,
)

from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


class AIEngineError(Exception):
    """Raised when an AI/ML operation cannot be completed."""


@dataclass(frozen=True)
class ModelInput:
    """Prepared numerical matrix and source column names for ML models."""

    matrix: np.ndarray
    columns: list[str]


class AIEngine:
    """Run automatic clustering and outlier detection on numeric data."""

    def prepare_numeric_matrix(
        self, df: pd.DataFrame, numeric_columns: list[str]
    ) -> ModelInput:
        """Prepare a scaled numeric matrix suitable for scikit-learn models."""
        try:
            usable_columns = [
                column
                for column in numeric_columns
                if column in df.columns and df[column].nunique(dropna=True) > 1
            ]

            if not usable_columns:
                raise AIEngineError(
                    "No hay columnas numericas con variabilidad suficiente."
                )

            numeric_df = df[usable_columns].replace([np.inf, -np.inf], np.nan)
            numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))
            scaled = StandardScaler().fit_transform(numeric_df)
            return ModelInput(matrix=scaled, columns=usable_columns)
        except AIEngineError:
            raise
        except Exception as exc:
            raise AIEngineError(f"No se pudo preparar la matriz numerica: {exc}") from exc

    def run_kmeans_auto(
        self, df: pd.DataFrame, numeric_columns: list[str], max_k: int = 8
    ) -> dict[str, Any]:
        """Run K-Means with automatic cluster count selection by silhouette."""
        try:
            model_input = self.prepare_numeric_matrix(df, numeric_columns)
            sample_count = model_input.matrix.shape[0]

            if sample_count < 3:
                raise AIEngineError("K-Means requiere al menos 3 filas validas.")

            upper_k = min(max_k, sample_count - 1)
            candidate_ks = range(2, upper_k + 1)
            best_result: dict[str, Any] | None = None

            for k in candidate_ks:
                model = KMeans(n_clusters=k, random_state=42, n_init="auto")
                labels = model.fit_predict(model_input.matrix)
                if len(set(labels)) < 2:
                    continue

                score = silhouette_score(model_input.matrix, labels)
                if best_result is None or score > best_result["silhouette_score"]:
                    best_result = {
                        "model": model,
                        "labels": labels,
                        "silhouette_score": float(score),
                        "cluster_count": int(k),
                    }

            if best_result is None:
                raise AIEngineError("No se encontro una solucion K-Means estable.")

            return {
                "success": True,
                "method": "K-Means",
                "labels": best_result["labels"],
                "cluster_count": best_result["cluster_count"],
                "silhouette_score": best_result["silhouette_score"],
                "features": model_input.columns,
            }
        except AIEngineError as exc:
            return {"success": False, "method": "K-Means", "error": str(exc)}
        except Exception as exc:
            return {"success": False, "method": "K-Means", "error": str(exc)}

    def run_dbscan(
        self, df: pd.DataFrame, numeric_columns: list[str], eps: float = 0.8
    ) -> dict[str, Any]:
        """Run DBSCAN as an alternative density-based clustering method."""
        try:
            model_input = self.prepare_numeric_matrix(df, numeric_columns)
            if model_input.matrix.shape[0] < 5:
                raise AIEngineError("DBSCAN requiere al menos 5 filas validas.")

            min_samples = max(3, min(10, int(np.sqrt(model_input.matrix.shape[0]))))
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(model_input.matrix)
            cluster_labels = {label for label in labels if label != -1}

            score = None
            if len(set(labels)) > 1 and len(cluster_labels) >= 2:
                score = float(silhouette_score(model_input.matrix, labels))

            return {
                "success": True,
                "method": "DBSCAN",
                "labels": labels,
                "cluster_count": len(cluster_labels),
                "noise_count": int(np.sum(labels == -1)),
                "silhouette_score": score,
                "features": model_input.columns,
                "eps": eps,
                "min_samples": min_samples,
            }
        except AIEngineError as exc:
            return {"success": False, "method": "DBSCAN", "error": str(exc)}
        except Exception as exc:
            return {"success": False, "method": "DBSCAN", "error": str(exc)}

    def detect_outliers_isolation_forest(
        self,
        df: pd.DataFrame,
        numeric_columns: list[str],
        contamination: str | float = "auto",
    ) -> dict[str, Any]:
        """Detect anomalous rows with Isolation Forest."""
        try:
            model_input = self.prepare_numeric_matrix(df, numeric_columns)
            if model_input.matrix.shape[0] < 10:
                raise AIEngineError(
                    "Isolation Forest requiere al menos 10 filas para ser util."
                )

            model = IsolationForest(
                contamination=contamination,
                random_state=42,
                n_estimators=200,
            )
            raw_labels = model.fit_predict(model_input.matrix)
            scores = model.decision_function(model_input.matrix)
            outlier_mask = raw_labels == -1

            return self._outlier_result(
                method="Isolation Forest",
                outlier_mask=outlier_mask,
                scores=scores,
                features=model_input.columns,
                extra={"labels": raw_labels},
            )
        except AIEngineError as exc:
            return {"success": False, "method": "Isolation Forest", "error": str(exc)}
        except Exception as exc:
            return {"success": False, "method": "Isolation Forest", "error": str(exc)}

    def detect_outliers_iqr(
        self, df: pd.DataFrame, numeric_columns: list[str]
    ) -> dict[str, Any]:
        """Detect row-level anomalies using the interquartile range rule."""
        try:
            usable_columns = [column for column in numeric_columns if column in df.columns]
            if not usable_columns:
                raise AIEngineError("No hay columnas numericas para aplicar IQR.")

            numeric_df = df[usable_columns].replace([np.inf, -np.inf], np.nan)
            q1 = numeric_df.quantile(0.25)
            q3 = numeric_df.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            column_outliers = (numeric_df.lt(lower) | numeric_df.gt(upper)).fillna(False)
            outlier_mask = column_outliers.any(axis=1).to_numpy()
            scores = column_outliers.sum(axis=1).to_numpy()

            per_column = {
                column: int(column_outliers[column].sum()) for column in usable_columns
            }
            most_affected = max(per_column, key=per_column.get) if per_column else None

            return self._outlier_result(
                method="IQR",
                outlier_mask=outlier_mask,
                scores=scores,
                features=usable_columns,
                extra={
                    "per_column": per_column,
                    "most_affected_column": most_affected,
                },
            )
        except AIEngineError as exc:
            return {"success": False, "method": "IQR", "error": str(exc)}
        except Exception as exc:
            return {"success": False, "method": "IQR", "error": str(exc)}

    def add_results_to_dataframe(
        self,
        df: pd.DataFrame,
        clustering_result: dict[str, Any] | None = None,
        outlier_result: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Return a copy of the dataset with model labels appended."""
        enriched = df.copy()

        if clustering_result and clustering_result.get("success"):
            enriched["cluster"] = clustering_result["labels"]

        if outlier_result and outlier_result.get("success"):
            enriched["is_outlier"] = outlier_result["outlier_mask"]
            enriched["outlier_score"] = outlier_result["scores"]

        return enriched

    def _outlier_result(
        self,
        method: str,
        outlier_mask: np.ndarray,
        scores: np.ndarray,
        features: list[str],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a consistent output dictionary for outlier methods."""
        outlier_count = int(np.sum(outlier_mask))
        total = int(len(outlier_mask))
        result = {
            "success": True,
            "method": method,
            "outlier_mask": outlier_mask,
            "scores": scores,
            "outlier_count": outlier_count,
            "outlier_percentage": (outlier_count / total * 100) if total else 0,
            "features": features,
        }
        if extra:
            result.update(extra)
        return result
