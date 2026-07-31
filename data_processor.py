"""Utilities for loading, typing, and cleaning tabular datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class DataProcessingError(Exception):
    """Raised when a dataset cannot be loaded or prepared safely."""


@dataclass(frozen=True)
class ColumnTypes:
    """Detected variable groups for a tabular dataset."""

    numeric: list[str]
    categorical: list[str]
    temporal: list[str]

    def as_dict(self) -> dict[str, list[str]]:
        """Return the column groups as a serializable dictionary."""
        return {
            "numeric": self.numeric,
            "categorical": self.categorical,
            "temporal": self.temporal,
        }


class DataProcessor:
    """Load datasets and apply conservative automatic preparation steps."""

    SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

    def load_file(self, file: Any) -> pd.DataFrame:
        """Load a CSV or Excel file into a DataFrame.

        Args:
            file: A Streamlit uploaded file or a local filesystem path.

        Returns:
            A pandas DataFrame with the loaded data.

        Raises:
            DataProcessingError: If the file format is unsupported or unreadable.
        """
        try:
            filename = getattr(file, "name", str(file))
            extension = Path(filename).suffix.lower()

            if extension not in self.SUPPORTED_EXTENSIONS:
                raise DataProcessingError(
                    "Formato no soportado. Usa archivos CSV, XLSX o XLS."
                )

            if extension == ".csv":
                return self._read_csv_with_fallback(file)

            return pd.read_excel(file)
        except DataProcessingError:
            raise
        except Exception as exc:
            raise DataProcessingError(
                f"No se pudo cargar el archivo. Detalle tecnico: {exc}"
            ) from exc

    def infer_column_types(self, df: pd.DataFrame) -> ColumnTypes:
        """Classify columns into numeric, categorical, and temporal groups.

        Date-like object columns are detected by safely attempting datetime
        parsing on non-null values. Low-cardinality numeric columns are kept as
        categorical when they behave like encoded labels.
        """
        if df.empty:
            return ColumnTypes(numeric=[], categorical=[], temporal=[])

        numeric: list[str] = []
        categorical: list[str] = []
        temporal: list[str] = []

        for column in df.columns:
            series = df[column]

            if pd.api.types.is_datetime64_any_dtype(series):
                temporal.append(column)
                continue

            if pd.api.types.is_numeric_dtype(series):
                unique_count = series.nunique(dropna=True)
                unique_ratio = unique_count / max(len(series.dropna()), 1)
                if unique_count <= 12 and unique_ratio <= 0.08:
                    categorical.append(column)
                else:
                    numeric.append(column)
                continue

            if self._looks_temporal(series):
                temporal.append(column)
            else:
                categorical.append(column)

        return ColumnTypes(numeric=numeric, categorical=categorical, temporal=temporal)

    def clean_data(
        self, df: pd.DataFrame, column_types: ColumnTypes | None = None
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Clean a dataset without making destructive analytical assumptions.

        The method removes fully empty rows/columns, trims text, converts
        temporal columns, imputes missing values, and removes duplicate rows.
        """
        try:
            if df is None or df.empty:
                raise DataProcessingError("El dataset esta vacio.")

            cleaned = df.copy()
            original_shape = cleaned.shape

            cleaned = cleaned.dropna(axis=0, how="all")
            cleaned = cleaned.dropna(axis=1, how="all")

            for column in cleaned.select_dtypes(include=["object", "string"]).columns:
                cleaned[column] = cleaned[column].astype("string").str.strip()
                cleaned[column] = cleaned[column].replace({"": pd.NA, "nan": pd.NA})

            types = column_types or self.infer_column_types(cleaned)

            for column in types.temporal:
                if column in cleaned.columns:
                    cleaned[column] = pd.to_datetime(
                        cleaned[column], errors="coerce", format="mixed"
                    )

            missing_before = int(cleaned.isna().sum().sum())
            cleaned = self._impute_missing_values(cleaned, types)
            duplicates_before = int(cleaned.duplicated().sum())
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)

            report = {
                "original_shape": original_shape,
                "cleaned_shape": cleaned.shape,
                "removed_rows": original_shape[0] - cleaned.shape[0],
                "removed_columns": original_shape[1] - cleaned.shape[1],
                "missing_values_before": missing_before,
                "missing_values_after": int(cleaned.isna().sum().sum()),
                "duplicates_removed": duplicates_before,
            }
            return cleaned, report
        except DataProcessingError:
            raise
        except Exception as exc:
            raise DataProcessingError(
                f"No se pudo limpiar el dataset. Detalle tecnico: {exc}"
            ) from exc

    def _read_csv_with_fallback(self, file: Any) -> pd.DataFrame:
        """Read CSV files using common encodings and separator inference."""
        encodings = ["utf-8-sig", "utf-8", "latin-1"]
        last_error: Exception | None = None

        for encoding in encodings:
            try:
                if hasattr(file, "seek"):
                    file.seek(0)

                df = pd.read_csv(
                    file,
                    encoding=encoding,
                    sep=None,
                    engine="python"
                )

                df.columns = (
                    df.columns.astype(str)
                    .str.replace("\ufeff", "", regex=False)
                    .str.strip()
                )

                return df

            except Exception as exc:
                last_error = exc

        raise DataProcessingError(
            f"No se pudo leer el CSV con codificaciones comunes: {last_error}"
        )

    def _looks_temporal(self, series: pd.Series, threshold: float = 0.75) -> bool:
        """Estimate whether a non-numeric column contains dates or timestamps."""
        non_null = series.dropna()
        if non_null.empty:
            return False

        sample = non_null.astype(str).head(250)
        parsed = pd.to_datetime(sample, errors="coerce", utc=False, format="mixed")
        return float(parsed.notna().mean()) >= threshold

    def _impute_missing_values(
        self, df: pd.DataFrame, column_types: ColumnTypes
    ) -> pd.DataFrame:
        """Fill missing values using type-aware defaults."""
        cleaned = df.copy()

        for column in column_types.numeric:
            if column in cleaned.columns:
                median = cleaned[column].median()
                fill_value = 0 if pd.isna(median) else median
                cleaned[column] = cleaned[column].fillna(fill_value)

        for column in column_types.categorical:
            if column in cleaned.columns:
                mode = cleaned[column].mode(dropna=True)
                fill_value = mode.iloc[0] if not mode.empty else "Desconocido"
                cleaned[column] = cleaned[column].fillna(fill_value)

        for column in column_types.temporal:
            if column in cleaned.columns:
                cleaned[column] = cleaned[column].ffill().bfill()

        numeric_columns = cleaned.select_dtypes(include=[np.number]).columns
        for column in numeric_columns:
            cleaned[column] = cleaned[column].replace([np.inf, -np.inf], np.nan)
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

        return cleaned
