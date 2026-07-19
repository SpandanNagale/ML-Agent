"""
DatasetSchema — Comprehensive schema object produced by SchemaInspectorAgent.
Contains everything learned from probing the actual downloaded CSV.
"""

from dataclasses import dataclass, field


@dataclass
class DatasetSchema:
    """Detailed schema of a downloaded dataset."""

    # Basic structure
    columns: list = field(default_factory=list)
    dtypes: dict = field(default_factory=dict)  # column_name -> dtype string
    rows_sampled: int = 0
    total_rows: int = 0

    # Quality analysis
    null_counts: dict = field(default_factory=dict)  # column_name -> null count
    null_percentages: dict = field(default_factory=dict)  # column_name -> null %
    unique_counts: dict = field(default_factory=dict)  # column_name -> unique count

    # Column classification
    target_column: str = ""
    suspected_id_columns: list = field(default_factory=list)  # columns to drop
    suspected_text_columns: list = field(default_factory=list)
    timestamp_columns: list = field(default_factory=list)
    high_cardinality_categoricals: list = field(default_factory=list)  # > 50 unique values
    low_cardinality_categoricals: list = field(default_factory=list)  # <= 50 unique values
    numeric_columns: list = field(default_factory=list)
    constant_columns: list = field(default_factory=list)  # 0-1 unique values

    # Value distributions (top 5 values per categorical column)
    value_distributions: dict = field(default_factory=dict)

    # File format
    file_format: str = "csv"  # csv, tsv, zip, other
    has_headers: bool = True
    separator: str = ","
    encoding: str = "utf-8"

    # Validation
    is_valid: bool = True
    validation_errors: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "columns": self.columns,
            "dtypes": self.dtypes,
            "rows_sampled": self.rows_sampled,
            "total_rows": self.total_rows,
            "null_counts": self.null_counts,
            "null_percentages": self.null_percentages,
            "unique_counts": self.unique_counts,
            "target_column": self.target_column,
            "suspected_id_columns": self.suspected_id_columns,
            "suspected_text_columns": self.suspected_text_columns,
            "timestamp_columns": self.timestamp_columns,
            "high_cardinality_categoricals": self.high_cardinality_categoricals,
            "low_cardinality_categoricals": self.low_cardinality_categoricals,
            "numeric_columns": self.numeric_columns,
            "constant_columns": self.constant_columns,
            "value_distributions": self.value_distributions,
            "file_format": self.file_format,
            "has_headers": self.has_headers,
            "separator": self.separator,
            "encoding": self.encoding,
            "is_valid": self.is_valid,
            "validation_errors": self.validation_errors,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetSchema":
        schema = cls()
        for key, value in data.items():
            if hasattr(schema, key):
                setattr(schema, key, value)
        return schema
