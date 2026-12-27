"""Preprocessing pipeline: scale numbers, one-hot encode categories."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import BOOLEAN_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Return an unfitted ColumnTransformer for the customer schema.

    Tree models do not need scaling, so callers can turn it off; the
    logistic regression pipeline keeps it on.
    """
    numeric_steps = [("scaler", StandardScaler())] if scale_numeric else []
    numeric = Pipeline(numeric_steps) if numeric_steps else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("boolean", "passthrough", BOOLEAN_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def transformed_feature_names(preprocessor: ColumnTransformer) -> list:
    """Readable names for the columns the preprocessor produces."""
    names = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder":
            continue
        if name == "categorical":
            names.extend(transformer.get_feature_names_out(columns))
        else:
            names.extend(columns)
    return [str(n) for n in names]
