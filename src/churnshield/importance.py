"""Feature importance for tree models, coefficients for logistic regression."""

import numpy as np

from .features import transformed_feature_names


def feature_importance(pipeline, top_n: int = 15) -> list:
    """Return the strongest features of a fitted pipeline, strongest first."""
    model = pipeline.named_steps["model"]
    names = transformed_feature_names(pipeline.named_steps["preprocess"])
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        kind = "importance"
    elif hasattr(model, "coef_"):
        values = np.asarray(model.coef_[0], dtype=float)
        kind = "coefficient"
    else:
        return []
    order = np.argsort(-np.abs(values))[:top_n]
    return [
        {"feature": names[i], kind: float(values[i])}
        for i in order
    ]
