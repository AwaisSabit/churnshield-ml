"""The three candidate models, each wrapped in its own pipeline."""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import build_preprocessor

MODEL_NAMES = ["logistic_regression", "random_forest", "gradient_boosting"]


def build_models(random_state: int = 42) -> dict:
    """Return unfitted pipelines keyed by model name."""
    return {
        "logistic_regression": Pipeline([
            ("preprocess", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "random_forest": Pipeline([
            ("preprocess", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2,
                random_state=random_state, n_jobs=-1,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("preprocess", build_preprocessor(scale_numeric=False)),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.06, max_iter=300, max_leaf_nodes=31,
                random_state=random_state,
            )),
        ]),
    }
