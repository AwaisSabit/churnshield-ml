from churnshield.features import build_preprocessor, transformed_feature_names
from churnshield.models import MODEL_NAMES, build_models
from churnshield.schema import FEATURE_COLUMNS


def test_preprocessor_output_shape(frame):
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(frame[FEATURE_COLUMNS])
    assert transformed.shape[0] == len(frame)
    assert transformed.shape[1] == len(transformed_feature_names(preprocessor))


def test_feature_names_cover_categories(frame):
    preprocessor = build_preprocessor()
    preprocessor.fit(frame[FEATURE_COLUMNS])
    names = transformed_feature_names(preprocessor)
    assert "tenure_months" in names
    assert any(name.startswith("contract_type_") for name in names)


def test_unscaled_preprocessor_keeps_values(frame):
    preprocessor = build_preprocessor(scale_numeric=False)
    transformed = preprocessor.fit_transform(frame[FEATURE_COLUMNS].head(5))
    assert transformed[0, 0] == frame["tenure_months"].iloc[0]


def test_three_models_available():
    models = build_models()
    assert list(models) == MODEL_NAMES
    assert len(models) == 3


def test_each_model_is_a_pipeline_with_preprocessing():
    for pipeline in build_models().values():
        assert "preprocess" in pipeline.named_steps
        assert "model" in pipeline.named_steps
