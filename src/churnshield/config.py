"""Central configuration for data, training and artifacts."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Settings shared by training, evaluation and prediction."""

    random_state: int = 42
    n_samples: int = 6000
    test_size: float = 0.25
    threshold: float = 0.5
    artifacts_dir: Path = Path("artifacts")
    model_filename: str = "churnshield_model.joblib"
    report_json_filename: str = "evaluation_report.json"
    report_md_filename: str = "evaluation_report.md"

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / self.model_filename

    @property
    def report_json_path(self) -> Path:
        return self.artifacts_dir / self.report_json_filename

    @property
    def report_md_path(self) -> Path:
        return self.artifacts_dir / self.report_md_filename

    def validate(self) -> "Config":
        if self.n_samples < 100:
            raise ValueError("n_samples must be at least 100")
        if not 0.05 <= self.test_size <= 0.5:
            raise ValueError("test_size must be between 0.05 and 0.5")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        return self


DEFAULT_CONFIG = Config()
