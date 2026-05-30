import pandas as pd
from loguru import logger
from typing import Any
from src.anomaly.detectors import (
    BaseDetector, ColumnDetector, MultivariateDetector,
    EntityDetector, TemporalDetector, SupervizedDetector,
)
from src.anomaly.aggregator import ScoreAggregator


class AnomalyEngine:
    def __init__(self, settings: Any):
        self.settings = settings
        self.detectors: list[BaseDetector] = []
        self.aggregator = ScoreAggregator(weights=settings.anomaly_weights)
        self._layer_scores: dict[str, pd.Series] = {}
        self._setup_detectors()

    def _setup_detectors(self) -> None:
        self.detectors = [
            ColumnDetector(top_n=30, contamination=0.01),
            MultivariateDetector(n_features=50, contamination=0.01),
            EntityDetector(entity_col="card1"),
            TemporalDetector(),
        ]

        model_path = self.settings.outputs_dir / "supervized_model.pkl"
        artifacts_path = self.settings.outputs_dir / "supervized_artifacts.pkl"
        if model_path.exists() and artifacts_path.exists():
            try:
                self.detectors.append(
                    SupervizedDetector(str(model_path), str(artifacts_path))
                )
                logger.info("AnomalyEngine: supervized detector added (5 detectors)")
            except Exception as e:
                logger.warning(f"AnomalyEngine: failed to load supervized model - {e}")
        else:
            logger.info("AnomalyEngine: no supervized model found, using 4 unsupervised detectors")

        logger.info(f"AnomalyEngine: {len(self.detectors)} detectors initialized")

    def add_detector(self, detector: BaseDetector) -> None:
        self.detectors.append(detector)
        logger.info(f"AnomalyEngine: added detector '{detector.name()}'")

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"AnomalyEngine: running detection on {len(df)} rows with {len(self.detectors)} detectors")

        self._layer_scores = {}

        for detector in self.detectors:
            logger.info(f"AnomalyEngine: running {detector.name()} detector...")
            scores = detector.detect(df)
            self._layer_scores[detector.name()] = scores

        final_score, normalized = self.aggregator.aggregate(self._layer_scores)

        result = pd.DataFrame(index=df.index)
        result["anomaly_score"] = final_score
        for name, scores in self._layer_scores.items():
            result[f"anomaly_{name}"] = scores
        for name, norm_scores in normalized.items():
            result[f"anomaly_{name}_normalized"] = norm_scores

        logger.info(
            f"AnomalyEngine: detection complete. Final score stats: "
            f"min={final_score.min():.4f}, max={final_score.max():.4f}, "
            f"mean={final_score.mean():.4f}, std={final_score.std():.4f}"
        )
        return result

    def get_layer_scores(self) -> dict[str, pd.Series]:
        return self._layer_scores

    def save_results(self, df: pd.DataFrame) -> None:
        output_path = self.settings.outputs_dir / "anomaly_scores.parquet"
        self.settings.outputs_dir.mkdir(parents=True, exist_ok=True)

        anomaly_cols = [c for c in df.columns if c.startswith("anomaly_")]
        save_cols = ["TransactionID", "isFraud"] + anomaly_cols
        save_cols = [c for c in save_cols if c in df.columns]

        df[save_cols].to_parquet(output_path, index=False)
        logger.info(f"Saved anomaly scores to {output_path}")
