import pandas as pd
import numpy as np
from loguru import logger


class ScoreAggregator:
    def __init__(self, weights: dict[str, float] | None = None):
        self.weights = weights or {
            "column": 0.15,
            "multivariate": 0.35,
            "entity": 0.30,
            "temporal": 0.20,
        }
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-6:
            self.weights = {k: v / total for k, v in self.weights.items()}
            logger.info(f"Weights normalized to sum=1.0: {self.weights}")

    def normalize(self, scores: pd.Series) -> pd.Series:
        min_s = float(scores.min())
        max_s = float(scores.max())
        if max_s - min_s < 1e-8:
            return pd.Series(0.0, index=scores.index)
        normalized = (scores - min_s) / (max_s - min_s)
        return normalized

    def aggregate(self, layer_scores: dict[str, pd.Series]) -> tuple[pd.Series, dict[str, pd.Series]]:
        normalized_scores = {}
        for name, scores in layer_scores.items():
            normalized_scores[name] = self.normalize(scores)
            logger.info(
                f"Aggregator: {name} normalized range "
                f"[{normalized_scores[name].min():.4f}, {normalized_scores[name].max():.4f}]"
            )

        final_score = pd.Series(0.0, index=next(iter(layer_scores.values())).index)
        for name, weight in self.weights.items():
            if name in normalized_scores:
                final_score += weight * normalized_scores[name]
            else:
                logger.warning(f"Aggregator: weight for '{name}' set but no score provided")

        logger.info(
            f"Aggregator: final score range [{final_score.min():.4f}, {final_score.max():.4f}], "
            f"mean={final_score.mean():.4f}"
        )
        return final_score, normalized_scores
