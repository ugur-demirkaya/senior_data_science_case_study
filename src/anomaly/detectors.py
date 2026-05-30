from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from loguru import logger


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, df: pd.DataFrame) -> pd.Series:
        pass

    @abstractmethod
    def name(self) -> str:
        pass


class SupervizedDetector(BaseDetector):
    def __init__(self, model_path: str, artifacts_path: str):
        self.model = joblib.load(model_path)
        artifacts = joblib.load(artifacts_path)
        self.feature_columns = artifacts["feature_columns"]
        self.freq_maps = artifacts["freq_maps"]
        self.median_values = artifacts["median_values"]
        self.high_null_cols = artifacts["high_null_cols"]
        self.cat_cols = artifacts["cat_cols"]
        logger.info(f"SupervizedDetector: loaded model from {model_path}")
        logger.info(f"SupervizedDetector: {len(self.feature_columns)} expected features")

    def name(self) -> str:
        return "supervized"

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()

        high_null_drop = [c for c in self.high_null_cols if c in X.columns]
        if high_null_drop:
            X = X.drop(columns=high_null_drop)

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        for col in num_cols:
            if col in self.median_values:
                X[col] = X[col].fillna(self.median_values[col])
            else:
                X[col] = X[col].fillna(0)

        cat_present = [c for c in self.cat_cols if c in X.columns]
        for col in cat_present:
            X[col] = X[col].fillna("missing")

        for col, freq_map in self.freq_maps.items():
            if col in X.columns:
                X[f"{col}_freq"] = X[col].map(freq_map).fillna(0)

        if "TransactionAmt" in X.columns and "TransactionAmt_log" not in X.columns:
            X["TransactionAmt_log"] = np.log1p(X["TransactionAmt"].fillna(0))

        X = X.drop(columns=[c for c in cat_present if c in X.columns], errors="ignore")

        drop_extra = {"TransactionID", "isFraud", "TransactionDT"}
        X = X.drop(columns=[c for c in drop_extra if c in X.columns], errors="ignore")

        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0.0

        X = X[self.feature_columns]

        return X

    def detect(self, df: pd.DataFrame) -> pd.Series:
        logger.info(f"SupervizedDetector: running on {len(df)} rows")
        try:
            X = self._preprocess(df)
            proba = self.model.predict_proba(X)[:, 1]
            scores = pd.Series(proba, index=df.index)
            logger.info(f"SupervizedDetector: score range [{scores.min():.4f}, {scores.max():.4f}], mean={scores.mean():.4f}")
            return scores
        except Exception as e:
            logger.error(f"SupervizedDetector: failed - {e}")
            return pd.Series(0.0, index=df.index)


class ColumnDetector(BaseDetector):
    def __init__(self, top_n: int = 30, contamination: float = 0.01):
        self.top_n = top_n
        self.contamination = contamination

    def name(self) -> str:
        return "column"

    def detect(self, df: pd.DataFrame) -> pd.Series:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = {"TransactionID", "isFraud", "TransactionDT"}
        numeric_cols = [c for c in numeric_cols if c not in exclude]

        variances = df[numeric_cols].var().sort_values(ascending=False)
        selected = variances.head(self.top_n).index.tolist()

        logger.info(f"ColumnDetector: selecting top {len(selected)} columns by variance")

        scores = pd.Series(0.0, index=df.index)
        valid_cols = []

        for col in selected:
            series = df[col].dropna()
            if series.nunique() <= 1 or len(series) < 100:
                continue
            valid_cols.append(col)

        if not valid_cols:
            logger.warning("ColumnDetector: no valid columns found")
            return scores

        X = df[valid_cols].fillna(df[valid_cols].median())
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X)

        iso = IsolationForest(contamination=self.contamination, random_state=42, n_jobs=-1)
        preds = iso.fit_predict(X_scaled)
        raw_scores = iso.score_samples(X_scaled)

        min_s, max_s = raw_scores.min(), raw_scores.max()
        if max_s - min_s > 1e-8:
            normalized = (raw_scores - min_s) / (max_s - min_s)
        else:
            normalized = np.zeros_like(raw_scores)

        scores = pd.Series(1.0 - normalized, index=df.index)
        logger.info(f"ColumnDetector: score range [{scores.min():.4f}, {scores.max():.4f}], mean={scores.mean():.4f}")
        return scores


class MultivariateDetector(BaseDetector):
    def __init__(self, n_features: int = 50, contamination: float = 0.01):
        self.n_features = n_features
        self.contamination = contamination

    def name(self) -> str:
        return "multivariate"

    def detect(self, df: pd.DataFrame) -> pd.Series:
        feature_cols = self._select_features(df)
        if not feature_cols:
            logger.warning("MultivariateDetector: no features selected")
            return pd.Series(0.0, index=df.index)

        logger.info(f"MultivariateDetector: using {len(feature_cols)} features")

        X = df[feature_cols].fillna(df[feature_cols].median())
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X)

        iso = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1,
            n_estimators=200,
        )
        raw_scores = iso.fit_predict(X_scaled)
        scores_raw = iso.score_samples(X_scaled)

        min_s, max_s = scores_raw.min(), scores_raw.max()
        if max_s - min_s > 1e-8:
            normalized = (scores_raw - min_s) / (max_s - min_s)
        else:
            normalized = np.zeros_like(scores_raw)

        scores = pd.Series(1.0 - normalized, index=df.index)
        logger.info(f"MultivariateDetector: score range [{scores.min():.4f}, {scores.max():.4f}], mean={scores.mean():.4f}")
        return scores

    def _select_features(self, df: pd.DataFrame) -> list[str]:
        engineered_features = [
            "txn_hour", "day_of_week", "is_weekend", "is_night", "is_business_hours",
            "time_since_last_txn", "txn_count_prior",
            "user_expanding_mean", "user_expanding_std", "user_expanding_count",
            "amount_zscore", "amount_ratio_to_mean", "user_amount_cv",
            "card_addr_freq", "card_n_addr", "email_domain_match",
            "country_card_freq", "user_n_device_types",
            "c_cols_sum", "c_cols_mean", "c_cols_std",
            "d_cols_null_count", "d_cols_mean", "m_cols_match_count",
            "geo_risk_score", "is_foreign",
        ]
        available = [c for c in engineered_features if c in df.columns]

        if len(available) < 10:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            exclude = {"TransactionID", "isFraud", "TransactionDT"}
            numeric_cols = [c for c in numeric_cols if c not in exclude]
            variances = df[numeric_cols].var().sort_values(ascending=False)
            extra = [c for c in variances.head(self.n_features).index if c not in available]
            available.extend(extra[: self.n_features - len(available)])

        return available[:self.n_features]


class EntityDetector(BaseDetector):
    def __init__(self, entity_col: str = "card1"):
        self.entity_col = entity_col

    def name(self) -> str:
        return "entity"

    def detect(self, df: pd.DataFrame) -> pd.Series:
        scores = pd.Series(0.0, index=df.index)

        if self.entity_col not in df.columns:
            logger.warning(f"EntityDetector: {self.entity_col} not found")
            return scores

        amt_col = "TransactionAmt"
        if "amount_zscore" in df.columns:
            zscore_abs = df["amount_zscore"].abs()
        elif amt_col in df.columns and "user_expanding_mean" in df.columns:
            std = df["user_expanding_std"].replace(0, np.nan)
            zscore_abs = ((df[amt_col] - df["user_expanding_mean"]) / std).abs().fillna(0)
        else:
            return scores

        zscore_score = np.minimum(zscore_abs / 5.0, 1.0)

        ratio_score = pd.Series(0.0, index=df.index)
        if "amount_ratio_to_mean" in df.columns:
            ratio_score = np.minimum(df["amount_ratio_to_mean"] / 10.0, 1.0)

        count_score = pd.Series(0.0, index=df.index)
        if "user_expanding_count" in df.columns:
            count_score = 1.0 / (1.0 + df["user_expanding_count"])

        device_score = pd.Series(0.0, index=df.index)
        if "user_n_device_types" in df.columns:
            device_score = np.minimum(df["user_n_device_types"] / 5.0, 1.0)

        scores = 0.35 * zscore_score + 0.25 * ratio_score + 0.20 * count_score + 0.20 * device_score
        logger.info(f"EntityDetector: score range [{scores.min():.4f}, {scores.max():.4f}], mean={scores.mean():.4f}")
        return scores


class TemporalDetector(BaseDetector):
    def __init__(self):
        pass

    def name(self) -> str:
        return "temporal"

    def detect(self, df: pd.DataFrame) -> pd.Series:
        scores = pd.Series(0.0, index=df.index)

        night_score = pd.Series(0.0, index=df.index)
        if "is_night" in df.columns:
            night_score = df["is_night"] * 0.3

        weekend_score = pd.Series(0.0, index=df.index)
        if "is_weekend" in df.columns:
            weekend_score = df["is_weekend"] * 0.15

        velocity_score = pd.Series(0.0, index=df.index)
        if "time_since_last_txn" in df.columns:
            ts = df["time_since_last_txn"]
            velocity_score = np.where(ts == -1, 0.2, np.where(ts < 300, 0.5, np.where(ts < 3600, 0.2, 0.0)))

        hour_deviation_score = pd.Series(0.0, index=df.index)
        if "txn_hour" in df.columns and "card1" in df.columns:
            hour_mode = df.groupby("card1")["txn_hour"].transform(
                lambda x: x.expanding(min_periods=1).apply(lambda w: w.mode().iloc[0] if len(w.mode()) > 0 else 12)
            )
            hour_deviation = (df["txn_hour"] - hour_mode).abs()
            hour_deviation_score = np.minimum(hour_deviation / 12.0, 1.0) * 0.25

        scores = night_score + weekend_score + velocity_score + hour_deviation_score
        scores = np.minimum(scores, 1.0)
        logger.info(f"TemporalDetector: score range [{scores.min():.4f}, {scores.max():.4f}], mean={scores.mean():.4f}")
        return scores
