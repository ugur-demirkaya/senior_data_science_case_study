from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Any


class ScoreRequest(BaseModel):
    transaction_id: int
    class Config:
        extra = "allow"


class ScoreResponse(BaseModel):
    transaction_id: int
    anomaly_score: float = 0.0
    context_adjustment: float = 0.0
    adjusted_score: float = 0.0
    final_score: float = 0.0
    risk_level: str = "low"
    layer_scores: dict[str, float] = Field(default_factory=dict)


class ExplainRequest(BaseModel):
    transaction_id: int | None = None
    anomaly_score: float = 0.0
    rule_explanation: str = ""
    context_explanation: str = ""
    transaction_info: dict[str, Any] = Field(default_factory=dict)


class ExplainResponse(BaseModel):
    explanation: str = ""
    rag_answer: str = ""
    llm_summary: str = ""
    sources: list[str] = Field(default_factory=list)


class RuleEvaluateRequest(BaseModel):
    transaction_id: int
    class Config:
        extra = "allow"


class RuleEvaluateResponse(BaseModel):
    transaction_id: int
    anomaly_score_raw: float = 0.0
    anomaly_score_adjusted: float = 0.0
    final_score: float = 0.0
    rules_triggered: list[dict[str, Any]] = Field(default_factory=list)
    rules_triggered_count: int = 0
    max_priority: int | None = None
    conflict_resolution: str = "max_boost"


class RAGQueryRequest(BaseModel):
    query: str
    n_results: int = 5


class RAGQueryResponse(BaseModel):
    query: str = ""
    answer: str = ""
    sources: list[str] = Field(default_factory=list)
    reasoning_steps: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str = "ok"
    orchestrator_model: str = ""
    worker_models: list[str] = Field(default_factory=list)
    agents: list[str] = Field(default_factory=list)
