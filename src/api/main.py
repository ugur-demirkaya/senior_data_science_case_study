from __future__ import annotations

import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from loguru import logger
from typing import Any

from src.container import Container
from src.api.schemas import (
    ScoreRequest,
    ScoreResponse,
    ExplainRequest,
    ExplainResponse,
    RuleEvaluateRequest,
    RuleEvaluateResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    HealthResponse,
)

container = Container()

_score_cache: dict[str, pd.DataFrame] = {}


def _load_score_cache() -> None:
    from config.settings import Settings
    settings = Settings()

    anomaly_path = settings.outputs_dir / "anomaly_scores.parquet"
    if anomaly_path.exists():
        available_cols = pd.read_parquet(anomaly_path).columns.tolist()
        load_cols = [c for c in ["TransactionID", "anomaly_score", "anomaly_column", "anomaly_multivariate", "anomaly_entity", "anomaly_temporal", "anomaly_supervized"] if c in available_cols]
        _score_cache["anomaly"] = pd.read_parquet(anomaly_path, columns=load_cols)
        logger.info(f"Loaded anomaly scores: {len(_score_cache['anomaly'])} rows")

    context_path = settings.outputs_dir / "context_adjusted_scores.parquet"
    if context_path.exists():
        available_cols = pd.read_parquet(context_path).columns.tolist()
        load_cols = [c for c in ["TransactionID", "anomaly_score_adjusted", "context_adjustment"] if c in available_cols]
        _score_cache["context"] = pd.read_parquet(context_path, columns=load_cols)
        logger.info(f"Loaded context scores: {len(_score_cache['context'])} rows")

    rule_path = settings.outputs_dir / "rule_evaluation.parquet"
    if rule_path.exists():
        available_cols = pd.read_parquet(rule_path).columns.tolist()
        load_cols = [c for c in available_cols if c in ("TransactionID", "isFraud", "anomaly_score_final", "anomaly_score_adjusted", "total_risk_boost", "rules_triggered_count") or c.startswith("rule_R")]
        _score_cache["rules"] = pd.read_parquet(rule_path, columns=load_cols)
        logger.info(f"Loaded rule evaluations: {len(_score_cache['rules'])} rows")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_score_cache()
    yield


app = FastAPI(
    title="Fraud & Anomaly Detection Platform",
    description="Multi-agent fraud detection with anomaly scoring, explainability, rule evaluation and RAG query",
    version="1.0.0",
    lifespan=lifespan,
)


def _lookup_transaction(transaction_id: int) -> dict[str, Any] | None:
    result: dict[str, Any] = {}

    if "anomaly" in _score_cache:
        df = _score_cache["anomaly"]
        tid_col = "TransactionID" if "TransactionID" in df.columns else None
        if tid_col:
            match = df[df[tid_col] == transaction_id]
            if match.empty:
                return None
            row = match.iloc[0]
            result["anomaly_score"] = float(row.get("anomaly_score", 0))
            result["layer_scores"] = {}
            for col in df.columns:
                if col.startswith("anomaly_") and not col.endswith("_normalized") and col != "anomaly_score":
                    result["layer_scores"][col.replace("anomaly_", "")] = float(row.get(col, 0))

    if "context" in _score_cache:
        df = _score_cache["context"]
        tid_col = "TransactionID" if "TransactionID" in df.columns else None
        if tid_col:
            match = df[df[tid_col] == transaction_id]
            if not match.empty:
                row = match.iloc[0]
                result["adjusted_score"] = float(row.get("anomaly_score_adjusted", 0))
                result["context_adjustment"] = float(row.get("context_adjustment", 0))

    if "rules" in _score_cache:
        df = _score_cache["rules"]
        tid_col = "TransactionID" if "TransactionID" in df.columns else None
        if tid_col:
            match = df[df[tid_col] == transaction_id]
            if not match.empty:
                row = match.iloc[0]
                result["final_score"] = float(row.get("anomaly_score_final", 0))
                result["rules_triggered_count"] = int(row.get("rules_triggered_count", 0))
                result["triggered_rules"] = []
                for col in [c for c in df.columns if c.startswith("rule_R")]:
                    val = float(row.get(col, 0))
                    if val > 0:
                        result["triggered_rules"].append({"rule_id": col.replace("rule_", ""), "boost": val})

    if not result:
        if "featured" in _score_cache:
            df = _score_cache["featured"]
            if "TransactionID" in df.columns:
                match = df[df["TransactionID"] == transaction_id]
                if match.empty:
                    return None
        return {"anomaly_score": 0.0, "layer_scores": {}, "adjusted_score": 0.0,
                "context_adjustment": 0.0, "final_score": 0.0, "rules_triggered_count": 0,
                "triggered_rules": []}

    result.setdefault("anomaly_score", 0.0)
    result.setdefault("layer_scores", {})
    result.setdefault("adjusted_score", 0.0)
    result.setdefault("context_adjustment", 0.0)
    result.setdefault("final_score", 0.0)
    result.setdefault("rules_triggered_count", 0)
    result.setdefault("triggered_rules", [])

    return result


def _get_transaction_info(transaction_id: int) -> dict[str, Any] | None:
    if "featured" not in _score_cache:
        settings = container.config()
        featured_path = settings.processed_dir / "featured_data.parquet"
        if featured_path.exists():
            _score_cache["featured"] = pd.read_parquet(featured_path)
            logger.info(f"Lazy-loaded featured data: {len(_score_cache['featured'])} rows")
    if "featured" not in _score_cache:
        return None
    df = _score_cache["featured"]
    if "TransactionID" not in df.columns:
        return None
    match = df[df["TransactionID"] == transaction_id]
    if match.empty:
        return None
    row = match.iloc[0]
    return {k: v for k, v in row.items() if isinstance(v, (int, float, str))}


def _compute_max_priority(triggered_rules: list[dict]) -> int | None:
    if not triggered_rules:
        return None
    rule_priorities = {
        "R001": 1, "R002": 1, "R007": 1,
        "R003": 2, "R004": 2, "R005": 2, "R008": 2, "R009": 2,
        "R006": 3, "R010": 3,
    }
    priorities = [rule_priorities.get(r["rule_id"], 99) for r in triggered_rules]
    return min(priorities) if priorities else None


@app.get("/health", response_model=HealthResponse)
def health_check():
    cache_loaded = len(_score_cache) > 0
    return HealthResponse(
        status="ok" if cache_loaded else "degraded",
        orchestrator_model="gemma4:e2b",
        worker_models=["qwen2.5:1.5b", "gemma3:1b"],
        agents=["data_agent", "feature_agent", "anomaly_agent", "rule_agent", "explain_agent"],
    )


@app.post("/score", response_model=ScoreResponse)
def score_transaction(req: ScoreRequest):
    try:
        lookup = _lookup_transaction(req.transaction_id)
        if lookup is None:
            raise HTTPException(status_code=404, detail=f"Transaction {req.transaction_id} not found")

        final_score = lookup.get("final_score", lookup.get("adjusted_score", lookup["anomaly_score"]))

        risk = "low"
        if final_score > 0.6:
            risk = "high"
        elif final_score > 0.35:
            risk = "medium"

        return ScoreResponse(
            transaction_id=req.transaction_id,
            anomaly_score=lookup["anomaly_score"],
            context_adjustment=lookup.get("context_adjustment", 0.0),
            adjusted_score=lookup.get("adjusted_score", lookup["anomaly_score"]),
            final_score=final_score,
            risk_level=risk,
            layer_scores=lookup.get("layer_scores", {}),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/score failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain", response_model=ExplainResponse)
def explain_transaction(req: ExplainRequest):
    try:
        txn_info = req.transaction_info
        if req.transaction_id and not txn_info:
            txn_info = _get_transaction_info(req.transaction_id) or {}

        rag = container.rag_pipeline()

        if req.rule_explanation or req.anomaly_score > 0.3:
            rag_result = rag.explain_transaction(txn_info, req.rule_explanation)
            explanation = rag_result.get("answer", "")
            sources_raw = rag_result.get("sources", [])
        else:
            explanation = "This transaction is assessed as low risk. Anomaly score is low and no rules were triggered."
            sources_raw = []

        sources = []
        for s in sources_raw:
            if isinstance(s, str):
                sources.append(s)
            elif isinstance(s, dict):
                sources.append(s.get("source", str(s)))

        prompt = f"""Summarize this fraud analysis for a business analyst in 2-3 sentences. Write your answer in Turkish:
Anomaly score: {req.anomaly_score:.4f}
Context: {req.context_explanation}
Rules: {req.rule_explanation}
RAG explanation: {explanation}"""

        try:
            import requests as http_requests
            settings = container.config()
            model = getattr(settings, "orchestrator_model", "gemma4:e2b")
            resp = http_requests.post(
                f"{settings.ollama_base_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=60,
            )
            llm_summary = resp.json().get("response", "")
        except Exception:
            llm_summary = ""

        return ExplainResponse(
            explanation=explanation,
            rag_answer=explanation,
            llm_summary=llm_summary,
            sources=sources,
        )
    except Exception as e:
        logger.error(f"/explain failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rules/evaluate", response_model=RuleEvaluateResponse)
def evaluate_rules(req: RuleEvaluateRequest):
    try:
        lookup = _lookup_transaction(req.transaction_id)
        if lookup is None:
            raise HTTPException(status_code=404, detail=f"Transaction {req.transaction_id} not found")

        triggered = lookup.get("triggered_rules", [])
        max_priority = _compute_max_priority(triggered)

        return RuleEvaluateResponse(
            transaction_id=req.transaction_id,
            anomaly_score_raw=lookup["anomaly_score"],
            anomaly_score_adjusted=lookup.get("adjusted_score", lookup["anomaly_score"]),
            final_score=lookup.get("final_score", lookup["anomaly_score"]),
            rules_triggered=triggered,
            rules_triggered_count=lookup.get("rules_triggered_count", len(triggered)),
            max_priority=max_priority,
            conflict_resolution="max_boost",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/rules/evaluate failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag/query", response_model=RAGQueryResponse)
def rag_query(req: RAGQueryRequest):
    try:
        rag = container.rag_pipeline()
        result = rag.query(req.query, top_k=req.n_results)
        raw_sources = result.get("sources", [])
        sources = []
        for s in raw_sources:
            if isinstance(s, str):
                sources.append(s)
            elif isinstance(s, dict):
                sources.append(s.get("source", str(s)))
        return RAGQueryResponse(
            query=req.query,
            answer=result.get("answer", ""),
            sources=sources,
            reasoning_steps=[],
        )
    except Exception as e:
        logger.error(f"/rag/query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
