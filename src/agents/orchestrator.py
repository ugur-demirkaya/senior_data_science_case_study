from __future__ import annotations

import json
import requests
import pandas as pd
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger
from typing import Any

from src.agents.message_bus import Message, MessageBus, MessageType


class BaseAgent(ABC):
    def __init__(self, name: str, ollama_base_url: str, ollama_model: str,
                 message_bus: MessageBus | None = None):
        self.name = name
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.message_bus = message_bus

    @abstractmethod
    def run(self, data: dict) -> dict:
        pass

    def handle_message(self, message: Message) -> Message | None:
        if message.msg_type == MessageType.TASK:
            result = self.run(message.payload)
            return message.reply(MessageType.RESULT, result)
        elif message.msg_type == MessageType.QUERY:
            answer = self.on_query(message.payload)
            return message.reply(MessageType.RESULT, answer)
        return None

    def on_query(self, payload: dict) -> dict:
        return {"agent": self.name, "status": "no_query_handler"}

    def register(self, bus: MessageBus) -> None:
        self.message_bus = bus
        bus.subscribe(self.name, self.handle_message)

    def query_agent(self, target: str, query: dict) -> dict | None:
        if self.message_bus is None:
            logger.error(f"{self.name}: no message bus configured")
            return None
        responses = self.message_bus.send(
            self.name, target, MessageType.QUERY, query
        )
        if responses and responses[0].msg_type == MessageType.RESULT:
            return responses[0].payload
        return None

    def delegate_task(self, target: str, task_data: dict) -> dict | None:
        if self.message_bus is None:
            logger.error(f"{self.name}: no message bus configured")
            return None
        logger.info(f"{self.name}: delegating task to {target}")
        responses = self.message_bus.send(
            self.name, target, MessageType.DELEGATE, task_data
        )
        if responses and responses[0].msg_type == MessageType.RESULT:
            return responses[0].payload
        return None

    def broadcast_info(self, payload: dict) -> list[Message]:
        if self.message_bus is None:
            return []
        return self.message_bus.broadcast(
            self.name, MessageType.BROADCAST, payload
        )

    def send_message(self, receiver: str, msg_type: MessageType,
                     payload: dict[str, Any]) -> list[Message]:
        if self.message_bus is None:
            return []
        return self.message_bus.send(self.name, receiver, msg_type, payload)

    def _call_llm(self, prompt: str, num_predict: int = 512) -> str:
        url = f"{self.ollama_base_url}/api/generate"
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": num_predict},
        }
        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "")
        except Exception as e:
            logger.error(f"Agent {self.name} LLM call failed: {e}")
            return f"LLM error: {str(e)}"


class DataAgent(BaseAgent):
    def __init__(self, ollama_base_url: str, ollama_model: str,
                 data_loader: Any, data_profiler: Any,
                 message_bus: MessageBus | None = None):
        super().__init__("data_agent", ollama_base_url, ollama_model, message_bus)
        self.data_loader = data_loader
        self.data_profiler = data_profiler

    def run(self, data: dict) -> dict:
        logger.info("DataAgent: starting data loading and profiling")
        df = self.data_loader.load()

        quality = self.data_loader.quality_report(df)
        col_types = self.data_loader.infer_types(df)
        cardinality = self.data_loader.analyze_cardinality(df, col_types)

        summary = {
            "shape": list(df.shape),
            "columns_with_nulls": quality["columns_with_nulls"],
            "high_null_columns": quality["high_null_columns"],
            "type_distribution": quality["type_distribution"],
            "high_cardinality_count": len(quality["high_cardinality_columns"]),
            "duplicate_rows": quality["duplicate_rows"],
        }

        prompt = f"""Analyze this dataset summary and provide a brief assessment in 2-3 sentences. Write your answer in Turkish:
Shape: {summary['shape']}
Columns with nulls: {summary['columns_with_nulls']}
High null columns (>50%): {summary['high_null_columns']}
Type distribution: {summary['type_distribution']}
Duplicates: {summary['duplicate_rows']}"""

        llm_assessment = self._call_llm(prompt)

        self.broadcast_info({
            "event": "data_loaded",
            "shape": summary["shape"],
            "high_null_ratio": summary["high_null_columns"] / max(summary["shape"][1], 1),
        })

        result = {
            "agent": self.name,
            "status": "success",
            "summary": summary,
            "llm_assessment": llm_assessment,
        }
        logger.info(f"DataAgent: complete - shape={summary['shape']}")
        return result

    def on_query(self, payload: dict) -> dict:
        query_type = payload.get("query_type", "")
        if query_type == "data_quality":
            try:
                df = self.data_loader.load_processed()
                quality = self.data_loader.quality_report(df)
                return {"agent": self.name, "status": "success", "quality": quality}
            except Exception as e:
                return {"agent": self.name, "status": "error", "message": str(e)}
        elif query_type == "shape":
            try:
                df = self.data_loader.load_processed()
                return {"agent": self.name, "status": "success", "shape": list(df.shape)}
            except Exception as e:
                return {"agent": self.name, "status": "error", "message": str(e)}
        return {"agent": self.name, "status": "unknown_query"}


class FeatureAgent(BaseAgent):
    def __init__(self, ollama_base_url: str, ollama_model: str,
                 feature_engineer: Any,
                 message_bus: MessageBus | None = None):
        super().__init__("feature_agent", ollama_base_url, ollama_model, message_bus)
        self.feature_engineer = feature_engineer

    def run(self, data: dict) -> dict:
        logger.info("FeatureAgent: starting feature engineering")

        df = data.get("dataframe")
        if df is None:
            return {"agent": self.name, "status": "error", "message": "No dataframe provided"}

        data_quality = self.query_agent("data_agent", {"query_type": "data_quality"})
        if data_quality and data_quality.get("status") == "success":
            high_null_cols = data_quality["quality"].get("high_null_columns", 0)
            count = high_null_cols if isinstance(high_null_cols, int) else len(high_null_cols)
            logger.info(f"FeatureAgent: received quality info from data_agent - {count} high-null cols")

        df_featured = self.feature_engineer.build_all(df)
        self.feature_engineer.save_features(df_featured)

        orig_cols = data.get("original_columns", set())
        new_cols = [c for c in df_featured.columns if c not in orig_cols]

        temporal = [c for c in new_cols if any(k in c for k in ["txn_", "is_", "day_of", "time_since"])]
        entity = [c for c in new_cols if any(k in c for k in ["user_", "amount_"])]
        relational = [c for c in new_cols if any(k in c for k in ["card_", "email_", "c_cols", "d_cols", "m_cols", "country_"])]
        context = [c for c in new_cols if any(k in c for k in ["geo_", "is_foreign", "product_", "night_high", "weekend_high"])]

        summary = {
            "total_new_features": len(new_cols),
            "temporal": len(temporal),
            "entity": len(entity),
            "relational": len(relational),
            "context": len(context),
            "final_shape": list(df_featured.shape),
        }

        prompt = f"""Analyze these engineered features and assess their quality for fraud detection in 2-3 sentences. Write your answer in Turkish:
Total new features: {summary['total_new_features']}
Temporal features: {temporal}
Entity features: {entity}
Relational features: {relational}
Context features: {context}"""

        llm_assessment = self._call_llm(prompt)

        self.broadcast_info({
            "event": "features_built",
            "total_new_features": len(new_cols),
            "feature_categories": {
                "temporal": len(temporal),
                "entity": len(entity),
                "relational": len(relational),
                "context": len(context),
            },
        })

        result = {
            "agent": self.name,
            "status": "success",
            "summary": summary,
            "llm_assessment": llm_assessment,
            "dataframe": df_featured,
        }
        logger.info(f"FeatureAgent: complete - {len(new_cols)} new features")
        return result

    def on_query(self, payload: dict) -> dict:
        query_type = payload.get("query_type", "")
        if query_type == "feature_list":
            try:
                df = self.feature_engineer.load_features()
                feature_cols = [c for c in df.columns if c.startswith(("txn_", "user_", "amount_", "card_", "geo_", "is_foreign", "product_"))]
                return {"agent": self.name, "status": "success", "feature_count": len(feature_cols), "features": feature_cols[:20]}
            except Exception as e:
                return {"agent": self.name, "status": "error", "message": str(e)}
        return {"agent": self.name, "status": "unknown_query"}


class AnomalyAgent(BaseAgent):
    def __init__(self, ollama_base_url: str, ollama_model: str,
                 anomaly_engine: Any,
                 message_bus: MessageBus | None = None):
        super().__init__("anomaly_agent", ollama_base_url, ollama_model, message_bus)
        self.anomaly_engine = anomaly_engine

    def run(self, data: dict) -> dict:
        logger.info("AnomalyAgent: starting anomaly detection")

        df = data.get("dataframe")
        if df is None:
            return {"agent": self.name, "status": "error", "message": "No dataframe provided"}

        feature_info = self.query_agent("feature_agent", {"query_type": "feature_list"})
        if feature_info and feature_info.get("status") == "success":
            logger.info(f"AnomalyAgent: received feature info from feature_agent - {feature_info.get('feature_count', 0)} features available")

        scores_df = self.anomaly_engine.detect(df)

        try:
            merged = df[["TransactionID"]].copy()
            if "isFraud" in df.columns:
                merged["isFraud"] = df["isFraud"].values
            for col in scores_df.columns:
                merged[col] = scores_df[col].values
            self.anomaly_engine.save_results(merged)
        except Exception as e:
            logger.warning(f"AnomalyAgent: failed to save results - {e}")

        summary = {
            "score_mean": float(scores_df["anomaly_score"].mean()),
            "score_std": float(scores_df["anomaly_score"].std()),
            "score_min": float(scores_df["anomaly_score"].min()),
            "score_max": float(scores_df["anomaly_score"].max()),
        }

        if "isFraud" in df.columns:
            combined = pd.concat([df[["isFraud"]], scores_df[["anomaly_score"]]], axis=1)
            fraud_mean = combined[combined["isFraud"] == 1]["anomaly_score"].mean()
            normal_mean = combined[combined["isFraud"] == 0]["anomaly_score"].mean()
            summary["fraud_mean"] = float(fraud_mean)
            summary["normal_mean"] = float(normal_mean)
            summary["separation"] = float(fraud_mean - normal_mean)

        prompt = f"""Assess these anomaly detection results in 2-3 sentences. Write your answer in Turkish:
Overall score: mean={summary['score_mean']:.4f}, std={summary['score_std']:.4f}
Score range: [{summary['score_min']:.4f}, {summary['score_max']:.4f}]
Fraud mean: {summary.get('fraud_mean', 'N/A')}
Normal mean: {summary.get('normal_mean', 'N/A')}
Separation: {summary.get('separation', 'N/A')}"""

        llm_assessment = self._call_llm(prompt)

        high_risk_pct = float((scores_df["anomaly_score"] > 0.5).mean() * 100)
        if high_risk_pct > 5:
            logger.info(f"AnomalyAgent: high risk rate {high_risk_pct:.1f}% - delegating top-5 analysis to explain_agent")
            top_indices = scores_df["anomaly_score"].nlargest(5).index.tolist()
            explain_input = {
                "transaction_info": {"top_high_risk_indices": top_indices},
                "anomaly_score": float(scores_df["anomaly_score"].mean()),
                "rule_explanation": f"High anomaly rate: {high_risk_pct:.1f}% of transactions above 0.5",
                "context_explanation": "Agent-to-agent delegation from anomaly_agent",
            }
            explain_result = self.delegate_task("explain_agent", explain_input)
            if explain_result:
                summary["explain_delegation"] = "delegated_to_explain_agent"
                summary["explain_summary"] = explain_result.get("llm_summary", "")[:200]

        self.broadcast_info({
            "event": "anomaly_detected",
            "score_mean": summary["score_mean"],
            "high_risk_pct": high_risk_pct,
        })

        result = {
            "agent": self.name,
            "status": "success",
            "summary": summary,
            "llm_assessment": llm_assessment,
            "scores": scores_df,
        }
        logger.info(f"AnomalyAgent: complete - mean={summary['score_mean']:.4f}")
        return result

    def on_query(self, payload: dict) -> dict:
        query_type = payload.get("query_type", "")
        if query_type == "score_stats":
            try:
                scores_df = pd.read_parquet(self.anomaly_engine.settings.outputs_dir / "anomaly_scores.parquet")
                if "anomaly_score" in scores_df.columns:
                    return {
                        "agent": self.name, "status": "success",
                        "mean": float(scores_df["anomaly_score"].mean()),
                        "std": float(scores_df["anomaly_score"].std()),
                    }
            except Exception as e:
                return {"agent": self.name, "status": "error", "message": str(e)}
        return {"agent": self.name, "status": "unknown_query"}


class RuleAgent(BaseAgent):
    def __init__(self, ollama_base_url: str, ollama_model: str,
                 context_engine: Any, rule_engine: Any,
                 message_bus: MessageBus | None = None):
        super().__init__("rule_agent", ollama_base_url, ollama_model, message_bus)
        self.context_engine = context_engine
        self.rule_engine = rule_engine

    def run(self, data: dict) -> dict:
        logger.info("RuleAgent: starting context adjustment and rule evaluation")

        df = data.get("dataframe")
        anomaly_score = data.get("anomaly_score")
        if df is None or anomaly_score is None:
            return {"agent": self.name, "status": "error", "message": "Missing dataframe or anomaly_score"}

        anomaly_info = self.query_agent("anomaly_agent", {"query_type": "score_stats"})
        if anomaly_info and anomaly_info.get("status") == "success":
            logger.info(f"RuleAgent: received anomaly stats from anomaly_agent - mean={anomaly_info.get('mean', 'N/A')}")

        context_result = self.context_engine.adjust(df, anomaly_score)
        rule_result = self.rule_engine.evaluate_with_score(df, context_result["anomaly_score_adjusted"])

        try:
            context_result_with_id = context_result.copy()
            context_result_with_id.insert(0, "TransactionID", df["TransactionID"].values)
            if "isFraud" in df.columns:
                context_result_with_id.insert(1, "isFraud", df["isFraud"].values)
            self.context_engine.save_results(context_result_with_id)
        except Exception as e:
            logger.warning(f"RuleAgent: failed to save context results - {e}")

        try:
            rule_result_with_id = rule_result.copy()
            rule_result_with_id.insert(0, "TransactionID", df["TransactionID"].values)
            if "isFraud" in df.columns:
                rule_result_with_id.insert(1, "isFraud", df["isFraud"].values)
            self.rule_engine.save_results(rule_result_with_id)
        except Exception as e:
            logger.warning(f"RuleAgent: failed to save rule results - {e}")

        summary = {
            "context_adjustment_mean": float(context_result["context_adjustment"].mean()),
            "rules_triggered_total": int((rule_result["rules_triggered_count"] > 0).sum()),
            "final_score_mean": float(rule_result["anomaly_score_final"].mean()),
        }

        rule_hits = {}
        for col in [c for c in rule_result.columns if c.startswith("rule_R")]:
            hits = int((rule_result[col] > 0).sum())
            if hits > 0:
                rule_hits[col] = hits
        summary["rule_hits"] = rule_hits

        prompt = f"""Assess these context and rule evaluation results in 2-3 sentences. Write your answer in Turkish:
Mean context adjustment: {summary['context_adjustment_mean']:.4f}
Transactions with triggered rules: {summary['rules_triggered_total']}
Final score mean: {summary['final_score_mean']:.4f}
Rule hits: {rule_hits}"""

        llm_assessment = self._call_llm(prompt)

        priority1_hits = sum(v for k, v in rule_hits.items() if k in ("rule_R001", "rule_R002", "rule_R007"))
        if priority1_hits > 0:
            logger.info(f"RuleAgent: {priority1_hits} priority-1 rule hits - delegating risk summary to explain_agent")
            explain_input = {
                "transaction_info": {"priority1_hits": priority1_hits},
                "anomaly_score": summary["final_score_mean"],
                "rule_explanation": f"Priority-1 rules triggered: R001(high_amt_foreign), R002(velocity), R007(cross_country). Total hits: {priority1_hits}",
                "context_explanation": "Agent-to-agent delegation from rule_agent",
            }
            explain_result = self.delegate_task("explain_agent", explain_input)
            if explain_result:
                summary["explain_delegation"] = "delegated_to_explain_agent"
                summary["explain_summary"] = explain_result.get("llm_summary", "")[:200]

        self.broadcast_info({
            "event": "rules_evaluated",
            "final_score_mean": summary["final_score_mean"],
            "rules_triggered_total": summary["rules_triggered_total"],
        })

        result = {
            "agent": self.name,
            "status": "success",
            "summary": summary,
            "llm_assessment": llm_assessment,
            "context_result": context_result,
            "rule_result": rule_result,
        }
        logger.info(f"RuleAgent: complete - {summary['rules_triggered_total']} rows with rules")
        return result


class ExplainAgent(BaseAgent):
    def __init__(self, ollama_base_url: str, ollama_model: str,
                 rag_pipeline: Any,
                 message_bus: MessageBus | None = None):
        super().__init__("explain_agent", ollama_base_url, ollama_model, message_bus)
        self.rag_pipeline = rag_pipeline

    def handle_message(self, message: Message) -> Message | None:
        if message.msg_type in (MessageType.TASK, MessageType.DELEGATE):
            result = self.run(message.payload)
            return message.reply(MessageType.RESULT, result)
        elif message.msg_type == MessageType.QUERY:
            answer = self.on_query(message.payload)
            return message.reply(MessageType.RESULT, answer)
        elif message.msg_type == MessageType.BROADCAST:
            logger.info(f"ExplainAgent: received broadcast from {message.sender}: {message.payload.get('event', '')}")
            return None
        return None

    def run(self, data: dict) -> dict:
        logger.info("ExplainAgent: generating explanations")

        transaction_info = data.get("transaction_info", {})
        rule_explanation = data.get("rule_explanation", "")
        anomaly_score = data.get("anomaly_score", 0)
        context_explanation = data.get("context_explanation", "")

        if rule_explanation or anomaly_score > 0.3:
            rag_result = self.rag_pipeline.explain_transaction(transaction_info, rule_explanation)
            explanation = rag_result.get("answer", "")
        else:
            explanation = "This transaction is assessed as low risk. Anomaly score is low and no rules were triggered."

        prompt = f"""Summarize this fraud analysis for a business analyst in 2-3 sentences. Write your answer in Turkish:
Anomaly score: {anomaly_score:.4f}
Context: {context_explanation}
Rules: {rule_explanation}
RAG explanation: {explanation}"""

        llm_summary = self._call_llm(prompt)

        result = {
            "agent": self.name,
            "status": "success",
            "explanation": explanation,
            "llm_summary": llm_summary,
        }
        logger.info("ExplainAgent: complete")
        return result

    def on_query(self, payload: dict) -> dict:
        query_type = payload.get("query_type", "")
        if query_type == "explain_rule":
            rule_desc = payload.get("rule_description", "")
            rag_result = self.rag_pipeline.query(f"Explain this fraud rule: {rule_desc}")
            return {"agent": self.name, "status": "success", "explanation": rag_result.get("answer", "")}
        return {"agent": self.name, "status": "unknown_query"}


class Orchestrator:
    def __init__(self, settings: Any, data_loader: Any, data_profiler: Any,
                 feature_engineer: Any, anomaly_engine: Any,
                 context_engine: Any, rule_engine: Any, rag_pipeline: Any):
        self.settings = settings
        self.bus = MessageBus()

        ollama_url = settings.ollama_base_url
        orchestrator_model = settings.orchestrator_model
        worker_small = settings.worker_model_small
        worker_medium = settings.worker_model_medium

        self.agents: dict[str, BaseAgent] = {
            "data_agent": DataAgent(ollama_url, worker_small, data_loader, data_profiler),
            "feature_agent": FeatureAgent(ollama_url, worker_medium, feature_engineer),
            "anomaly_agent": AnomalyAgent(ollama_url, worker_medium, anomaly_engine),
            "rule_agent": RuleAgent(ollama_url, worker_medium, context_engine, rule_engine),
            "explain_agent": ExplainAgent(ollama_url, worker_small, rag_pipeline),
        }

        for agent in self.agents.values():
            agent.register(self.bus)

        self.orchestrator_model = orchestrator_model
        self.ollama_base_url = ollama_url

        logger.info(
            f"Orchestrator: {len(self.agents)} agents registered | "
            f"orchestrator={orchestrator_model}, workers={worker_small}/{worker_medium}"
        )

    def _delegate_via_llm(self, pipeline_state: dict) -> dict[str, list[str]]:
        agent_descriptions = {
            "data_agent": "Loads, profiles, and assesses data quality",
            "feature_agent": "Engineers temporal, entity, relational, context features",
            "anomaly_agent": "Runs multi-strategy anomaly detection",
            "rule_agent": "Adjusts context scores and evaluates YAML rules",
            "explain_agent": "Generates RAG-powered explanations for transactions",
        }

        completed = pipeline_state.get("completed", [])
        available = [a for a in self.agents if a not in completed]

        if not available:
            return {"sequential": [], "parallel": []}

        prompt = f"""You are a fraud detection orchestrator. Based on the pipeline state, decide which agents should run next.
Group agents that can run in PARALLEL (no dependency between them) and those that must run SEQUENTIALLY.

Available agents:
{chr(10).join(f'- {a}: {d}' for a, d in agent_descriptions.items() if a in available)}

Already completed: {completed}
Current data available: {list(pipeline_state.get('data', {}).keys())}

Respond with ONLY a JSON object with two keys:
- "parallel": array of agent names that can run concurrently
- "sequential": array of agent names that must run in order (if no parallelism possible)

Example: {{"parallel": ["anomaly_agent", "rule_agent"], "sequential": []}}
Or: {{"parallel": [], "sequential": ["data_agent", "feature_agent"]}}
No explanation needed."""

        url = f"{self.ollama_base_url}/api/generate"
        payload = {
            "model": self.orchestrator_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 256},
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            raw = response.json().get("response", "").strip()

            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                parsed = json.loads(raw[start:end])
                parallel = [a for a in parsed.get("parallel", []) if a in available]
                sequential = [a for a in parsed.get("sequential", []) if a in available]
                if parallel or sequential:
                    plan = self._validate_plan(
                        {"parallel": parallel, "sequential": sequential},
                        pipeline_state,
                    )
                    return plan
        except Exception as e:
            logger.warning(f"Orchestrator LLM delegation failed: {e}, using fallback")

        fallback = ["data_agent", "feature_agent", "anomaly_agent", "rule_agent"]
        remaining = [a for a in fallback if a in available]
        return {"parallel": [], "sequential": remaining}

    def _validate_plan(self, plan: dict, pipeline_state: dict) -> dict:
        completed = set(pipeline_state.get("completed", []))
        has_data = "dataframe_loaded" in pipeline_state.get("data", {})
        has_features = "features_built" in pipeline_state.get("data", {})
        has_scores = "anomaly_scores_loaded" in pipeline_state.get("data", {})

        deps = {
            "data_agent": set(),
            "feature_agent": {"data_agent"},
            "anomaly_agent": {"feature_agent"},
            "rule_agent": {"anomaly_agent"},
            "explain_agent": set(),
        }
        sat = completed | has_data * {"data_agent"} | has_features * {"feature_agent"} | has_scores * {"anomaly_agent"}

        valid_parallel = []
        valid_sequential = []
        all_agents = plan.get("parallel", []) + plan.get("sequential", [])

        for agent_name in all_agents:
            unsatisfied = deps.get(agent_name, set()) - sat
            if unsatisfied:
                valid_sequential.append(agent_name)
            else:
                if agent_name in plan.get("parallel", []):
                    valid_parallel.append(agent_name)
                else:
                    valid_sequential.append(agent_name)

        return {"parallel": valid_parallel, "sequential": valid_sequential}

    def _run_agent(self, agent_name: str, task_payload: dict) -> tuple[str, dict]:
        agent = self.agents[agent_name]
        responses = self.bus.send(
            "orchestrator", agent_name, MessageType.TASK, task_payload
        )

        if responses and responses[0].msg_type == MessageType.RESULT:
            return agent_name, responses[0].payload
        elif responses and responses[0].msg_type == MessageType.ERROR:
            return agent_name, {"status": "error", "error": responses[0].payload}
        return agent_name, {"status": "error", "message": "No response"}

    def run_full_pipeline(self, sample_size: int | None = None) -> dict:
        logger.info("Orchestrator: starting full pipeline with LLM delegation + parallel execution")

        if sample_size:
            self.settings.sample_size = sample_size

        self.bus.reset()
        pipeline_state: dict[str, Any] = {
            "completed": [],
            "data": {},
            "results": {},
        }

        df = None
        scores = None

        while True:
            plan = self._delegate_via_llm(pipeline_state)
            parallel_agents = plan.get("parallel", [])
            sequential_agents = plan.get("sequential", [])

            if not parallel_agents and not sequential_agents:
                logger.info("Orchestrator: no more agents to run, pipeline complete")
                break

            if parallel_agents:
                logger.info(f"Orchestrator: running agents in PARALLEL: {parallel_agents}")
                with ThreadPoolExecutor(max_workers=len(parallel_agents)) as executor:
                    futures = {}
                    for agent_name in parallel_agents:
                        task_payload = self._build_task_payload(agent_name, df, scores, pipeline_state)
                        futures[executor.submit(self._run_agent, agent_name, task_payload)] = agent_name

                    for future in as_completed(futures):
                        agent_name, agent_result = future.result()
                        self._process_result(agent_name, agent_result, pipeline_state)

                        if agent_name == "data_agent" and agent_result.get("status") == "success":
                            df = self._load_dataframe()
                            pipeline_state["data"]["dataframe_loaded"] = True
                        elif agent_name == "feature_agent" and agent_result.get("status") == "success":
                            df = self._load_featured_dataframe()
                            pipeline_state["data"]["features_built"] = True
                        elif agent_name == "anomaly_agent" and agent_result.get("status") == "success":
                            scores = self._load_anomaly_scores()
                            pipeline_state["data"]["anomaly_scores_loaded"] = True

            for agent_name in sequential_agents:
                task_payload = self._build_task_payload(agent_name, df, scores, pipeline_state)
                agent_name_key, agent_result = self._run_agent(agent_name, task_payload)
                self._process_result(agent_name_key, agent_result, pipeline_state)

                if agent_name_key == "data_agent" and agent_result.get("status") == "success":
                    df = self._load_dataframe()
                    pipeline_state["data"]["dataframe_loaded"] = True
                elif agent_name_key == "feature_agent" and agent_result.get("status") == "success":
                    df = self._load_featured_dataframe()
                    pipeline_state["data"]["features_built"] = True
                elif agent_name_key == "anomaly_agent" and agent_result.get("status") == "success":
                    scores = self._load_anomaly_scores()
                    pipeline_state["data"]["anomaly_scores_loaded"] = True

                if agent_result.get("status") != "success" and agent_name_key == "data_agent":
                    logger.error("DataAgent failed, stopping pipeline")
                    break

        msg_history = self.bus.get_history(limit=200)
        agent_to_agent_msgs = [
            m for m in msg_history
            if m.sender != "orchestrator" and m.receiver != "orchestrator"
            and m.sender != "*" and m.receiver != "*"
        ]

        logger.info(
            f"Orchestrator: pipeline complete | "
            f"completed={pipeline_state['completed']} | "
            f"total_messages={len(msg_history)} | "
            f"agent_to_agent={len(agent_to_agent_msgs)}"
        )
        return pipeline_state["results"]

    def _process_result(self, agent_name: str, agent_result: dict,
                        pipeline_state: dict) -> None:
        pipeline_state["results"][agent_name] = {
            k: v for k, v in agent_result.items()
            if k not in ("dataframe", "scores", "context_result", "rule_result")
        }
        pipeline_state["completed"].append(agent_name)

    def run_explain(self, transaction_info: dict, anomaly_score: float,
                    rule_explanation: str = "", context_explanation: str = "") -> dict:
        logger.info("Orchestrator: running explain agent for single transaction")

        explain_input = {
            "transaction_info": transaction_info,
            "anomaly_score": anomaly_score,
            "rule_explanation": rule_explanation,
            "context_explanation": context_explanation,
        }

        responses = self.bus.send(
            "orchestrator", "explain_agent", MessageType.TASK, explain_input
        )

        if responses and responses[0].msg_type == MessageType.RESULT:
            return responses[0].payload

        return {"agent": "explain_agent", "status": "error", "message": "No response from explain agent"}

    def _build_task_payload(self, agent_name: str, df: Any, scores: Any,
                            pipeline_state: dict) -> dict:
        if agent_name == "data_agent":
            return {}

        elif agent_name == "feature_agent":
            if df is not None:
                return {"dataframe": df, "original_columns": set(df.columns)}
            return {"dataframe": None}

        elif agent_name == "anomaly_agent":
            if df is not None:
                featured = self._load_featured_dataframe()
                return {"dataframe": featured if featured is not None else df}
            return {"dataframe": None}

        elif agent_name == "rule_agent":
            if df is not None and scores is not None:
                featured = self._load_featured_dataframe()
                anomaly_s = scores if scores is not None else pd.Series(0, index=df.index)
                return {
                    "dataframe": featured if featured is not None else df,
                    "anomaly_score": anomaly_s,
                }
            return {"dataframe": None, "anomaly_score": None}

        elif agent_name == "explain_agent":
            return pipeline_state.get("explain_input", {})

        return {}

    def _load_dataframe(self) -> pd.DataFrame | None:
        try:
            from src.container import Container
            return Container().data_loader().load_processed()
        except Exception as e:
            logger.error(f"Failed to load dataframe: {e}")
            return None

    def _load_featured_dataframe(self) -> pd.DataFrame | None:
        try:
            path = self.settings.processed_dir / "featured_data.parquet"
            if path.exists():
                return pd.read_parquet(path)
        except Exception as e:
            logger.error(f"Failed to load featured dataframe: {e}")
        return None

    def _load_anomaly_scores(self) -> pd.Series | None:
        try:
            path = self.settings.outputs_dir / "anomaly_scores.parquet"
            if path.exists():
                df = pd.read_parquet(path)
                if "anomaly_score" in df.columns:
                    return df["anomaly_score"]
        except Exception as e:
            logger.error(f"Failed to load anomaly scores: {e}")
        return None

    def get_agent(self, name: str) -> BaseAgent | None:
        return self.agents.get(name)

    def list_agents(self) -> list[str]:
        return list(self.agents.keys())

    def get_message_history(self, agent_name: str | None = None,
                            msg_type: MessageType | None = None,
                            limit: int = 50) -> list[Message]:
        return self.bus.get_history(agent_name, msg_type, limit)
