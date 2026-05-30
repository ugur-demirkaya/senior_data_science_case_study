import sys
import io
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import time
import pandas as pd
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

print("=" * 60)
print("  HUCRE 13: AGENT SYSTEM TEST")
print("=" * 60)

all_test_results = {}

# ========================================
# TEST 1: MessageBus Unit Test
# ========================================
print("\n[1/7] MessageBus unit test...")

from src.agents.message_bus import Message, MessageBus, MessageType

bus = MessageBus()
test_results_1 = []

# 1a: Subscribe + Publish
received = []
def handler_a(msg: Message) -> Message | None:
    received.append(msg)
    return msg.reply(MessageType.RESULT, {"ack": True, "payload_size": len(str(msg.payload))})

bus.subscribe("agent_a", handler_a)

msg = Message(sender="orchestrator", receiver="agent_a", msg_type=MessageType.TASK, payload={"task": "test"})
responses = bus.publish(msg)

test_1a = {
    "test": "subscribe_publish",
    "passed": len(received) == 1 and len(responses) == 1,
    "received_count": len(received),
    "response_type": responses[0].msg_type.value if responses else None,
}
test_results_1.append(test_1a)
print(f"  subscribe_publish: {'PASS' if test_1a['passed'] else 'FAIL'}")

# 1b: Query
def handler_b(msg: Message) -> Message | None:
    if msg.msg_type == MessageType.QUERY:
        return msg.reply(MessageType.RESULT, {"answer": "data_quality_ok", "null_cols": 15})
    return None

bus.subscribe("agent_b", handler_b)
query_responses = bus.send("agent_a", "agent_b", MessageType.QUERY, {"query_type": "data_quality"})

test_1b = {
    "test": "query_response",
    "passed": len(query_responses) == 1 and query_responses[0].payload.get("answer") == "data_quality_ok",
    "answer": query_responses[0].payload.get("answer") if query_responses else None,
}
test_results_1.append(test_1b)
print(f"  query_response: {'PASS' if test_1b['passed'] else 'FAIL'}")

# 1c: Broadcast
broadcast_received = []
def handler_c1(msg: Message) -> Message | None:
    broadcast_received.append(msg.receiver)
    return None

def handler_c2(msg: Message) -> Message | None:
    broadcast_received.append(msg.receiver)
    return None

bus.subscribe("agent_c1", handler_c1)
bus.subscribe("agent_c2", handler_c2)
bus.broadcast("orchestrator", MessageType.BROADCAST, {"event": "data_loaded"})

test_1c = {
    "test": "broadcast",
    "passed": len(broadcast_received) == 2,
    "receivers": broadcast_received,
}
test_results_1.append(test_1c)
print(f"  broadcast: {'PASS' if test_1c['passed'] else 'FAIL'} ({len(broadcast_received)} receivers)")

# 1d: Error handling
def handler_error(msg: Message) -> Message | None:
    raise ValueError("test error")

bus.subscribe("agent_err", handler_error)
error_responses = bus.send("orchestrator", "agent_err", MessageType.TASK, {"x": 1})

test_1d = {
    "test": "error_handling",
    "passed": len(error_responses) == 1 and error_responses[0].msg_type == MessageType.ERROR,
    "error_msg": error_responses[0].payload.get("error", "") if error_responses else None,
}
test_results_1.append(test_1d)
print(f"  error_handling: {'PASS' if test_1d['passed'] else 'FAIL'}")

# 1e: History
history = bus.get_history(limit=100)
test_1e = {
    "test": "history",
    "passed": len(history) > 0,
    "total_messages": len(history),
}
test_results_1.append(test_1e)
print(f"  history: {'PASS' if test_1e['passed'] else 'FAIL'} ({len(history)} messages)")

# 1f: Delegate message type
delegate_received = []
def handler_del(msg: Message) -> Message | None:
    if msg.msg_type == MessageType.DELEGATE:
        delegate_received.append(msg.payload)
        return msg.reply(MessageType.RESULT, {"delegated": True, "result": "explanation_done"})
    return None

bus.subscribe("agent_del", handler_del)
del_responses = bus.send("anomaly_agent", "agent_del", MessageType.DELEGATE, {"task": "explain_top5"})

test_1f = {
    "test": "delegate",
    "passed": len(del_responses) == 1 and del_responses[0].payload.get("delegated") == True,
    "result": del_responses[0].payload.get("result") if del_responses else None,
}
test_results_1.append(test_1f)
print(f"  delegate: {'PASS' if test_1f['passed'] else 'FAIL'}")

# 1g: Reply chain (parent_id)
test_1g = {
    "test": "reply_chain",
    "passed": responses[0].parent_id == msg.message_id,
    "original_id": msg.message_id,
    "reply_parent_id": responses[0].parent_id if responses else None,
}
test_results_1.append(test_1g)
print(f"  reply_chain: {'PASS' if test_1g['passed'] else 'FAIL'}")

all_test_results["message_bus_unit"] = {
    "total": len(test_results_1),
    "passed": sum(1 for t in test_results_1 if t["passed"]),
    "details": test_results_1,
}

print(f"  MessageBus: {sum(1 for t in test_results_1 if t['passed'])}/{len(test_results_1)} PASSED")

# ========================================
# TEST 2: Agent Registration
# ========================================
print("\n[2/7] Agent registration test...")

from src.container import Container

container = Container()
settings = container.config()

data_loader = container.data_loader()
data_profiler = container.data_profiler()
feature_engineer = container.feature_engineer()
anomaly_engine = container.anomaly_engine()
context_engine = container.context_engine()
rule_engine = container.rule_engine()
rag_pipeline = container.rag_pipeline()

from src.agents.orchestrator import (
    BaseAgent, DataAgent, FeatureAgent, AnomalyAgent, RuleAgent, ExplainAgent, Orchestrator,
)

test_bus = MessageBus()

agents = {
    "data_agent": DataAgent(settings.ollama_base_url, settings.worker_model_small, data_loader, data_profiler),
    "feature_agent": FeatureAgent(settings.ollama_base_url, settings.worker_model_medium, feature_engineer),
    "anomaly_agent": AnomalyAgent(settings.ollama_base_url, settings.worker_model_medium, anomaly_engine),
    "rule_agent": RuleAgent(settings.ollama_base_url, settings.worker_model_medium, context_engine, rule_engine),
    "explain_agent": ExplainAgent(settings.ollama_base_url, settings.worker_model_small, rag_pipeline),
}

for agent in agents.values():
    agent.register(test_bus)

registered = list(test_bus._subscribers.keys())
expected = ["data_agent", "feature_agent", "anomaly_agent", "rule_agent", "explain_agent"]

test_2 = {
    "registered_agents": registered,
    "expected_agents": expected,
    "all_registered": set(expected).issubset(set(registered)),
    "count": len(registered),
}
all_test_results["agent_registration"] = test_2
print(f"  Registered: {registered}")
print(f"  All expected registered: {'PASS' if test_2['all_registered'] else 'FAIL'}")

# ========================================
# TEST 3: Agent-to-Agent Query
# ========================================
print("\n[3/7] Agent-to-agent query test...")

query_test_bus = MessageBus()
for agent in agents.values():
    agent.register(query_test_bus)
    agent.message_bus = query_test_bus

query_results = []

# 3a: FeatureAgent queries DataAgent
print("  FeatureAgent -> DataAgent (data_quality)...")
try:
    data_quality_result = agents["feature_agent"].query_agent("data_agent", {"query_type": "shape"})
    test_3a = {
        "query": "feature_agent -> data_agent (shape)",
        "success": data_quality_result is not None and data_quality_result.get("status") == "success",
        "result": data_quality_result,
    }
except Exception as e:
    test_3a = {"query": "feature_agent -> data_agent (shape)", "success": False, "error": str(e)}
query_results.append(test_3a)
print(f"    {'PASS' if test_3a.get('success') else 'FAIL'}")

# 3b: AnomalyAgent queries FeatureAgent
print("  AnomalyAgent -> FeatureAgent (feature_list)...")
try:
    feature_list_result = agents["anomaly_agent"].query_agent("feature_agent", {"query_type": "feature_list"})
    test_3b = {
        "query": "anomaly_agent -> feature_agent (feature_list)",
        "success": feature_list_result is not None and feature_list_result.get("status") == "success",
        "feature_count": feature_list_result.get("feature_count") if feature_list_result else None,
    }
except Exception as e:
    test_3b = {"query": "anomaly_agent -> feature_agent (feature_list)", "success": False, "error": str(e)}
query_results.append(test_3b)
print(f"    {'PASS' if test_3b.get('success') else 'FAIL'}")

# 3c: RuleAgent queries AnomalyAgent
print("  RuleAgent -> AnomalyAgent (score_stats)...")
try:
    score_stats_result = agents["rule_agent"].query_agent("anomaly_agent", {"query_type": "score_stats"})
    test_3c = {
        "query": "rule_agent -> anomaly_agent (score_stats)",
        "success": score_stats_result is not None and score_stats_result.get("status") == "success",
        "mean": score_stats_result.get("mean") if score_stats_result else None,
    }
except Exception as e:
    test_3c = {"query": "rule_agent -> anomaly_agent (score_stats)", "success": False, "error": str(e)}
query_results.append(test_3c)
print(f"    {'PASS' if test_3c.get('success') else 'FAIL'}")

# 3d: ExplainAgent queries
print("  ExplainAgent query (explain_rule)...")
try:
    explain_query_result = agents["explain_agent"].on_query({"query_type": "explain_rule", "rule_description": "velocity attack"})
    test_3d = {
        "query": "explain_agent.on_query (explain_rule)",
        "success": explain_query_result.get("status") == "success",
        "has_explanation": bool(explain_query_result.get("explanation", "")),
    }
except Exception as e:
    test_3d = {"query": "explain_agent.on_query", "success": False, "error": str(e)}
query_results.append(test_3d)
print(f"    {'PASS' if test_3d.get('success') else 'FAIL'}")

all_test_results["agent_to_agent_query"] = {
    "total": len(query_results),
    "passed": sum(1 for q in query_results if q.get("success")),
    "details": query_results,
}
print(f"  Agent-to-Agent Query: {sum(1 for q in query_results if q.get('success'))}/{len(query_results)} PASSED")

# ========================================
# TEST 4: Agent-to-Agent Delegation
# ========================================
print("\n[4/7] Agent-to-agent delegation test...")

delegation_bus = MessageBus()
for agent in agents.values():
    agent.register(delegation_bus)
    agent.message_bus = delegation_bus

delegation_results = []

# 4a: AnomalyAgent delegates to ExplainAgent
print("  AnomalyAgent -> ExplainAgent (delegation)...")
try:
    t0 = time.time()
    explain_deleg_result = agents["anomaly_agent"].delegate_task("explain_agent", {
        "transaction_info": {"TransactionAmt": 7500, "txn_hour": 3, "is_foreign": 1},
        "anomaly_score": 0.72,
        "rule_explanation": "R001(High Amount Foreign Night: +0.30)",
        "context_explanation": "business_hours: adj=0.15",
    })
    elapsed = time.time() - t0

    test_4a = {
        "delegation": "anomaly_agent -> explain_agent",
        "success": explain_deleg_result is not None and explain_deleg_result.get("status") == "success",
        "has_explanation": bool(explain_deleg_result.get("explanation", "")) if explain_deleg_result else False,
        "has_llm_summary": bool(explain_deleg_result.get("llm_summary", "")) if explain_deleg_result else False,
        "elapsed_seconds": round(elapsed, 1),
    }
except Exception as e:
    test_4a = {"delegation": "anomaly_agent -> explain_agent", "success": False, "error": str(e)}
delegation_results.append(test_4a)
print(f"    {'PASS' if test_4a.get('success') else 'FAIL'} ({test_4a.get('elapsed_seconds', '?')}s)")

# 4b: RuleAgent delegates to ExplainAgent
print("  RuleAgent -> ExplainAgent (delegation)...")
try:
    t0 = time.time()
    rule_deleg_result = agents["rule_agent"].delegate_task("explain_agent", {
        "transaction_info": {"priority1_hits": 150},
        "anomaly_score": 0.45,
        "rule_explanation": "R002(Velocity Attack: +0.25), R007(Cross Country: +0.30)",
        "context_explanation": "Agent-to-agent delegation from rule_agent",
    })
    elapsed = time.time() - t0

    test_4b = {
        "delegation": "rule_agent -> explain_agent",
        "success": rule_deleg_result is not None and rule_deleg_result.get("status") == "success",
        "has_explanation": bool(rule_deleg_result.get("explanation", "")) if rule_deleg_result else False,
        "elapsed_seconds": round(elapsed, 1),
    }
except Exception as e:
    test_4b = {"delegation": "rule_agent -> explain_agent", "success": False, "error": str(e)}
delegation_results.append(test_4b)
print(f"    {'PASS' if test_4b.get('success') else 'FAIL'} ({test_4b.get('elapsed_seconds', '?')}s)")

all_test_results["agent_delegation"] = {
    "total": len(delegation_results),
    "passed": sum(1 for d in delegation_results if d.get("success")),
    "details": delegation_results,
}
print(f"  Agent Delegation: {sum(1 for d in delegation_results if d.get('success'))}/{len(delegation_results)} PASSED")

# ========================================
# TEST 5: Orchestrator Full Pipeline (sample)
# ========================================
print("\n[5/7] Orchestrator full pipeline test (sample_size=1000)...")
print("  Bu test ~3-5 dakika surebilir...")

try:
    orchestrator = Orchestrator(
        settings=settings,
        data_loader=data_loader,
        data_profiler=data_profiler,
        feature_engineer=feature_engineer,
        anomaly_engine=anomaly_engine,
        context_engine=context_engine,
            rule_engine=rule_engine,
        rag_pipeline=rag_pipeline,
    )

    t0 = time.time()
    pipeline_results = orchestrator.run_full_pipeline(sample_size=1000)
    elapsed = time.time() - t0

    completed_agents = list(pipeline_results.keys())
    agent_summaries = {}
    for agent_name, result in pipeline_results.items():
        summary = result.get("summary", {})
        llm = result.get("llm_assessment", "")[:150].replace("\n", " ") if result.get("llm_assessment") else ""
        agent_summaries[agent_name] = {
            "status": result.get("status", "unknown"),
            "summary_keys": list(summary.keys()) if isinstance(summary, dict) else [],
            "llm_assessment_preview": llm,
        }

    msg_history = orchestrator.get_message_history(limit=500)
    agent_to_agent = [
        m for m in msg_history
        if m.sender != "orchestrator" and m.receiver != "orchestrator"
        and m.sender != "*" and m.receiver != "*"
    ]

    msg_types = {}
    for m in msg_history:
        t = m.msg_type.value
        msg_types[t] = msg_types.get(t, 0) + 1

    test_5 = {
        "success": True,
        "elapsed_seconds": round(elapsed, 1),
        "completed_agents": completed_agents,
        "agent_count": len(completed_agents),
        "total_messages": len(msg_history),
        "agent_to_agent_messages": len(agent_to_agent),
        "message_types": msg_types,
        "agent_summaries": agent_summaries,
    }
except Exception as e:
    test_5 = {
        "success": False,
        "error": str(e),
        "elapsed_seconds": round(time.time() - t0, 1) if 't0' in dir() else -1,
    }

all_test_results["full_pipeline"] = test_5

if test_5["success"]:
    print(f"  PASSED ({test_5['elapsed_seconds']}s)")
    print(f"  Completed agents: {test_5['completed_agents']}")
    print(f"  Total messages: {test_5['total_messages']}")
    print(f"  Agent-to-agent: {test_5['agent_to_agent_messages']}")
    print(f"  Message types: {test_5['message_types']}")
    for name, s in test_5.get("agent_summaries", {}).items():
        print(f"    {name}: {s['status']}")
else:
    print(f"  FAILED: {test_5.get('error', 'unknown')}")

# ========================================
# TEST 6: LLM Delegation Plan
# ========================================
print("\n[6/7] LLM delegation plan test...")

if test_5.get("success"):
    try:
        orchestrator2 = Orchestrator(
            settings=settings,
            data_loader=data_loader,
            data_profiler=data_profiler,
            feature_engineer=feature_engineer,
            anomaly_engine=anomaly_engine,
            context_engine=context_engine,
        rule_engine=rule_engine,
            rag_pipeline=rag_pipeline,
        )

        # Farkli pipeline state'lerde LLM delegation testi
        delegation_tests = []

        # 6a: Baslangic - hicbir agent calismadi
        print("  State: baslangic (hicbiri calismadi)...")
        state_a = {"completed": [], "data": {}}
        t0 = time.time()
        plan_a = orchestrator2._delegate_via_llm(state_a)
        elapsed_a = time.time() - t0
        test_6a = {"state": "initial", "plan": plan_a, "elapsed": round(elapsed_a, 1)}
        delegation_tests.append(test_6a)
        print(f"    Plan: parallel={plan_a.get('parallel', [])}, sequential={plan_a.get('sequential', [])}")

        # 6b: Data + Feature tamam
        print("  State: data+feature tamam...")
        state_b = {"completed": ["data_agent", "feature_agent"], "data": {"dataframe_loaded": True, "features_built": True}}
        t0 = time.time()
        plan_b = orchestrator2._delegate_via_llm(state_b)
        elapsed_b = time.time() - t0
        test_6b = {"state": "data_feature_done", "plan": plan_b, "elapsed": round(elapsed_b, 1)}
        delegation_tests.append(test_6b)
        print(f"    Plan: parallel={plan_b.get('parallel', [])}, sequential={plan_b.get('sequential', [])}")

        # 6c: Hepsi tamam
        print("  State: tum agentlar tamam...")
        state_c = {"completed": ["data_agent", "feature_agent", "anomaly_agent", "rule_agent", "explain_agent"], "data": {}}
        t0 = time.time()
        plan_c = orchestrator2._delegate_via_llm(state_c)
        elapsed_c = time.time() - t0
        test_6c = {"state": "all_done", "plan": plan_c, "elapsed": round(elapsed_c, 1)}
        delegation_tests.append(test_6c)
        print(f"    Plan: parallel={plan_c.get('parallel', [])}, sequential={plan_c.get('sequential', [])}")

        test_6 = {
            "success": True,
            "tests": delegation_tests,
        }
    except Exception as e:
        test_6 = {"success": False, "error": str(e)}
else:
    test_6 = {"success": False, "error": "Skipped - pipeline test failed"}

all_test_results["llm_delegation"] = test_6
print(f"  LLM Delegation: {'PASS' if test_6.get('success') else 'FAIL'}")

# ========================================
# TEST 7: Broadcast Test
# ========================================
print("\n[7/7] Broadcast test...")

broadcast_bus = MessageBus()
broadcast_log = {}

def make_broadcast_handler(name):
    def handler(msg):
        if msg.msg_type == MessageType.BROADCAST:
            if name not in broadcast_log:
                broadcast_log[name] = []
            broadcast_log[name].append(msg.payload.get("event", "unknown"))
        return None
    return handler

for name in ["data_agent", "feature_agent", "anomaly_agent", "rule_agent", "explain_agent"]:
    broadcast_bus.subscribe(name, make_broadcast_handler(name))

# Simulate broadcasts
broadcast_bus.broadcast("data_agent", MessageType.BROADCAST, {"event": "data_loaded", "shape": [1000, 434]})
broadcast_bus.broadcast("feature_agent", MessageType.BROADCAST, {"event": "features_built", "total_new_features": 36})
broadcast_bus.broadcast("anomaly_agent", MessageType.BROADCAST, {"event": "anomaly_detected", "score_mean": 0.16})

test_7 = {
    "broadcasts_sent": 3,
    "agents_received": {k: len(v) for k, v in broadcast_log.items()},
    "events_received": broadcast_log,
    "all_received": all(len(v) > 0 for v in broadcast_log.values()),
}
all_test_results["broadcast"] = test_7
print(f"  Agents received broadcasts: {test_7['agents_received']}")
print(f"  All agents received: {'PASS' if test_7['all_received'] else 'FAIL'}")

# ========================================
# SONUCLARI KAYDET
# ========================================
print("\nSonuclar kaydediliyor...")

# JSON-serialize olmayan verileri temizle
def make_serializable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_serializable(v) for v in obj]
    if isinstance(obj, set):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj

serializable_results = make_serializable(all_test_results)

output_path = OUTPUT_DIR / "agent_test_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(serializable_results, f, ensure_ascii=False, indent=2)
print(f"  agent_test_results.json kaydedildi ({output_path.stat().st_size / 1024:.1f} KB)")

# ========================================
# OZET
# ========================================
print("\n" + "=" * 60)
print("  AGENT TEST OZETI")
print("=" * 60)

print(f"\n  1. MessageBus Unit:    {all_test_results['message_bus_unit']['passed']}/{all_test_results['message_bus_unit']['total']} PASSED")
print(f"  2. Agent Registration: {'PASS' if all_test_results['agent_registration']['all_registered'] else 'FAIL'} ({all_test_results['agent_registration']['count']} agents)")
print(f"  3. Agent-to-Agent Query: {all_test_results['agent_to_agent_query']['passed']}/{all_test_results['agent_to_agent_query']['total']} PASSED")
print(f"  4. Agent Delegation:   {all_test_results['agent_delegation']['passed']}/{all_test_results['agent_delegation']['total']} PASSED")
print(f"  5. Full Pipeline:      {'PASS' if all_test_results['full_pipeline']['success'] else 'FAIL'} ({all_test_results['full_pipeline'].get('elapsed_seconds', '?')}s)")
if all_test_results['full_pipeline'].get('success'):
    print(f"     Agents: {all_test_results['full_pipeline']['completed_agents']}")
    print(f"     Messages: {all_test_results['full_pipeline']['total_messages']} total, {all_test_results['full_pipeline']['agent_to_agent_messages']} agent-to-agent")
print(f"  6. LLM Delegation:     {'PASS' if all_test_results['llm_delegation'].get('success') else 'FAIL'}")
print(f"  7. Broadcast:          {'PASS' if all_test_results['broadcast']['all_received'] else 'FAIL'} ({all_test_results['broadcast']['broadcasts_sent']} broadcasts)")

total_tests = (
    all_test_results['message_bus_unit']['total'] + 1 +
    all_test_results['agent_to_agent_query']['total'] +
    all_test_results['agent_delegation']['total'] +
    (1 if all_test_results['full_pipeline']['success'] else 0) +
    (1 if all_test_results['llm_delegation'].get('success') else 0) +
    (1 if all_test_results['broadcast']['all_received'] else 0)
)
total_passed = (
    all_test_results['message_bus_unit']['passed'] +
    (1 if all_test_results['agent_registration']['all_registered'] else 0) +
    all_test_results['agent_to_agent_query']['passed'] +
    all_test_results['agent_delegation']['passed'] +
    (1 if all_test_results['full_pipeline']['success'] else 0) +
    (1 if all_test_results['llm_delegation'].get('success') else 0) +
    (1 if all_test_results['broadcast']['all_received'] else 0)
)

print(f"\n  TOPLAM: {total_passed}/{total_tests} PASSED")
print("\n" + "=" * 60)
print("  AGENT SYSTEM TEST TAMAMLANDI!")
print("=" * 60)
