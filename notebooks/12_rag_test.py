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
from loguru import logger

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "outputs"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

print("=" * 60)
print("  HUCRE 12: RAG PIPELINE TEST")
print("=" * 60)

# --- RAG Pipeline baslat ---
print("\nRAG Pipeline baslatiliyor...")
from src.rag.pipeline import RAGPipeline
from config.settings import Settings

settings = Settings()
rag = RAGPipeline(settings)

# --- 1. Indexleme ---
print("\n[1/5] Knowledge base indexleniyor...")
t0 = time.time()
n_docs = rag.index()
elapsed = time.time() - t0
print(f"  Indexlenen chunk sayisi: {n_docs} ({elapsed:.1f}s)")

# --- 2. Serbest Sorular (query) ---
print("\n[2/5] Serbest sorular test ediliyor...")

test_questions = [
    "Velocity attack nedir?",
    "Gece saatlerinde yabancı ülkeden yüksek tutarlı işlem ne anlama gelir?",
    "Güvenilir kullanıcı tanımı nedir?",
    "7777 USD tutarlı işlem neden şüpheli?",
    "Ülke risk matrisi nedir ve hangi ülkeler yüksek riskli?",
    "Kart testi pattern'i nasıl anlaşılır?",
    "Entity katmanı ne yapar?",
    "Anomali skoru 0.60 üzerinde ne yapilmali?",
]

query_results = []
for q in test_questions:
    print(f"\n  Soru: {q}")
    t0 = time.time()
    result = rag.query(q, top_k=3)
    elapsed = time.time() - t0

    answer_preview = result["answer"][:200].replace("\n", " ")
    sources = [s.get("source", "?") if isinstance(s, dict) else s for s in result.get("sources", [])]
    print(f"  Cevap ({elapsed:.1f}s): {answer_preview}...")
    print(f"  Kaynaklar: {sources}")

    query_results.append({
        "question": q,
        "answer": result["answer"],
        "sources": sources,
        "context_used": result.get("context_used", ""),
        "elapsed_seconds": round(elapsed, 1),
    })

# --- 3. Islem Bazli Aciklama (explain_transaction) ---
print("\n\n[3/5] Islem bazli aciklama test ediliyor...")

featured = pd.read_parquet(DATA_DIR / "processed" / "featured_data.parquet")
rules = pd.read_parquet(OUTPUT_DIR / "rule_evaluation.parquet")
context = pd.read_parquet(OUTPUT_DIR / "context_adjusted_scores.parquet")

# Yüksek skorlu bir islem bul
high_score_mask = rules["anomaly_score_final"] > 0.6
if high_score_mask.any():
    high_idx = rules[high_score_mask].index[0]
    txn_id = rules.loc[high_idx, "TransactionID"] if "TransactionID" in rules.columns else high_idx
    print(f"  Yüksek skorlu islem: index={high_idx}, txn_id={txn_id}")

    # Islem bilgilerini topla
    if high_idx in featured.index:
        row = featured.loc[high_idx]
        txn_info = {
            "TransactionAmt": float(row.get("TransactionAmt", 0)),
            "txn_hour": int(row.get("txn_hour", -1)) if pd.notna(row.get("txn_hour")) else -1,
            "is_foreign": int(row.get("is_foreign", 0)) if pd.notna(row.get("is_foreign")) else 0,
            "is_night": int(row.get("is_night", 0)) if pd.notna(row.get("is_night")) else 0,
            "is_weekend": int(row.get("is_weekend", 0)) if pd.notna(row.get("is_weekend")) else 0,
            "time_since_last_txn": float(row.get("time_since_last_txn", -1)) if pd.notna(row.get("time_since_last_txn")) else -1,
            "is_trusted_user": int(row.get("is_trusted_user", 0)) if pd.notna(row.get("is_trusted_user")) else 0,
            "amount_ratio_to_mean": float(row.get("amount_ratio_to_mean", 0)) if pd.notna(row.get("amount_ratio_to_mean")) else 0,
        }
    else:
        txn_info = {"TransactionAmt": 7500, "txn_hour": 3, "is_foreign": 1, "is_night": 1, "is_weekend": 0, "time_since_last_txn": 120, "is_trusted_user": 0, "amount_ratio_to_mean": 12.5}

    anomaly_score = float(rules.loc[high_idx, "anomaly_score_final"])
    rule_exp = str(rules.loc[high_idx, "rule_explanation"]) if "rule_explanation" in rules.columns else ""

    print(f"  Islem detaylari: {txn_info}")
    print(f"  Anomali skoru: {anomaly_score:.4f}")
    print(f"  Rule explanation: {rule_exp}")

    t0 = time.time()
    explain_result = rag.explain_transaction(txn_info, rule_exp)
    elapsed = time.time() - t0

    explain_answer = explain_result.get("answer", "")[:300].replace("\n", " ")
    print(f"  Aciklama ({elapsed:.1f}s): {explain_answer}...")

    explain_output = {
        "transaction_info": txn_info,
        "anomaly_score": anomaly_score,
        "rule_explanation": rule_exp,
        "rag_explanation": explain_result.get("answer", ""),
        "sources": [s.get("source", "?") if isinstance(s, dict) else s for s in explain_result.get("sources", [])],
        "elapsed_seconds": round(elapsed, 1),
    }
else:
    print("  Yüksek skorlu islem bulunamadi, ornek kullanim:")
    txn_info = {"TransactionAmt": 7500, "txn_hour": 3, "is_foreign": 1, "is_night": 1, "is_weekend": 0, "time_since_last_txn": 120, "is_trusted_user": 0, "amount_ratio_to_mean": 12.5}
    t0 = time.time()
    explain_result = rag.explain_transaction(txn_info, "R001(High Amount Foreign Night: +0.30)")
    elapsed = time.time() - t0
    explain_output = {
        "transaction_info": txn_info,
        "anomaly_score": 0.67,
        "rule_explanation": "R001(High Amount Foreign Night: +0.30)",
        "rag_explanation": explain_result.get("answer", ""),
        "sources": [s.get("source", "?") if isinstance(s, dict) else s for s in explain_result.get("sources", [])],
        "elapsed_seconds": round(elapsed, 1),
    }
    print(f"  Aciklama ({elapsed:.1f}s): {explain_result.get('answer', '')[:300].replace(chr(10), ' ')}...")

# --- 4. Reasoning Akisi ---
print("\n\n[4/5] Reasoning akisi test ediliyor...")

if high_score_mask.any():
    reasoning_txn_info = txn_info
    reasoning_score = anomaly_score
    reasoning_rule_exp = rule_exp
    reasoning_ctx_exp = ""
    if high_idx in context.index and "context_explanation" in context.columns:
        reasoning_ctx_exp = str(context.loc[high_idx, "context_explanation"])
else:
    reasoning_txn_info = {"TransactionAmt": 7500, "txn_hour": 3, "is_foreign": 1, "is_night": 1, "is_weekend": 0, "time_since_last_txn": 120, "is_trusted_user": 0, "amount_ratio_to_mean": 12.5}
    reasoning_score = 0.67
    reasoning_rule_exp = "R001(High Amount Foreign Night: +0.30)"
    reasoning_ctx_exp = "business_hours: adj=0.15"

print(f"  Reasoning skoru: {reasoning_score:.4f}")
t0 = time.time()
reasoning_result = rag.reasoning(
    transaction_info=reasoning_txn_info,
    anomaly_score=reasoning_score,
    context_explanation=reasoning_ctx_exp,
    rule_explanation=reasoning_rule_exp,
)
elapsed = time.time() - t0

reasoning_text = reasoning_result.get("reasoning", "")[:400].replace("\n", " ")
print(f"  Reasoning ({elapsed:.1f}s):")
print(f"  Risk Level: {reasoning_result.get('risk_level', '?')}")
print(f"  {reasoning_text}...")

reasoning_output = {
    "risk_level": reasoning_result.get("risk_level", ""),
    "anomaly_score": reasoning_result.get("anomaly_score", 0),
    "reasoning": reasoning_result.get("reasoning", ""),
    "policies_matched": reasoning_result.get("policies_matched", []),
    "context_used_count": reasoning_result.get("context_used_count", 0),
    "elapsed_seconds": round(elapsed, 1),
}

# --- 5. Deneysel Kural Testi ---
print("\n\n[5/5] Deneysel kural testi (experimental_rules.md)...")

experimental_questions = [
    "7777 USD islem neden riskli?",
    "Saat 03:33 te yapilan islem ne anlama gelir?",
    "Kuzey Kore den yapilan islem ne yapilmali?",
    "1 saat icinde iOS ve Android kullanimi ne gosterir?",
]

experimental_results = []
for q in experimental_questions:
    print(f"\n  Soru: {q}")
    t0 = time.time()
    result = rag.query(q, top_k=3)
    elapsed = time.time() - t0

    answer_preview = result["answer"][:200].replace("\n", " ")
    sources = [s.get("source", "?") if isinstance(s, dict) else s for s in result.get("sources", [])]
    experimental_found = any("experimental" in s.lower() for s in sources)
    print(f"  Cevap ({elapsed:.1f}s): {answer_preview}...")
    print(f"  Kaynaklar: {sources}")
    print(f"  Experimental kural bulundu mu: {'EVET' if experimental_found else 'HAYIR'}")

    experimental_results.append({
        "question": q,
        "answer": result["answer"],
        "sources": sources,
        "experimental_rule_found": experimental_found,
        "elapsed_seconds": round(elapsed, 1),
    })

# --- TUM SONUCLARI KAYDET ---
print("\n\nSonuclar kaydediliyor...")

all_results = {
    "index_info": {"total_chunks": n_docs},
    "query_tests": query_results,
    "explain_test": explain_output,
    "reasoning_test": reasoning_output,
    "experimental_rule_tests": experimental_results,
}

output_path = OUTPUT_DIR / "rag_test_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)
print(f"  rag_test_results.json kaydedildi ({output_path.stat().st_size / 1024:.1f} KB)")

# --- OZET ---
print("\n" + "=" * 60)
print("  RAG TEST OZETI")
print("=" * 60)

print(f"\n  Index: {n_docs} chunk")
print(f"  Serbest soru: {len(query_results)} aday, ortalama {np.mean([r['elapsed_seconds'] for r in query_results]):.1f}s")
print(f"  Reasoning: {reasoning_output.get('risk_level', '?')} risk, {reasoning_output['elapsed_seconds']:.1f}s")
print(f"  Experimental kural bulma orani: {sum(1 for r in experimental_results if r['experimental_rule_found'])}/{len(experimental_results)}")

print("\n  ORNEK CEVAPLAR:")
for r in query_results[:3]:
    print(f"    Q: {r['question']}")
    print(f"    A: {r['answer'][:150].replace(chr(10), ' ')}...")
    print()

print("=" * 60)
print("  RAG PIPELINE TEST TAMAMLANDI!")
print("=" * 60)
