import os
from pathlib import Path
from loguru import logger
from typing import Any

import chromadb
from chromadb.utils import embedding_functions
import requests


class RAGPipeline:
    def __init__(self, settings: Any):
        self.settings = settings
        self.kb_dir = settings.config_dir / "knowledge_base"
        self.persist_dir = settings.chroma_persist_dir
        self.ollama_base_url = settings.ollama_base_url
        self.ollama_model = getattr(settings, 'ollama_model', settings.orchestrator_model)
        self.collection_name = "fraud_knowledge"

        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self._client = None
        self._collection = None

    def _get_client(self) -> chromadb.ClientAPI:
        if self._client is None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            logger.info(f"ChromaDB client initialized at {self.persist_dir}")
        return self._client

    def _get_collection(self) -> chromadb.Collection:
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._embedding_fn,
            )
            logger.info(f"Collection '{self.collection_name}' ready, docs={self._collection.count()}")
        return self._collection

    def _load_documents(self) -> list[dict]:
        documents = []
        if not self.kb_dir.exists():
            logger.warning(f"Knowledge base dir not found: {self.kb_dir}")
            return documents

        for filepath in self.kb_dir.glob("*.md"):
            content = filepath.read_text(encoding="utf-8")
            chunks = self._chunk_text(content, chunk_size=500, overlap=50)
            for i, chunk in enumerate(chunks):
                documents.append({
                    "id": f"{filepath.stem}_chunk_{i}",
                    "text": chunk,
                    "metadata": {"source": filepath.name, "chunk": i},
                })

        logger.info(f"Loaded {len(documents)} chunks from knowledge base")
        return documents

    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""

        for para in paragraphs:
            if len(current_chunk) + len(para) > chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                words = current_chunk.split()
                overlap_words = words[-overlap:] if len(words) > overlap else words
                current_chunk = " ".join(overlap_words) + "\n\n" + para
            else:
                current_chunk += "\n\n" + para if current_chunk else para

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        return chunks

    def index(self) -> int:
        collection = self._get_collection()
        documents = self._load_documents()

        if not documents:
            logger.warning("No documents to index")
            return 0

        existing_ids = set(collection.get()["ids"]) if collection.count() > 0 else set()
        new_docs = [d for d in documents if d["id"] not in existing_ids]

        if not new_docs:
            logger.info("All documents already indexed")
            return len(existing_ids)

        collection.add(
            ids=[d["id"] for d in new_docs],
            documents=[d["text"] for d in new_docs],
            metadatas=[d["metadata"] for d in new_docs],
        )
        logger.info(f"Indexed {len(new_docs)} new chunks (total: {collection.count()})")
        return collection.count()

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        collection = self._get_collection()

        if collection.count() == 0:
            logger.warning("Collection is empty, indexing first...")
            self.index()

        results = collection.query(query_texts=[query], n_results=min(top_k, collection.count()))

        retrieved = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                retrieved.append({
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else None,
                })

        logger.info(f"Retrieved {len(retrieved)} documents for query: '{query[:50]}...'")
        return retrieved

    def _call_ollama(self, prompt: str) -> str:
        url = f"{self.ollama_base_url}/api/generate"
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 1024},
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "Yanıt alınamadı.")
        except requests.exceptions.ConnectionError:
            return "Ollama bağlantı hatası: Ollama servisinin çalıştığından emin olun (ollama serve)."
        except requests.exceptions.Timeout:
            return "Ollama zaman aşımı: Model yanıt vermedi."
        except Exception as e:
            return f"Ollama hatası: {str(e)}"

    def query(self, question: str, top_k: int = 3) -> dict:
        retrieved_docs = self.retrieve(question, top_k=top_k)

        if not retrieved_docs:
            return {
                "question": question,
                "answer": "Knowledge base'de ilgili doküman bulunamadı.",
                "sources": [],
            }

        context = "\n\n---\n\n".join([doc["text"] for doc in retrieved_docs])

        prompt = f"""You are a fraud detection system expert. Answer the question based on the context below.

Context:
{context}

Question: {question}

Provide your answer in Turkish. Base your answer on the context information. If the context does not contain the answer, use your own knowledge but indicate uncertainty."""

        answer = self._call_ollama(prompt)

        sources = [
            {"source": doc["metadata"].get("source", "unknown"), "distance": doc["distance"]}
            for doc in retrieved_docs
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "context_used": context[:200] + "...",
        }

    def explain_transaction(self, transaction_info: dict, rule_explanation: str = "") -> dict:
        query_parts = [
            f"Transaction amount: {transaction_info.get('TransactionAmt', 'unknown')}",
            f"Hour: {transaction_info.get('txn_hour', 'unknown')}",
            f"Foreign transaction: {'Yes' if transaction_info.get('is_foreign') else 'No'}",
            f"Night transaction: {'Yes' if transaction_info.get('is_night') else 'No'}",
            f"Time since last txn: {transaction_info.get('time_since_last_txn', 'unknown')} seconds",
        ]
        if rule_explanation:
            query_parts.append(f"Triggered rules: {rule_explanation}")

        query = " ".join(query_parts)
        return self.query(f"Why is this transaction suspicious? {query}")

    def reindex(self) -> int:
        collection = self._get_collection()
        try:
            self._client.delete_collection(self.collection_name)
            logger.info("Deleted existing collection for re-index")
        except Exception:
            pass
        self._collection = None
        collection = self._get_collection()
        documents = self._load_documents()

        if not documents:
            return 0

        collection.add(
            ids=[d["id"] for d in documents],
            documents=[d["text"] for d in documents],
            metadatas=[d["metadata"] for d in documents],
        )
        logger.info(f"Re-indexed {len(documents)} chunks (total: {collection.count()})")
        return collection.count()

    def reasoning(self, transaction_info: dict, anomaly_score: float,
                  context_explanation: str = "", rule_explanation: str = "") -> dict:
        logger.info(f"RAG reasoning: score={anomaly_score:.4f}")

        retrieval_queries = [
            f"high risk fraud pattern amount {transaction_info.get('TransactionAmt', 'unknown')}",
            f"night transaction velocity attack foreign country",
            f"velocity attack rapid transactions card testing",
            f"account takeover device change email mismatch",
        ]
        if rule_explanation:
            retrieval_queries.append(f"triggered rules {rule_explanation}")

        all_retrieved = []
        seen_texts = set()
        for q in retrieval_queries:
            docs = self.retrieve(q, top_k=2)
            for doc in docs:
                text_key = doc["text"][:100]
                if text_key not in seen_texts:
                    seen_texts.add(text_key)
                    all_retrieved.append(doc)

        if not all_retrieved:
            all_retrieved = self.retrieve(
                f"fraud detection suspicious transaction amount {transaction_info.get('TransactionAmt', '')}",
                top_k=5,
            )

        context = "\n\n---\n\n".join([doc["text"] for doc in all_retrieved[:6]])

        risk_level = "LOW"
        if anomaly_score >= 0.80:
            risk_level = "CRITICAL"
        elif anomaly_score >= 0.60:
            risk_level = "HIGH"
        elif anomaly_score >= 0.30:
            risk_level = "MEDIUM"

        reasoning_prompt = f"""You are an expert fraud analyst. Analyze this transaction using the provided knowledge base context and produce a structured reasoning chain.

TRANSACTION DETAILS:
- Amount: {transaction_info.get('TransactionAmt', 'unknown')} USD
- Hour: {transaction_info.get('txn_hour', 'unknown')}
- Is Foreign: {transaction_info.get('is_foreign', 'unknown')}
- Is Night: {transaction_info.get('is_night', 'unknown')}
- Is Weekend: {transaction_info.get('is_weekend', 'unknown')}
- Time since last transaction: {transaction_info.get('time_since_last_txn', 'unknown')} seconds
- Trusted user: {transaction_info.get('is_trusted_user', 'unknown')}
- Amount ratio to user mean: {transaction_info.get('amount_ratio_to_mean', 'unknown')}

ANOMALY ANALYSIS:
- Anomaly Score: {anomaly_score:.4f} (Risk Level: {risk_level})
- Context Adjustments: {context_explanation}
- Triggered Rules: {rule_explanation}

KNOWLEDGE BASE CONTEXT:
{context}

INSTRUCTIONS:
1. STEP-BY-STEP REASONING: Analyze the transaction step by step
2. POLICY MATCH: Which fraud policies or rules from the context apply?
3. RISK ASSESSMENT: Is this transaction genuinely suspicious or a likely false positive?
4. RECOMMENDATION: What action should be taken?

Write your answer in Turkish. Be specific about which knowledge base rules or policies you referenced."""

        reasoning_result = self._call_ollama(reasoning_prompt)

        sources = list(set(
            doc["metadata"].get("source", "unknown") for doc in all_retrieved
        ))

        return {
            "risk_level": risk_level,
            "anomaly_score": anomaly_score,
            "reasoning": reasoning_result,
            "policies_matched": sources,
            "context_used_count": len(all_retrieved),
            "transaction_info": transaction_info,
        }
