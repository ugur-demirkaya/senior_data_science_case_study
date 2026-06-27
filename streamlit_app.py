"""
Fraud & Anomaly Detection - Streamlit Demo UI

Mevcut FastAPI (http://localhost:8000) uzerinden calisir.
Onkosul: API baslatilmis olmali.

Baslatma:
    streamlit run streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import time
import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

try:
    from src.container import Container
    from src.data.loader import DataLoader
    HAS_LOCAL = True
except Exception:
    HAS_LOCAL = False


st.set_page_config(
    page_title="Fraud Detection Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://127.0.0.1:8000"
LAYER_LABELS = {
    "column": "Column (IF)",
    "multivariate": "Multivariate (IF)",
    "entity": "Entity (Rule)",
    "temporal": "Temporal (Rule)",
    "supervized": "Supervized (XGBoost)",
}
LAYER_COLORS = {
    "column": "#636EFA",
    "multivariate": "#EF553B",
    "entity": "#00CC96",
    "temporal": "#AB63FA",
    "supervized": "#FFA15A",
}
RISK_COLORS = {
    "low": "#22b14c",
    "medium": "#ffa500",
    "high": "#ff4444",
    "critical": "#8b0000",
}


@st.cache_data(ttl=60, show_spinner=False)
def api_health() -> dict:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.json() if r.status_code == 200 else {"status": "down", "code": r.status_code}
    except Exception as exc:
        return {"status": "down", "error": str(exc)}


@st.cache_data(ttl=30, show_spinner=False)
def load_drift_summary() -> dict | None:
    try:
        return pd.read_parquet(
            Path(__file__).resolve().parent / "data" / "outputs" / "drift_summary.json"
            if (Path(__file__).resolve().parent / "data" / "outputs" / "drift_summary.json").exists()
            else None
        ) if False else None
    except Exception:
        return None


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    import json
    return json.loads(path.read_text(encoding="utf-8"))


def _read_parquet_safe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def page_dashboard():
    st.title("🛡️ Fraud & Anomaly Detection Platform")
    st.markdown("**IEEE-CIS tabanlı çok katmanlı anomali tespit, RAG ve multi-agent platformu**")

    health = api_health()
    api_up = health.get("status") == "ok"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("API Durumu", "🟢 Online" if api_up else "🔴 Offline")
    with col2:
        st.metric("Scored Rows", f"{health.get('scored_rows', 0):,}" if api_up else "—")
    with col3:
        st.metric("Cache Version", str(health.get("cache_version", "—")))
    with col4:
        if api_up and "timestamp" in health:
            st.metric("Son Kontrol", health["timestamp"][:19])

    st.divider()

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("📊 Mimari Bileşenler")
        st.markdown("""
        | Katman | Yöntem |
        |--------|--------|
        | **Data Loading** | Parquet + otomatik CSV→Parquet cache |
        | **Feature Engineering** | 36 feature (temporal, entity, relational, context) |
        | **Anomaly Detection** | 5 katman (IF, IF, Rule, Rule, XGBoost) |
        | **Score Aggregation** | MinMax + weighted (sup=0.55) |
        | **Context Engine** | 6 adjuster (saat, hafta sonu, trusted, vs.) |
        | **Rule Engine** | 10 YAML kural, vektörize (0.12s) |
        | **RAG Pipeline** | ChromaDB + Ollama (gemma4:e2b) |
        | **Multi-Agent** | 5 agent + MessageBus (LLM delegation) |
        | **API** | FastAPI 5 endpoint, pre-computed cache |
        """)

    with col_right:
        st.subheader("⚡ Performans Metrikleri")
        st.markdown("""
        | Metrik | Değer |
        |--------|-------|
        | Supervized AP | **0.556** |
        | Supervized AUC | 0.919 |
        | Full Pipeline Separation | 0.434 |
        | Rule Eval Süresi | **0.12s** (140s'den) |
        | API Response | <50ms |
        | Dataset | 590K satır, 434 kolon |
        | Fraud Oranı | %3.5 |
        """)

    st.divider()
    st.subheader("🧪 Pipeline Durum Kontrolü")

    if st.button("🔄 API Health Check", use_container_width=False):
        with st.spinner("Kontrol ediliyor..."):
            h = api_health()
            st.json(h)

    if not api_up:
        st.warning(
            f"API çalışmıyor ({API_BASE}). Terminalde şu komutu çalıştırın:\n\n"
            "```\npython -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --app-dir .\n```"
        )


def _gauge(value: float, title: str, threshold_warn: float = 0.5, threshold_high: float = 0.7) -> go.Figure:
    if value < threshold_warn:
        color = RISK_COLORS["low"]
    elif value < threshold_high:
        color = RISK_COLORS["medium"]
    else:
        color = RISK_COLORS["high"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 16}},
        number={"valueformat": ".3f", "font": {"size": 28}},
        gauge={
            "axis": {"range": [0, 1]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, threshold_warn], "color": "#e4ffe9"},
                {"range": [threshold_warn, threshold_high], "color": "#fff4d4"},
                {"range": [threshold_high, 1.0], "color": "#ffe4e4"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 2},
                "thickness": 0.75,
                "value": value,
            },
        },
    ))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _radar_layer(layer_scores: dict) -> go.Figure:
    labels = [LAYER_LABELS.get(k, k) for k in layer_scores.keys()]
    values = list(layer_scores.values())
    labels.append(labels[0])
    values.append(values[0])
    fig = go.Figure(go.Scatterpolar(
        r=values, theta=labels, fill="toself",
        line=dict(color="#4a6cf7", width=2),
        fillcolor="rgba(74, 108, 247, 0.25)",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        height=320,
        margin=dict(l=40, r=40, t=40, b=40),
        title="Katman Skorları",
    )
    return fig


def _bar_layer(layer_scores: dict) -> go.Figure:
    items = sorted(layer_scores.items(), key=lambda kv: -kv[1])
    keys = [LAYER_LABELS.get(k, k) for k, _ in items]
    vals = [v for _, v in items]
    colors = [LAYER_COLORS.get(k, "#888") for k, _ in items]
    fig = go.Figure(go.Bar(x=vals, y=keys, orientation="h", marker_color=colors,
                           text=[f"{v:.3f}" for v in vals], textposition="outside"))
    fig.update_layout(
        xaxis=dict(range=[0, 1], title="Anomali Skoru"),
        height=320,
        margin=dict(l=10, r=10, t=20, b=40),
        title="Katman Bazlı Anomali Skoru",
    )
    return fig


def page_transaction_lookup():
    st.title("🔍 Transaction Lookup")
    st.caption("Bir transaction ID girip 5 katmanlı skorlamayı ve açıklamayı görüntüleyin")

    base = Path(__file__).resolve().parent
    featured_path = base / "data" / "processed" / "featured_data.parquet"
    rule_path = base / "data" / "outputs" / "rule_evaluation.parquet"

    df = _read_parquet_safe(featured_path)
    if df is not None and "TransactionID" in df.columns:
        sample_ids = df["TransactionID"].sample(n=min(20, len(df)), random_state=42).tolist()
        default_id = int(sample_ids[0])
    else:
        sample_ids = []
        default_id = 2987000

    col_in, col_btn = st.columns([3, 1])
    with col_in:
        options = sorted(set([default_id] + sample_ids))
        txn_id = st.selectbox("Transaction ID", options=options, index=0)
    with col_btn:
        st.write("")
        st.write("")
        lookup = st.button("🔎 Sorgula", type="primary", use_container_width=True)

    if not lookup:
        st.info("Bir Transaction ID seçip 'Sorgula' butonuna basın.")
        return

    t0 = time.time()
    try:
        score_r = requests.post(f"{API_BASE}/score", json={"transaction_id": int(txn_id)}, timeout=10)
        rules_r = requests.post(f"{API_BASE}/rules/evaluate", json={"transaction_id": int(txn_id)}, timeout=10)
    except Exception as exc:
        st.error(f"API'ye ulaşılamadı: {exc}")
        return
    elapsed = (time.time() - t0) * 1000

    if score_r.status_code != 200:
        st.error(f"Score endpoint hatası: {score_r.status_code} — {score_r.text}")
        return
    score = score_r.json()
    rules = rules_r.json() if rules_r.status_code == 200 else {}

    final = score.get("final_score", 0)
    if final < 0.5:
        risk = "low"
    elif final < 0.7:
        risk = "medium"
    else:
        risk = "high"

    st.markdown(f"### TransactionID: `{txn_id}`  •  Sorgu süresi: **{elapsed:.0f} ms**")

    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.plotly_chart(_gauge(score.get("anomaly_score", 0), "Anomaly Score"), use_container_width=True)
    with g2:
        st.plotly_chart(_gauge(score.get("adjusted_score", 0), "Adjusted Score"), use_container_width=True)
    with g3:
        st.plotly_chart(_gauge(final, "Final Score"), use_container_width=True)
    with g4:
        adj = score.get("context_adjustment", 0)
        st.metric("Context Adjustment", f"{adj:+.3f}", delta=f"{adj:+.3f}")

    st.markdown(
        f"<div style='padding:10px 18px;background:{RISK_COLORS[risk]};color:white;"
        f"border-radius:8px;display:inline-block;font-weight:bold;font-size:18px;'>"
        f"Risk Level: {risk.upper()}</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    layer_scores = score.get("layer_scores", {}) or {}
    if layer_scores:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(_bar_layer(layer_scores), use_container_width=True)
        with c2:
            st.plotly_chart(_radar_layer(layer_scores), use_container_width=True)

    triggered = rules.get("rules_triggered", []) or []
    st.subheader(f"🚨 Tetiklenen Kurallar ({len(triggered)})")
    if triggered:
        rows = [{"Rule ID": t["rule_id"], "Risk Boost": f"+{t['boost']:.2f}"} for t in triggered]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.success("Hiçbir kural tetiklenmedi.")

    with st.expander("📋 Ham API Yanıtı (Score)"):
        st.json(score)
    with st.expander("📋 Ham API Yanıtı (Rules)"):
        st.json(rules)


def page_rag():
    st.title("💬 RAG — Bilgi Tabanı Sorgulama")
    st.caption("ChromaDB + Ollama (gemma4:e2b) ile fraud policy dokümanlarından cevap alın")

    health = api_health()
    if health.get("status") != "ok":
        st.error("API çalışmıyor. Önce FastAPI'yi başlatın.")
        return

    examples = [
        "Velocity saldırısı nedir?",
        "Yüksek tutarlı yabancı işlemlerde hangi kurallar tetiklenir?",
        "Cihaz değişimi fraud göstergesi midir?",
        "7777 USD işlem ne anlama gelir?",
        "Gece saatinde yapılan işlemlerde risk nasıl değişir?",
    ]

    col_q, col_e = st.columns([3, 2])
    with col_q:
        query = st.text_input("Sorgu", value=examples[0], placeholder="Sorunuzu yazın...")
    with col_e:
        st.markdown("**Örnekler:**")
        for ex in examples:
            if st.button(f"📝 {ex}", key=f"ex_{ex}", use_container_width=True):
                st.session_state["rag_query"] = ex
                st.rerun()
        if "rag_query" in st.session_state:
            query = st.session_state["rag_query"]

    top_k = st.slider("Top-K kaynak", min_value=1, max_value=10, value=3)
    ask = st.button("🚀 Sorgula", type="primary")

    if not ask or not query.strip():
        st.info("Yukarıya bir soru yazıp 'Sorgula' butonuna basın.")
        return

    with st.spinner("ChromaDB'den ilgili dokümanlar aranıyor ve LLM cevap üretiyor (ilk sorgu 30-90s sürebilir)..."):
        t0 = time.time()
        try:
            r = requests.post(
                f"{API_BASE}/rag/query",
                json={"query": query, "n_results": top_k},
                timeout=180,
            )
        except requests.exceptions.Timeout:
            st.error(
                "⏱ Timeout: Ollama modeli yanıt vermedi (180s aşıldı). "
                "Ollama'nın çalıştığından ve modelin yüklü olduğundan emin olun:\n"
                "```\nollama serve\nollama pull gemma4:e2b\n```"
            )
            return
        except Exception as exc:
            st.error(f"API bağlantı hatası: {exc}")
            return
        elapsed = time.time() - t0

    if r.status_code != 200:
        st.error(f"API Hata {r.status_code}: {r.text}")
        return

    data = r.json()
    answer = data.get("answer", "").strip()
    sources = data.get("sources", [])

    if not answer:
        st.warning(
            "Cevap boş döndü. Olası sebepler:\n"
            "- Ollama çalışmıyor veya model yüklü değil\n"
            "- ChromaDB boş\n"
            "- LLM streaming/timeout"
        )
        with st.expander("🔍 Ham Yanıt"):
            st.json(data)
        return

    st.success(f"✅ Yanıt {elapsed:.1f}s'de geldi")

    st.subheader("💡 Cevap")
    st.markdown(f"> {answer}")

    if sources:
        st.subheader(f"📚 Kaynaklar ({len(sources)})")
        for i, src in enumerate(sources, 1):
            st.markdown(f"{i}. `{src}`")

    with st.expander("🔍 Ham Yanıt"):
        st.json(data)


def page_rules():
    st.title("📜 Rule Engine — 10 Kural Detayı")
    st.caption("Vektörize rule engine, ~0.12s'de 590K satırı değerlendirir")

    base = Path(__file__).resolve().parent
    rule_path = base / "config" / "fraud_rules.yaml"
    eval_path = base / "data" / "outputs" / "rule_evaluation.parquet"

    rules_data = []
    try:
        import yaml
        raw = yaml.safe_load(rule_path.read_text(encoding="utf-8"))
        rules_data = raw.get("rules", [])
    except Exception as exc:
        st.error(f"Rules YAML okunamadı: {exc}")
        return

    st.subheader("📋 Kural Tanımları")
    for r in rules_data:
        with st.expander(f"**{r['id']}** — {r['name']} (priority={r.get('priority', '?')}, boost=+{r.get('risk_boost', 0)})"):
            st.markdown(f"**Açıklama:** {r.get('description', '')}")
            st.markdown(f"**Koşul:** `{r.get('condition', '')}`")
            st.markdown(f"**Aksiyon:** `{r.get('action', '')}`")
            st.markdown(f"**Açıklama Şablonu:** {r.get('explanation', '')}")

    df = _read_parquet_safe(eval_path)
    if df is not None:
        st.divider()
        st.subheader("📊 Hit İstatistikleri (Pipeline Çıktısı)")
        rule_cols = [c for c in df.columns if c.startswith("rule_") and c[5:].startswith("R")]
        if rule_cols:
            hits = {c.replace("rule_", ""): int((df[c] > 0).sum()) for c in rule_cols}
            hits = dict(sorted(hits.items(), key=lambda kv: -kv[1]))
            hits_df = pd.DataFrame(
                [{"Kural": k, "Hit": v, "Oran (%)": round(100 * v / len(df), 2)} for k, v in hits.items()]
            )
            c1, c2 = st.columns([2, 1])
            with c1:
                fig = px.bar(hits_df, x="Kural", y="Hit", color="Hit",
                             color_continuous_scale="Reds", text="Hit")
                fig.update_traces(texttemplate="%{text:,}", textposition="outside")
                fig.update_layout(height=380, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.dataframe(hits_df, use_container_width=True, hide_index=True)


def page_drift():
    st.title("📈 Drift Monitoring (Evidently / PSI)")
    st.caption("Train vs test dağılım değişimi. PSI > 0.2 = drift")

    base = Path(__file__).resolve().parent
    summary = _read_json(base / "data" / "outputs" / "drift_summary.json")
    if not summary:
        st.warning(
            "drift_summary.json bulunamadı. Önce şu komutu çalıştırın:\n\n"
            "```\npython scripts/run_drift_report.py\n```"
        )
        return

    engine = summary.get("report_engine", "?")
    if engine == "manual_psi":
        st.info("ℹ️ Evidently Python 3.12 ile uyumsuz. Manuel PSI motoru kullanıldı.")
    else:
        st.success(f"Rapor motoru: **{engine}**")

    c1, c2, c3 = st.columns(3)
    c1.metric("Kontrol Edilen Feature", summary.get("total_features_checked", 0))
    c2.metric("Drift Tespit Edilen", summary.get("features_drifted", 0))
    c3.metric("PSI Threshold", f"> {summary.get('drift_threshold_psi', 0.2)}")

    drifted = summary.get("drifted_columns", [])
    if drifted:
        st.subheader(f"🔴 Drift Tespit Edilen Kolonlar ({len(drifted)})")
        st.write(", ".join(f"`{c}`" for c in drifted))

    metrics = summary.get("metrics", {})
    if metrics:
        rows = []
        for col, m in sorted(metrics.items(), key=lambda kv: -kv[1]["psi"]):
            sev = "🔴 DRIFT" if m["drift_detected"] else ("🟡 MILD" if m["psi"] > 0.1 else "🟢 OK")
            rows.append({
                "Feature": col,
                "PSI": m["psi"],
                "Durum": sev,
                "Mean (train)": m["train_mean"],
                "Mean (test)": m["test_mean"],
                "Mean Delta": m["mean_diff"],
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True, height=420)

        st.subheader("📊 PSI Dağılımı (Top 30)")
        top = df.head(30).sort_values("PSI")
        fig = px.bar(top, x="PSI", y="Feature", orientation="h",
                     color="PSI", color_continuous_scale="RdYlGn_r",
                     range_color=[0, max(0.5, top["PSI"].max() if len(top) else 0.5)])
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)


PAGES = {
    "📊 Dashboard": page_dashboard,
    "🔍 Transaction Lookup": page_transaction_lookup,
    "💬 RAG Query": page_rag,
    "📜 Rule Engine": page_rules,
    "📈 Drift Monitor": page_drift,
}

with st.sidebar:
    st.markdown("## 🛡️ Fraud Platform")
    st.caption("Multi-layer Anomaly Detection + RAG + Agentic AI")
    st.divider()
    choice = st.radio("Sayfa", list(PAGES.keys()), label_visibility="collapsed")
    st.divider()
    health = api_health()
    if health.get("status") == "ok":
        st.success(f"🟢 API Online\n{health.get('scored_rows', 0):,} satır")
    else:
        st.error("🔴 API Offline")
        st.caption("`uvicorn src.api.main:app`")
    st.divider()
    st.caption("v1.0 • IEEE-CIS tabanlı")

PAGES[choice]()
