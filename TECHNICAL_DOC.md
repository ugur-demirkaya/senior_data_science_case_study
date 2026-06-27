# Teknik Dokümantasyon — Fraud & Anomali Tespit Platformu

---

## Sistem Mimarisi Şeması

### Genel Mimari

```mermaid
graph TB
    subgraph "Veri Katmanı"
        RAW[CSV Raw Data]
        PQ[Parquet Processed]
        CHR[ChromaDB Vektör DB]
    end

    subgraph "İşlem Katmanı"
        DL[DataLoader]
        DP[DataProfiler]
        FE[FeatureEngineer]
        AE[AnomalyEngine]
        CE[ContextEngine]
        RE[RuleEngine]
    end

    subgraph "AI Katmanı"
        RAG[RAG Pipeline]
        BUS[MessageBus]
        DA[data_agent]
        FA[feature_agent]
        AA[anomaly_agent]
        RA[rule_agent]
        EA[explain_agent]
        ORC[Orchestrator]
    end

    subgraph "API Katmanı"
        API[FastAPI]
        SC[/score]
        EX[/explain]
        RV[/rules/evaluate]
        RQ[/rag/query]
        HL[/health]
        UI[Streamlit Demo]
    end

    subgraph "LLM Katmanı"
        OLL[Ollama Server]
        G4[gemma4:e2b 7.2GB]
        QW[qwen2.5:1.5b 986MB]
        G3[gemma3:1b 815MB]
    end

    subgraph "MLOps Katmanı"
        MLF[MLflow Tracking]
        DRIFT[Drift Report<br/>Evidently/PSI]
    end

    RAW --> DL --> PQ
    DL --> DP
    PQ --> FE --> AE --> CE --> RE

    FE --> AA
    AE --> AA
    CE --> RA
    RE --> RA
    RAG --> EA

    BUS --- DA & FA & AA & RA & EA
    ORC -->|LLM delegation| BUS
    DA -->|query| DL
    FA -->|query| FE
    AA -->|query| AE
    RA -->|delegate| EA

    API --> SC & EX & RV & RQ & HL
    SC --> AE & CE & RE
    EX --> ORC & RAG
    RV --> AE & CE & RE
    RQ --> RAG
    UI -.->|HTTP| API

    AE -.->|train metrics| MLF
    PQ -.->|reference vs current| DRIFT

    OLL --- G4 & QW & G3
    ORC -->|orchestrator| G4
    DA & EA -->|worker_small| QW
    FA & AA & RA -->|worker_medium| G3
```

### Veri Akış Şeması

```mermaid
flowchart LR
    A[Transaction Request] --> B[/score Endpoint]
    B --> C[DataLoader]
    C --> D[FeatureEngineer<br/>36 feature]
    D --> E[AnomalyEngine<br/>5 katman]
    E --> F[ContextEngine<br/>6 adjuster]
    F --> G[RuleEngine<br/>10 YAML kural]
    G --> H[Final Score<br/>+ Risk Level]
    H --> I[JSON Response]

    E -.->|anomaly_score| J[/rules/evaluate]
    F -.->|adjusted_score| J
    G -.->|triggered rules| J

    H -.->|high risk| K[/explain]
    K --> L[ExplainAgent]
    L --> M[RAG Pipeline]
    M --> N[ChromaDB Retrieval]
    N --> O[LLM Generation]
    O --> P[Türkçe Açıklama]
```

### Multi-Agent İletişim Şeması

```mermaid
sequenceDiagram
    participant ORC as Orchestrator
    participant DA as data_agent
    participant FA as feature_agent
    participant AA as anomaly_agent
    participant RA as rule_agent
    participant EA as explain_agent

    ORC->>DA: TASK (load data)
    DA->>DA: load + profile
    DA-->>ORC: RESULT
    DA-xFA: BROADCAST (data_loaded)

    ORC->>FA: TASK (build features)
    FA->>DA: QUERY (data quality?)
    DA-->>FA: RESULT (quality report)
    FA->>FA: build 36 features
    FA-->>ORC: RESULT

    ORC->>AA: TASK (detect anomalies)
    AA->>FA: QUERY (feature list?)
    FA-->>AA: RESULT (feature info)
    AA->>AA: 5-layer detection
    AA->>EA: DELEGATE (high risk explain)
    EA-->>AA: RESULT (explanation)
    AA-->>ORC: RESULT
    AA-xRA: BROADCAST (anomaly_detected)

    ORC->>RA: TASK (evaluate rules)
    RA->>AA: QUERY (score stats?)
    AA-->>RA: RESULT (mean, std)
    RA->>RA: context adjust + rules
    RA->>EA: DELEGATE (priority-1 explain)
    EA-->>RA: RESULT (explanation)
    RA-->>ORC: RESULT
    RA-xEA: BROADCAST (rules_evaluated)
```

---

## Adım 1: Veri Yükleme ve Hazırlık

### Yapılan İşlemler

**Veri Birleştirme:** IEEE-CIS Fraud Detection veri setinden `train_transaction.csv` (590.540 satır, 394 kolon) ve `train_identity.csv` (144.233 satır, 41 kolon) dosyaları `TransactionID` üzerinden `left join` ile birleştirilmiştir.

Left join seçilmesinin nedeni: Her transaction'ın identity bilgisi olmayabilir. Fraud tespiti için tüm transaction'ları korumak kritiktir — right join veya inner join, identity bilgisi olmayan fraud transaction'ları kaybettirirdi.

**Null Analizi:** 434 kolonun 414'ünde null değer tespit edildi. Null oranı >%50 olan 214 kolon belirlendi. Bu kolonlar düşürülmedi çünkü Vxxx, Cxxx, Dxxx gibi alanlar model için anlamlı olabilir.

**Kolon Tipi Çıkarımı:** Otomatik tip belirleme yapıldı:
- `numeric`: Sürekli sayısal alanlar (260 kolon)
- `categorical_numeric`: ≤20 unique değere sahip sayısal alanlar (143 kolon)
- `categorical`: String/object alanlar (31 kolon)

`categorical_numeric` ayrımı yapıldı çünkü C1-C14, M1-M9 gibi alanlar sayısal görünse de aslında kategorik davranış sergilemektedir.

**Kalite Raporu:** Duplicate row sayısı (0), high cardinality kolonları (3 adet), tip dağılımı raporlanmıştır.

**Cardinality Analizi:** Kategorik alanlar içinde >100 unique değere sahip 3 kolon tespit edildi.

### Uygulama Detayları

- `src/data/loader.py` — `DataLoader` sınıfı
- `load()`: CSV okuma (`pd.read_csv`) → merge → Parquet kaydetme (`df.to_parquet`, pyarrow engine)
- Parquet dönüşümü: İlk çalıştırmada CSV → Parquet, sonraki çalıştırmalarda mevcut Parquet dosyası okunur
- `load_processed()`: Var olan Parquet dosyasını okur, yoksa `load()` ile CSV'den üretir
- `quality_report()`: Null, tip, cardinality analizi
- `infer_types()`: Otomatik tip çıkarımı
- `analyze_cardinality()`: High cardinality tespiti
- Sample desteği: `sample_size` parametresi ile alt küme üzerinde çalışma

---

## Adım 2: Data Profiling & Schema Intelligence

### Yapılan İşlemler

**Numeric/Categorical/Datetime Ayrımı:** `separate_columns()` metodu ile kolonlar tipe göre ayrıldı.

**Null Ratio Analizi:** Her kolonun null oranı hesaplandı ve azalan sırada raporlandı.

**Outlier Analizi:** İki yöntemle yapıldı:
- **IQR Yöntemi:** Q1-1.5*IQR ve Q3+1.5*IQR dışındaki değerler
- **Z-Score Yöntemi:** |Z|>3 olan değerler

Her iki yöntem birlikte kullanıldı çünkü IQR dağılımdan bağımsızken, Z-score normal dağılım varsayar. İkisinin karşılaştırılması dağılım yapısı hakkında bilgi verir.

**Dağılım Analizi:** Skewness ve kurtosis hesaplandı:
- |skewness|>1 → highly_skewed
- 0.5<|skewness|≤1 → moderately_skewed
- |skewness|≤0.5 → approximately_normal

İlk 50 numeric kolon analiz edildi (performans nedeniyle).

**Rare Categorical Analizi:** Frekansı <%1 olan kategorik değerler tespit edildi. Fraud detection'da rare değerler anomaly sinyali olabilir.

**Kolon İlişkileri:** Korelasyon >0.7 olan kolon çiftleri belirlendi. 100+ numeric kolon varsa varyans bazlı en önemli 50 kolon seçildi.

**Entity Davranış Patternleri:** `card1` bazında transaction sayısı, fraud sayısı, ortalama tutar analizi yapıldı.

### Uygulama Detayları

- `src/data/profiler.py` — `DataProfiler` sınıfı
- `full_profile()`: Tüm profiling adımlarını çalıştırır
- Sonuçlar `data/outputs/profile_*.csv` dosyalarına kaydedilir

---

## Adım 3: Feature Engineering

### Üretilen Feature'lar (36 adet)

**Temporal Feature'lar (11 adet):**
| Feature | Açıklama |
|---------|----------|
| txn_day | İşlem günü (TransactionDT // 86400) |
| txn_hour | İşlem saati (0-23) |
| day_of_week | Haftanın günü (0-6) |
| is_weekend | Hafta sonu mu (5,6) |
| is_night | Gece saati mi (22-05) |
| is_business_hours | İş saati mi (09-18) |
| time_since_last_txn | Aynı kartın son işleminden geçen süre |
| txn_count_prior | Kartın o ana kadarki işlem sayısı |
| night_high_amount | Gece + yüksek tutar |
| weekend_high_amount | Hafta sonu + yüksek tutar |
| product_rarity | Ürün kodunun nadirlik skoru |

**Entity Feature'lar (10 adet):**
| Feature | Açıklama |
|---------|----------|
| user_expanding_mean | Kartın expanding ortalama tutarı (shift+1) |
| user_expanding_std | Kartın expanding standart sapması |
| user_expanding_median | Kartın expanding medyan tutarı |
| user_expanding_count | Kartın expanding işlem sayısı |
| amount_zscore | Tutarın Z-skoru |
| amount_ratio_to_mean | Ortalamaya oran |
| user_amount_cv | Varyasyon katsayısı |
| amount_deviation_5x | Ortalamanın 5 kat üstü |
| amount_deviation_10x | Ortalamanın 10 kat üstü |
| is_trusted_user | 50+ işlem yapmış kullanıcı |

**Relational Feature'lar (11 adet):**
| Feature | Açıklama |
|---------|----------|
| card_addr_freq | Kart-adres kombinasyon frekansı |
| card_n_addr | Kartın farklı adres sayısı |
| email_domain_match | P/R email domain eşleşmesi |
| email_provider_match | P/R email provider eşleşmesi |
| country_card_freq | Ülke-kart kombinasyon frekansı |
| user_n_device_types | Kartın farklı cihaz sayısı |
| c_cols_sum | C kolonları toplamı |
| c_cols_mean | C kolonları ortalaması |
| c_cols_std | C kolonları standart sapması |
| d_cols_null_count | D kolonları null sayısı |
| d_cols_mean | D kolonları ortalaması |

**Context Feature'lar (5 adet):**
| Feature | Açıklama |
|---------|----------|
| geo_risk_score | Coğrafi risk skoru (nadircountry=dahayüksek) |
| is_foreign | Yabancı ülke mi (addr2≠87) |
| product_rarity | Ürün nadirlik skoru |
| is_high_volume_user | 100+ işlem yapmış kullanıcı |
| m_cols_match_count | M kolonları "T" eşleşme sayısı |

### Data Leakage Önlemi

Entity feature'lar `expanding() + shift(1)` ile üretilmiştir. Bu, her işlem sırasında sadece o ana kadarki bilgileri kullanmayı sağlar — gelecekteki fraud bilgisi sızdırmaz.

Önceki versiyonda `user_fraud_rate`, `product_risk_score` gibi label-dependent feature'lar vardı. Bunlar kaldırıldı çünkü üretim ortamında `isFraud` etiketi mevcut olmayacaktır.

---

## Adım 4: Multi-Layer Anomali Detection Engine

### Mimari: Strategy Pattern

```
BaseDetector (ABC)
├── ColumnDetector       — Kolon bazlı anomali (IsolationForest)
├── MultivariateDetector — Çok değişkenli anomali (IsolationForest)
├── EntityDetector       — Entity davranış anomali (rule-based)
├── TemporalDetector     — Zaman bazlı anomali (rule-based)
└── SupervizedDetector   — Gözetimli anomali (XGBoost)
```

### Katman Detayları

**1. ColumnDetector:** En yüksek varyanslı 30 numeric kolon seçilir. RobustScaler ile normalize edilip IsolationForest (contamination=0.01) uygulanır. `score_samples()` negatif değer döner → 1-normalized ile [0,1] aralığına çevrilir.

**2. MultivariateDetector:** 50 engineered feature üzerinde IsolationForest (200 estimator) çalışır. Feature seçimi: Önce domain-specific feature'lar (txn_hour, amount_zscore, geo_risk_score vb.), yetersizse varyans bazlı tamamlama.

**3. EntityDetector:** Rule-based skorlama:
- %35 Z-score sapması (amount_zscore / 5)
- %25 Ortalamaya oran (amount_ratio_to_mean / 10)
- %20 Düşük işlem sayısı (1 / (1 + count))
- %20 Çoklu cihaz (user_n_device_types / 5)

**4. TemporalDetector:** Zaman bazlı skorlama:
- Gece saati: +0.15 (is_night * boost, boost=0.10, gece çarpanı 1.5×)
- Hafta sonu: +0.05 (sadece yüksek tutarlı işlemler)
- Velocity (<300s): +0.20, (<60s): +0.30 (0.20 × 1.5)
- Saat sapması: mode_hour'dan sapma / 12 × 0.25

**5. SupervizedDetector:** XGBoost gözetimli model:
- Time-based split (80/20) ile eğitilmiş XGBoost classifier
- Preprocessing pipeline: >%95 null kolon düşürme → median imputation → frequency encoding (11 kategorik kolon) → log1p(TransactionAmt) → categorical kolonları çıkarma
- Model artifacts: `supervized_model.pkl` + `supervized_artifacts.pkl` (feature_columns, freq_maps, median_values, high_null_cols, cat_cols)
- Fallback: Model dosyası yoksa sistem 4 unsupervised katmanla çalışır (backward compatible)
- Sonuç: `predict_proba()[:, 1]` → [0,1] aralığında fraud olasılığı

### Neden 5 Katman?

İlk 4 katman gözetimsiz (unsupervised) anomali tespiti yapar — label bilgisi olmadan istatistiksel ve davranışsal anomalileri yakalar. Ancak gözetimsiz yöntemler fraud-normal ayrımında yapısal olarak sınırlıdır (tek başına AUC 0.55-0.72).

SupervizedDetector bu sınırlamayı aşar (AP=0.556, AUC-ROC=0.919) ve katmanlı mimarinin değerini korur:
- **Karar kalitesi:** Supervized model fraud'ı doğru sıralar (AP=0.556)
- **Açıklanabilirlik:** Unsupervised katmanlar "neden fraud?" sorusuna cevap verir
- **Dayanıklılık:** Supervized model drift ederse, unsupervised katmanlar güvenlik ağı olur

---

## Adım 5: Score Aggregation

### Normalizasyon: MinMax

Her katmanın skorları [0,1] aralığına normalize edilir:
```
normalized = (score - min) / (max - min)
```

MinMax seçilmesinin nedeni: Z-score normalizasyon negatif değerler üretir, anomaly score negatif olmamalıdır. Percentile-based normalizasyon outlier'lardan etkilenir. MinMax basit, yorumlanabilir ve [0,1] aralığı garantilidir.

### Weighted Aggregation

| Katman | Ağırlık | Tek Başına AP | Tek Başına AUC-ROC (ref) | Gerekçe |
|--------|---------|---------------|--------------------------|---------|
| column | 0.10 | 0.088 | 0.723 | Tek kolon anomalisi zayıf sinyal |
| multivariate | 0.15 | 0.053 | 0.622 | Orta sinyal, IF 200 estimator |
| entity | 0.10 | 0.049 | 0.576 | Davranış sapması, destekleyici |
| temporal | 0.10 | 0.042 | 0.552 | Zaman faktörü, destekleyici |
| **supervized** | **0.55** | **0.556** | 0.919 | En güçlü sinyal, karar verici |

**Sonuç:** Fraud mean=0.581, Normal mean=0.163, Separation=+0.418

### Ağırlık Belirleme Yöntemi

Ağırlıklar 3 aşamada belirlenmiştir:

**1. Per-katman AUC/AP analizi:** Her katmanın tek başına performansı ölçülmüş, supervized katmanın ezici üstünlüğü doğrulanmıştır.

**2. Grid search doğrulama:** Supervized ağırlığı 0.50-1.00 arası sweep edilmiş, AUC-optimal nokta sup=0.95 bulunmuştur.

**3. Bilerek sapma (0.95 → 0.55):** Grid search AUC-optimal'ı 0.95 önerse de 0.55 seçilmiştir çünkü:
- AUC farkı önemsiz (full dataset grid search: 0.9739 vs 0.9782, fark 0.004; test setinde unsupervised katmanlar AP'yi 0.556'dan 0.232'ye düşürmektedir)
- Supervized=0.95 olursa unsupervised katmanların toplam ağırlığı %5 kalır, açıklanabilirlik kaybolur
- Production'da model drift olursa unsupervised katmanlar güvenlik ağı olur
- Müşteriye "neden fraud?" sorusuna unsupervised katmanlar cevap verir

### Unsupervised Katmanların Gürültü Etkisi

| Skor | AP (AUC-PR) | AUC-ROC (ref) |
|------|-------------|---------------|
| 4 katman unsupervised | 0.061 | 0.646 |
| 5 katman (sup=0.55) | 0.232 | 0.830 |
| Supervized tek başına | 0.556 | 0.919 |

Unsupervised katmanlar gürültü ekleyerek AP'yi 0.556'dan 0.232'ye düşürmektedir. Bu bilinçli bir trade-off'dur: AP'den feragat ediliyor ama açıklanabilirlik ve dayanıklılık kazanılıyor.

---

## Adım 6: Context Adjust Engine

### Tasarım Gerekçesi

İstatistiksel anomali tespiti her durumu doğru değerlendiremez. Örneğin gece saatinde yapılan bir işlem istatistiksel olarak anomali olabilir, ama güvenilir bir kullanıcının düzenli gece işlemi yapması false positive'dir. Context engine bu tür durumları düzeltir.

### 6 Context Adjuster

**1. BusinessHoursAdjuster (+0.10 / +0.15):**
İş saatleri dışındaki işlemlere +0.10, gece (22-05) işlemlerine +0.15 boost. Gece işlemleri daha yüksek boost alır çünkü fraud riski daha yüksektir.

**2. WeekendAdjuster (+0.05):**
Hafta sonu + yüksek tutar işlemlerine +0.05. Sadece hafta sonu yeterli değil — yüksek tutar ile birleşince anlamlı.

**3. TrustedEntityAdjuster (-0.15):**
50+ işlem yapmış kullanıcılara -0.15 discount. Bu kullanıcıların geçmişi kanıtlanmıştır, anomali skorları düşürülür.

**4. HighVolumeAdjuster (-0.10):**
100+ işlem yapmış kullanıcılara -0.10 discount. Yüksek hacimli kullanıcıların işlem pattern'leri daha iyi bilinir.

**5. VelocityAdjuster (+0.20 / +0.30):**
Son işlemden <300 saniye geçen işlemlere +0.20, <60 saniyeye +0.30. Velocity attack kart testi göstergesidir.

**6. AmountDeviationAdjuster (+0.15 / +0.25):**
Ortalamanın 5x üstüne +0.15, 10x üstüne +0.25. Tutar sapması account takeover göstergesidir.

### False Positive Azaltım Etkisi

| Metrik | Context Öncesi | Context Sonrası | Değişim |
|--------|---------------|-----------------|---------|
| Fraud mean | 0.581 | 0.535 | -7.9% |
| Normal mean | 0.163 | 0.187 | +14.7% |
| Separation | 0.418 | 0.349 | -16.5% |

Context adjustment sonrası normal transaction'ların skoru artmış, fraud'ların azalmıştır. Bu beklenen bir sonuçtur: TrustedEntity ve HighVolume adjuster'ları güvenilir kullanıcıları ödüllendirir ve bu kullanıcılar arasında hem normal hem fraud işlemler vardır. Separation düşmesi, context engine'in false positive azaltımı yaparken bazı fraud skorlarını da düşürdüğünü gösterir. Rule engine bu açığı kapatır.

### Neden Bu 6 Kural?

- BusinessHours/Weekend: Zaman bağlamı olmadan her gece işlemi şüpheli görünür
- TrustedEntity/HighVolume: Geçmişi kanıtlanmış kullanıcıları cezalandırmak adil değil
- Velocity: Kart testi saldırılarını spesifik olarak hedefler
- AmountDeviation: Account takeover senaryolarını yakalar

---

## Adım 7: Rule Engine

### YAML Yapılandırma Formatı

```yaml
rules:
  - id: R001
    name: "High Amount Foreign Night"
    condition: "TransactionAmt > 5000 and is_foreign == 1 and is_night == 1"
    priority: 1
    action: "flag_critical"
    risk_boost: 0.30
    explanation: "Yüksek tutarlı yabancı gece işlemi: {TransactionAmt}"
```

### 10 Kural Tanımı

| Kural ID | Ad | Koşul | Öncelik | Boost |
|----------|-----|-------|---------|-------|
| R001 | High Amount Foreign Night | Tutar>5000 & yabancı & gece | 1 | +0.30 |
| R002 | Velocity Attack | Son işlem <120s | 1 | +0.25 |
| R007 | Cross Country Transaction | Yabancı & son işlem <3600s | 1 | +0.30 |
| R003 | New Device High Amount | >2 cihaz & tutar>1000 | 2 | +0.20 |
| R004 | Email Domain Mismatch Rapid | Email uyuşmazlığı & son işlem <600s | 2 | +0.15 |
| R005 | Card Address Mismatch | >5 adres & match<3 | 2 | +0.15 |
| R008 | Cash Out Night High | Gece & tutar>2000 & 5x sapma | 2 | +0.20 |
| R009 | Billing Shipping Mismatch Foreign | Yabancı & >3 adres & tutar>1000 | 2 | +0.15 |
| R006 | First Transaction High Amount | <2 işlem & tutar>500 | 3 | +0.10 |
| R010 | Repeated Small Amounts | Son işlem <300s & tutar<10 | 3 | +0.10 |

### Priority Mekanizması

- **Priority 1:** En kritik fraud senaryoları (yüksek tutar+yabancı+gece, velocity, cross-country)
- **Priority 2:** Orta riskli senaryolar (yeni cihaz, email uyuşmazlığı, adres uyuşmazlığı)
- **Priority 3:** Düşük riskli ama izlenmesi gereken senaryolar (ilk işlem, küçük tekrarlar)

Kurallar öncelik sırasına göre sıralanır ve değerlendirilir. Yüksek öncelikli kuralların tetiklenmesi daha acil müdahale gerektirir.

### Conflict Resolution: max_boost

Birden fazla kural tetiklendiğinde tüm boost'lar toplanmaz — en yüksek boost alınır.

Neden max_boost? Sum boost çakışan kuralların skorunu aşırı şişirir. Örneğin R001 (+0.25) + R002 (+0.20) = +0.45, bu final skoru 1.0'ın üzerine çıkarabilir. Max_boost daha konservatiftir ve her kuralın etkisini korur.

### Vektörize Implementasyon (Optimizasyon)

İlk implementasyon `iterrows()` + `eval()` ile her satırı tek tek işliyordu — 590K satırda ~140 saniye. Bu yapı NumPy boolean masking + regex-based condition parser ile vektörize edilmiştir.

**Mimari:**

```
YAML koşul stringi ("X>5 and Y==1")
    ↓ regex parser (_CLAUSE_RE)
(col, operator, value) çiftleri
    ↓ NumPy ufuncs (np.greater, np.equal, ...)
Boolean mask'ler
    ↓ bitwise & ile birleştirme
Tek boolean Series (tetiklenen satırlar)
    ↓ np.where(mask, boost, 0.0)
Nümerik risk boost katmanı
```

- **Regex:** `^\s*(\w+)\s*(==|!=|>=|<=|>|<)\s*([0-9.]+)\s*$` her clause'u parse eder
- **Operator mapping:** `_OPS` dict'i string → `np.greater`, `np.equal`, vs.
- **Fail-safe:** Eksik kolon → `pd.Series(False)`, parse edilemeyen clause → `eval()` fallback
- **Detay modu:** `evaluate(df, with_detailed_explanations=True)` template formatlama opsiyonel

| Versiyon | Yöntem | 590K satır |
|----------|--------|------------|
| v1 (iterrows + eval) | Satır bazlı `eval()` | ~140 saniye |
| v2 (vektörize) | NumPy boolean mask + regex | **0.12 saniye** |
| **Hız artışı** | — | **~1170×** |

Her iki versiyon da aynı hit sayılarını üretir (R002=38.529, R005=234.935, vs.) — yani sadece hız iyileştirmesi, davranış değişikliği yoktur.

### Explainability

Her kural tetiklendiğinde `explanation` template'i formatlanır:
```
R001: "Yüksek tutarlı yabancı gece işlemi: 523.50"
R002: "Velocity attack: Son işlemden 45 saniye geçmiş"
```

Detaylı açıklama `with_detailed_explanations=True` ile üretilir; hız modunda kısa `"R001(High Amount Foreign Night: +0.30)"` etiketi kullanılır. Bu açıklamalar RuleEngine çıktısında `rule_explanation` alanında birleştirilir.

### Sonuçlar

| Metrik | Değer |
|--------|-------|
| Final fraud mean | 0.658 |
| Final normal mean | 0.224 |
| Separation | +0.434 |
| Kuralları tetikleyen satır | 293.119 / 590.540 |
| Rule evaluation süresi | 0.12 saniye (vektörize, 590K satır) |

---

## Adım 8: RAG Pipeline

### Mimari

```
Knowledge Base (3 MD dosyası)
    ↓ sentence-transformers (all-MiniLM-L6-v2)
Embedding Üretimi (42 chunk)
    ↓ ChromaDB (persistent)
Vector Search (cosine similarity)
    ↓ Top-K dokümanlar
LLM Context Injection (Ollama gemma4:e2b)
    ↓
Türkçe Yanıt
```

### Knowledge Base İçeriği

**fraud_policy.md:** Türkçe dolandırıcılık politikası dokümanı. Velocity saldırısı, kart testi, account takeover, iç tehdit gibi fraud senaryolarını tanımlar.

**anomaly_guidelines.md:** Anomali tespit yönergeleri. IQR, Z-score, IsolationForest gibi yöntemlerin açıklamaları ve threshold önerileri.

**experimental_rules.md:** 5 deneysel kural (case study notu: "deneme amaçlı bazı var olmayan kuralları sisteme ekleyip RAG pipeline uygulayabilirsiniz"):
- Ritüelistik tutar pattern'leri (777, 999 gibi)
- Zaman simetrisi (12 saat aralıklar)
- Cihaz değişim hızı
- Ülke risk matrisi
- Frekans anomalisi

### RAG Metotları

- `query()`: Basit soru-cevap. Embedding → retrieve → LLM generate
- `reasoning()`: Multi-query retrieval + 4 adımlı reasoning chain + risk değerlendirmesi
- `explain_transaction()`: Transaction bilgisi + kural açıklaması ile why-suspicious analizi
- `reindex()`: Knowledge base'i yeniden indeksler

### Local LLM Kullanımı

Tüm LLM çağrıları Ollama üzerinden local modeller ile yapılmaktadır. Ücretli API kullanılmamıştır.

---

## Adım 9: Agentic AI Yapısı

### Multi-Agent Mimari

```
Orchestrator (gemma4:e2b — LLM delegation)
    │
    ├── MessageBus (pub/sub)
    │
    ├── data_agent (qwen2.5:1.5b)    — Veri yükleme & profiling
    ├── feature_agent (gemma3:1b)     — Feature engineering
    ├── anomaly_agent (gemma3:1b)     — Anomali tespiti
    ├── rule_agent (gemma3:1b)        — Context + rule evaluation
    └── explain_agent (qwen2.5:1.5b)  — RAG açıklama
```

### Model Seçimi

| Rol | Model | Boyut | Neden |
|-----|-------|-------|-------|
| Orchestrator | gemma4:e2b | 7.2GB | Karar verme ve planlama için güçlü model |
| Worker (hafif) | qwen2.5:1.5b | 986MB | Basit LLM assessment görevleri |
| Worker (orta) | gemma3:1b | 815MB | Feature/anomaly/rule değerlendirmeleri |

Aynı anda en fazla ~8GB model RAM'de tutulabilir (19GB available, işletim sistemi hariç).

### Agent-to-Agent İletişim

3 iletişim mekanizması:

**1. Query (Soru-Cevap):** Bir agent diğerine bilgi sorar:
- `feature_agent → data_agent`: Veri kalitesi bilgisi alır
- `anomaly_agent → feature_agent`: Feature listesi alır
- `rule_agent → anomaly_agent`: Skor istatistikleri alır

**2. Delegate (Görev Devri):** Bir agent diğerine alt görev verir:
- `anomaly_agent → explain_agent`: Yüksek riskli işlemler için açıklama talep eder
- `rule_agent → explain_agent`: Priority-1 kurallar tetiklendiğinde açıklama talep eder

**3. Broadcast (Yayın):** Bir agent tüm diğerlerine olay bildirir:
- `data_agent → *`: "data_loaded" olayı
- `anomaly_agent → *`: "anomaly_detected" olayı
- `rule_agent → *`: "rules_evaluated" olayı

### Task Delegation Mekanizması

**2 katmanlı delegation:**

**Katman 1 — Orchestrator LLM Delegation:**
Orchestrator, gemma4:e2b modeline pipeline durumunu anlatır ve hangi agent'ların çalışması gerektiğini sorar. LLM parallel/sequential planı JSON olarak döner. `_validate_plan()` dependency check yapar — data yüklenmeden feature_agent çalışamaz.

**Katman 2 — Agent-Initiated Delegation:**
Agent'lar kendi uzmanlık alanlarında alt görevler devredebilir. AnomalyAgent yüksek risk oranı tespit edince ExplainAgent'a delegate eder. RuleAgent priority-1 kurallar tetiklenince ExplainAgent'a delegate eder.

### Parallel Execution

LLM'in planında parallel olarak işaretlenen agent'lar `ThreadPoolExecutor` ile eşzamanlı çalıştırılır. Dependency validation, data dependency'si olmayan agent'ların paralel çalışmasına izin verir.

### MessageBus

- `Message` dataclass: sender, receiver, msg_type, payload, message_id, parent_id
- `MessageType` enum: TASK, RESULT, DELEGATE, QUERY, BROADCAST, ERROR
- Subscriber pattern: Her agent kaydolur
- History: Tüm mesajlar kayıt altında

### Test Sonuçları

Pipeline çalıştırmasında:
- Toplam mesaj: 14
- Agent-to-agent mesaj: 4 (query + delegate)
- Orchestrator mesaj: 10 (task + result)
- Tetiklenen delegation'lar: anomaly→explain, rule→explain

### Local LLM Kullanımı

Tüm agent'lar Ollama local modelleri kullanmaktadır. Ücretli API kullanılmamıştır.

---

## Adım 10: API Servisleştirme

### Endpoint'ler

| Endpoint | Metod | İşlev |
|----------|-------|-------|
| `/score` | POST | Anomali skorlama |
| `/explain` | POST | Açıklanabilirlik |
| `/rules/evaluate` | POST | Kural değerlendirme |
| `/rag/query` | POST | RAG sorgulama |
| `/health` | GET | Sistem durumu |

### Modülerlik

Helper fonksiyonlar endpoint'ler arası kod tekrarını önler:
- `_get_transaction_df()`: Transaction ID ile veri setinden satır bulur
- `_run_anomaly_pipeline()`: Feature engineering → anomaly → context pipeline
- `_run_rule_pipeline()`: Rule evaluation pipeline

DI Container üzerinden tüm servisler inject edilir, endpoint'ler servis oluşturma detayını bilmez.

### Pydantic Schemas

Her endpoint'in kendi request/response modeli vardır:
- `ScoreRequest/ScoreResponse`
- `ExplainRequest/ExplainResponse`
- `RuleEvaluateRequest/RuleEvaluateResponse`
- `RAGQueryRequest/RAGQueryResponse`
- `HealthResponse`

### Hata Yönetimi

- Transaction bulunamazsa → 404
- Pipeline hatası → 500
- Pydantic validation → 422 (otomatik)

### Pre-Computed Cache Mimarisi

API, pipeline çıktısını (anomaly_scores.parquet, context_adjusted_scores.parquet, rule_evaluation.parquet) başlangıçta belleğe yükler. Her `/score` ve `/rules/evaluate` çağrısında model inference yapmaz — cache'ten lookup yapar (~50ms). Featured data (101MB) lazy-load ile sadece `/explain` çağrıldığında yüklenir.

### Streamlit Demo UI

FastAPI servisi çalışırken `streamlit_app.py` ile interaktif demo arayüzü sunulur (`http://localhost:8501`). 5 sayfadan oluşur:

| Sayfa | İşlev |
|-------|-------|
| Dashboard | API health, mimari özet, performans metrikleri |
| Transaction Lookup | TransactionID seç → 5 katman skor + gauge + radar chart + tetiklenen kurallar |
| RAG Query | Türkçe soru sor → ChromaDB'den cevap + kaynaklar (180s timeout, Ollama soğuk başlangıç için) |
| Rule Engine | 10 YAML kural detayı + hit istatistikleri bar chart |
| Drift Monitor | PSI tablosu, drifted kolonlar, top-30 dağılım chart |

Streamlit API'ye `requests` ile bağlanır, pipeline tekrar çalıştırmaz. Modül `streamlit run streamlit_app.py` ile başlatılır.

---

## Adım 11: Supervized ML Deneyleri

### Deney Süreci

7 notebook ile sistematik ML deneyleri yapılmıştır:

| Notebook | İçerik |
|----------|--------|
| 01_data_prep.py | Time-based split (80/20), >%95 null düşürme, median imputation, frequency encoding |
| 02_baseline_models.py | LightGBM + XGBoost, 5-fold CV, scale_pos_weight=27.6 |
| 03_shap_importance.py | SHAP TreeExplainer, top-20 feature importance |
| 04_threshold_optimization.py | F1-optimal ve cost-sensitive threshold analizi |
| 05_comparison.py | Unsupervised vs Supervized AUC/AP/separation karşılaştırması |
| 06_ensemble.py | Unsupervised+Supervized ensemble, alpha sweep |
| 07_conclusion.py | Sonuç özeti ve mimari entegrasyon planı |
| 08_threshold_analysis.py | Final score threshold analizi (AP, Precision@K) |

### Veri Hazırlama Detayları

**Split stratejisi:** Random split yerine time-based split kullanılmıştır. TransactionDT'nin %80. percentili cutoff olarak alınmış, önceki tarihler train, sonraki tarihler test olmuştur. Bu, production ortamını daha iyi simüle eder — model geçmişten öğrenip geleceği tahmin eder.

**Feature sayısı:** Orijinal veride 434 kolon. >%95 null olanlar düşürülmüş, categorical kolonlara frequency encoding uygulanmış, TransactionAmt_log eklenmiş → **443 feature** ile eğitilmiştir.

**SMOTE skip edilmiştir:** Tree-based modeller `scale_pos_weight=27.6` ile zaten imbalance'ı handle eder. SMOTE ile double-counting riski vardır.

**Hyperparameter tuning skip edilmiştir:** CV AUC zaten 0.963, tuning ile +0.01-0.02 beklenir ama CV-Test gap'inin asıl sebebi distribution shift'tir, parametre ile çözülemez.

### Model Sonuçları

| Model | Test AP | Test AUC-ROC (ref) | CV AUC-ROC | Eğitim Süresi |
|-------|---------|---------------------|------------|---------------|
| LightGBM | 0.550 | 0.908 | 0.961 | 105s |
| **XGBoost** | **0.556** | 0.919 | 0.963 | 349s |

CV-Test gap: 0.045. Bu fark distribution shift'tendir — zamanla fraud pattern'i değişmektedir.

**IEEE-CIS yarışma 1.'si AUC=0.9693** (devasa ensemble). Tek XGBoost ile AP=0.556 makul bir sonuçtur.

### SHAP Feature Importance

Top-10 feature'lar varyansın %27'sini, top-50 %72'sini, top-100 %88'ini açıklamaktadır. Geri kalan 343 feature sadece %12 katkı yapmaktadır.

| Feature | SHAP Değeri | Kaynak |
|---------|-------------|--------|
| C13 | 0.304 | Orijinal (Vesta) |
| C14 | 0.217 | Orijinal (Vesta) |
| V258 | 0.194 | Orijinal (Vesta, PCA) |
| C1 | 0.187 | Orijinal (Vesta) |
| V70 | 0.173 | Orijinal (Vesta, PCA) |
| card6_freq | 0.172 | Frequency encoding |
| d_cols_mean | 0.158 | **Bizim ürettiğimiz** |
| TransactionAmt | 0.154 | Orijinal |
| C11 | 0.148 | Orijinal (Vesta) |
| D1 | 0.132 | Orijinal (Vesta) |

### Ensemble Deneyi

Unsupervised + Supervized skorlar α parametresi ile birleştirilmiştir: `final = α × unsupervised + (1-α) × supervized`

En iyi α=0.1 (10% unsupervised + 90% supervised) → AP=0.557. Supervized tek başına ile karşılaştırıldığında marginal kazanç (+0.001). Ensemble ek değeri düşük — supervized tek başına yeterli.

---

## Adım 12: Threshold Analizi

### Metrik Seçimi: AP (AUC-PR)

Veri %3.5 fraud oranıyla yüksek derecede dengesiz olduğundan **AP (AUC-PR)** temel metrik olarak kullanılmıştır. AUC-ROC dengesiz veride yanıltıcıdır — çoğunluk sınıfı (%96.5 normal) sonucu domine eder. AP sadece pozitif sınıfın (fraud) ne kadar iyi sıralandığını ölçer.

| Skor | AP (AUC-PR) | AUC-ROC (ref) | Yorum |
|------|-------------|---------------|-------|
| Final Score (5 katman) | 0.232 | 0.830 | AP daha dürüst: "fraud sıralaması zayıf" |
| Supervized tek başına | 0.556 | 0.919 | AP farkı çok daha dramatik |

### Final Score Dağılımı (Test Set)

| İstatistik | Fraud | Normal |
|------------|-------|--------|
| Mean | 0.536 | 0.187 |
| Median | 0.549 | 0.150 |
| Std | 0.292 | 0.204 |

Separation: +0.349 (fraud ortalama normal'den yüksek — pozitif ayrım)

### F1-Optimal Threshold

Precision-Recall eğrisi üzerinde F1 maksimize edilmiştir:

| Metrik | Değer |
|--------|-------|
| Threshold | 0.71 |
| F1 | 0.311 |
| Precision | 0.308 |
| Recall | 0.314 |

### Cost-Sensitive Threshold

FN (kaçırılan fraud) ve FP (yanlış alarm) maliyetleri oranıyla toplam maliyet minimize edilmiştir:

| FN:FP Oranı | Threshold | Recall | Precision | FN | FP |
|-------------|-----------|--------|-----------|----|----|
| 10:1 | 0.50 | 0.567 | 0.180 | 1.759 | 10.499 |
| 5:1 | 0.71 | 0.311 | 0.309 | 2.802 | 2.826 |
| 20:1 | 0.39 | 0.671 | 0.131 | 1.337 | 18.133 |
| 50:1 | 0.18 | 0.853 | 0.074 | 598 | 43.589 |

### Precision@K — Operasyonel Senaryolar

İnceleme ekibinin kapasitesi biliniyorsa, en şüpheli K işlem gönderilir:

| K | %ile | Precision | Recall | Threshold |
|---|------|-----------|--------|-----------|
| 500 | 0.4% | 0.538 | 0.066 | 1.000 |
| 1.000 | 0.8% | 0.480 | 0.118 | 0.935 |
| 5.000 | 4.2% | 0.275 | 0.339 | 0.688 |
| 10.000 | 8.5% | 0.200 | 0.492 | 0.555 |

### Threshold Seçimi — İş Kararı

Threshold teknik değil, **iş kararıdır**. Üç senaryo:

1. **F1-optimal (0.71):** Dengeli — 3 şüpheli işaretlenenin 1'i gerçekten fraud. İnceleme ekibi kapasitesi sınırlıysa.
2. **Cost-optimal (0.50):** Kaçırılan fraud'un maliyeti yüksekse — %57 fraud yakalanır ama false positive yüksektir.
3. **Precision@K:** İnceleme kapasitesi kesin olarak biliniyorsa — en verimli kullanım.

---

## Adım 13: İyileştirme Önerileri

### 1. İki Aşamalı Mimari (En Büyük Etki)

Mevcut mimaride 5 katman weighted average ile birleştirilmektedir ve unsupervised gürültü AP'yi düşürmektedir. Önerilen:

```
1. AŞAMA: Supervized model → karar (fraud mu?)
2. AŞAMA: Unsupervised katmanlar → açıklama (neden?)
```

Unsupervised katmanlar karar mekanizmasından çıkarılıp açıklama mekanizmasına taşınırsa AP 0.232'den 0.556'ya çıkar. Tek dosya değişikliğiyle uygulanabilir.

### 2. Feature Selection (Orta Etki)

443 feature'ın 343'ü sadece %12 SHAP katkı yapıyor. Top-100 feature ile tekrar eğitilirse overfitting azalır ve CV-Test gap daralabilir. Beklenen etki: AP +0.02-0.03.

### 3. Model Ensemble (Orta Etki)

LightGBM + XGBoost + CatBoost blending ile IEEE-CIS 1.'si benzeri yaklaşım. Beklenen etki: Test AUC +0.02-0.03.

### 4. Aktif Öğrenme (Uzun Vadeli)

CV-Test gap (0.045) distribution shift'ten. Modelin belirsiz olduğu örnekleri analistlere etiketletip haftalık güncelleme ile drift önlenir.

---

## Adım 14: MLOps & Monitoring

Bu aşama, case study'nin_CORE kapsamı dışında ancak production-grade sistemler için kritik olduğu için eklenmiştir. İki ana bileşenden oluşur: experiment tracking (MLflow) ve data drift monitoring (Evidently + manuel PSI fallback).

### MLflow — Experiment Tracking ve Model Registry

Supervised training adımı (`scripts/run_pipeline.py` içindeki `train_supervized` fonksiyonu) MLflow ile entegredir.

**Loglanan içerik:**

| Kategori | Alanlar |
|----------|---------|
| Parameters | `max_depth=7`, `learning_rate=0.05`, `n_estimators=1000`, `scale_pos_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `train_rows`, `test_rows`, `feature_count` |
| Metrics | `test_auc`, `test_average_precision`, `best_iteration` |
| Model | `mlflow.xgboost.log_model` ile XGBoost modeli, `infer_signature` ile input/output signature, `input_example` |
| Experiment | `fraud_detection_supervized` |

**Önemli teknik nokta:**

- `mlflow.autolog()` kullanılmadı — çünkü autolog + manuel `log_params` çakışması duplicate parametrelere yol açıyor. Bunun yerine tüm parametreler ve metrikler manuel loglanır.
- Model, `joblib.dump` sonrasında `mlflow.xgboost.log_model` ile kaydedilir — böylece artifact önce pickle olarak diske yazılır, sonra MLflow registry'ye yüklenir.
- MLflow yüklü değilse pipeline fail-soft çalışır — training normal tamamlanır, sadece loglama atlanır.

**Kullanım:**

```bash
# Pipeline çalıştır (training sırasında MLflow otomatik loglar)
python scripts/run_pipeline.py

# UI başlat
mlflow ui --host 127.0.0.1 --port 5000
```

### Evidently — Drift Monitoring (PSI)

Train ve test setleri arasındaki dağılım değişimini PSI (Population Stability Index) ile ölçer.

**Mimari sorunu:** Evidently 0.7.x, pydantic v1 ve Python 3.12 arasında bilinen bir uyumsuzluk içeriyor (`ForwardRef._evaluate() missing 1 required keyword-only argument`). Bu yüzden script (<code>scripts/run_drift_report.py</code>) **manuel PSI fallback** mekanizması kullanır:

1. Evidently import edilmeye çalışılır
2. Import veya rapor üretimi başarısız olursa → manuel PSI hesaplama devreye girer
3. İki mod da HTML + JSON çıktı üretir; `report_engine` alanı hangi motorun kullanıldığını gösterir

**PSI hesaplama:**

```
PSI = Σ (actual_pct - expected_pct) × ln(actual_pct / expected_pct)
```

- 10 eşit bin'e bölme
- Sıfır bölme önlemek için 0.0001 floor uygulanır
- `lo == hi` (değişmeyen feature) için PSI = 0

**Threshold'lar:**

| PSI | Yorum | Eylem |
|-----|-------|-------|
| < 0.1 | Drift yok | İzleme devam |
| 0.1 - 0.2 | Mild drift | Dikkatli izleme |
| > 0.2 | Drift tespit edildi | Retraining gerekli |

**Pipeline çıktısı (590K satır örneği):**

- Toplam kontrol edilen feature: 436
- Drift tespit edilen: 12 (D15, V1-V3, V6-V9, id_13, txn_day, vs.)
- En yüksek PSI: `txn_day` (14.2 — beklenen, çünkü train/test time-based split)

### CI/CD Pipeline (GitHub Actions)

`.github/workflows/ci.yml` her push ve PR'da çalışır:

1. **Lint job:** `compileall` ile syntax check + `flake8` (continue-on-error — stil hatası build'i kırmaz)
2. **Test job:** Key modül import testleri (`src.container.Container`, `src.rules.evaluator.RuleEvaluator`, `src.api.main.app`, `streamlit_app`, vs.) + `pytest` (continue-on-error)

CI, repo'ya push yaptıktan sonra GitHub'da "Actions" sekmesinde görünür.

---

## Ek: Tasarım Desenleri Özeti

| Desen | Uygulama | Amacı |
|-------|----------|-------|
| Strategy | BaseDetector + 5 detector (Column, Multivariate, Entity, Temporal, Supervized) | Farklı anomali algoritmalarını değiştirilebilir yapmak |
| Composite | BaseAdjuster + 6 adjuster | Context adjustment'ları birleştirmek |
| Facade | AnomalyEngine, ContextEngine, RuleEngine | Alt sistem karmaşıklığını gizlemek |
| Observer/Pub-Sub | MessageBus | Agent'lar arası gevşek bağlı iletişim |
| Dependency Injection | Container (dependency_injector) | Bağımlılıkları merkezi yönetmek |
| Template Method | BaseAgent + 5 agent | Agent davranış şablonu tanımlamak |

---

## Performans, SLA ve Gecikme Hedefleri

### Endpoint Latency Ölçümleri

| Endpoint | Ortalama Yanıt Süresi | Darboğaz | Açıklama |
|----------|----------------------|----------|----------|
| `GET /health` | ~5ms | Yok | Basit status check, LLM çağrısı yok |
| `POST /score` | ~15s | IsolationForest + XGBoost + Feature Engineering | Tek transaction için 5 katmanlı anomaly detection |
| `POST /rules/evaluate` | ~15s | IsolationForest + XGBoost + Rule Evaluation | /score + YAML kural değerlendirmesi |
| `POST /explain` | ~30s | Ollama LLM (2 çağrı) | RAG retrieval + LLM generation |
| `POST /rag/query` | ~15s | Ollama LLM + ChromaDB | Embedding + retrieval + generation |

### Darboğaz Analizi

| Bileşen | Süre | Toplam İçindeki Pay | Durum / Optimizasyon |
|---------|------|---------------------|---------------------|
| Feature Engineering | ~3s | %6 | Pre-computed featured_data.parquet kullanımı |
| IsolationForest (Column) | ~2s | %4 | Model caching, mini-batch inference |
| IsolationForest (Multivariate) | ~8s | %15 | Model caching, daha az estimator |
| SupervizedDetector (XGBoost) | ~4s | %7 | Model caching, GPU inference |
| Context Adjustment | ~1s | %2 | Vektörize işlemler zaten hızlı |
| **Rule Evaluation (vektörize)** | **~0.12s** | **~%0** | ✅ NumPy mask + regex parser ile 1170x hızlandırıldı |
| Ollama LLM çağrısı | ~10-15s/cağrı | %40-60 | GPU inference, model küçültme |

> **Not:** Rule evaluation ilk implementasyonda `iterrows()` + `eval()` ile ~140 saniye sürüyordu. NumPy boolean masking + regex-based condition parser ile **0.12 saniyeye** indirildi. Bu optimizasyon sayesinde rule evaluation artık darboğaz değil — en büyük darboğaz artık IsolationForest inference (~14s toplam).

### SLA Hedefleri (Production Önerileri)

| Metrik | Mevcut | Hedef | Nasıl Ulaşılır |
|--------|--------|-------|----------------|
| `/score` latency | <50ms (pre-computed cache) | <50ms | Mevcut cache yapısı korunmalı |
| `/explain` latency | ~30s | <5s | LLM caching, streaming response, daha küçük model |
| `/rag/query` latency | ~15s | <3s | Embedding cache, daha küçük model |
| `/rules/evaluate` latency | <50ms (pre-computed cache) | <50ms | Mevcut cache yapısı korunmalı |
| API uptime | - | %99.9 | Load balancer, health check, auto-restart |
| Eşzamanlı istek | 1 | 100+ | Uvicorn workers, async inference |

### Batch Pipeline Performansı (590K satır)

| Aşama | Süre | Satır/Saniye |
|-------|------|-------------|
| Data Loading | ~18s | ~32.800 |
| Feature Engineering | ~35s | ~16.900 |
| Supervized Model Eğitimi | ~86s | ~6.900 |
| Anomaly Detection (5 katman) | ~55s | ~10.700 |
| Context Adjustment | ~1s | ~590.000 |
| Rule Evaluation (vektörize) | ~0.12s | ~4.900.000 |
| **Toplam** | **~195s** | **~3.030** |

---

## Hata Toleransı ve Resilience

### LLM Çökmesi Senaryosu

Ollama servisi çökerse veya yanıt veremezse sistem aşağıdaki fallback mekanizmalarıyla çalışır:

| Bileşen | Fallback Stratejisi | Uygulama |
|---------|---------------------|----------|
| `_delegate_via_llm()` | Sequential fallback | LLM yanıt vermezse `["data_agent", "feature_agent", "anomaly_agent", "rule_agent"]` sırasıyla çalışır |
| `_call_llm()` (BaseAgent) | Hata mesajı döner | `"LLM error: <mesaj>"` — agent çalışmaya devam eder, LLM assessment olmadan |
| `/explain` endpoint | RAG olmadan açıklama | `anomaly_score < 0.3` ise "low risk" döner, RAG çağrısı atlanır |
| `/rag/query` endpoint | 500 hatası | RAG olmadan bu endpoint çalışamaz, HTTPException fırlatılır |
| MessageBus handler | ERROR mesajı | Agent hatasında `MessageType.ERROR` mesajı üretilir, orkestrasyon devam eder |

### Kod İçi Hata Yakalama

```python
# MessageBus: Handler hatası → ERROR mesajı
except Exception as e:
    error_msg = Message(
        sender=receiver_name,
        receiver=message.sender,
        msg_type=MessageType.ERROR,
        payload={"error": str(e)},
    )
    responses.append(error_msg)

# BaseAgent._call_llm(): Timeout ve connection hatası
except Exception as e:
    return f"LLM error: {str(e)}"

# Orchestrator._delegate_via_llm(): JSON parse hatası
except Exception as e:
    logger.warning(f"Orchestrator LLM delegation failed: {e}, using fallback")
    return {"parallel": [], "sequential": fallback_order}
```

### Kritik Hata Senaryoları

| Senaryo | Etki | Kurtarma |
|---------|------|----------|
| Ollama servis çöker | LLM assessment'ler kaybolur, pipeline çalışır ama Türkçe açıklama üretilmez | Ollama auto-restart, `/health` endpoint ile izleme |
| ChromaDB bozulur | `/rag/query` ve `/explain` çalışmaz | `reindex()` ile knowledge base yeniden oluşturulur |
| Parquet dosyası silinir | Pipeline veri yükleyemez | `DataLoader.load()` CSV'den yeniden üretir |
| R005 çok yavaş | `/rules/evaluate` timeout riski | R005 koşul optimizasyonu (vectorized eval) |
| Agent deadlock | Pipeline durur | MessageBus timeout mekanizması (önerilen geliştirme) |

### Önerilen Geliştirmeler (Production İçin)

1. **Circuit Breaker:** Ollama 3 kez üst üste hata verirse, LLM çağrılarını otomatik devre dışı bırak
2. **Retry Logic:** LLM timeout → 1 retry (exponential backoff)
3. **Health Check Monitoring:** `/health` endpoint'ini Prometheus ile izle
4. **Graceful Degradation:** LLM olmadan sadece skor üret, açıklama atla
5. **MessageBus Timeout:** Agent 120s içinde yanıt vermezse ERROR mesajı üret

---

## Güvenlik, Veri Gizliliği ve Maskeleme

### Veri Gizliliği

Bu platform finansal işlem verileri işlemektedir. Aşağıdaki gizlilik önlemleri uygulanmaktadır:

**PII (Kişisel Bilgi) Alanları:**

| Alan | Tür | Maskeleme Durumu |
|------|-----|-----------------|
| TransactionID | Sayaç | Maskeleme gereksiz |
| card1-card6 | Anonimleştirilmiş | Zaten hash'lenmiş |
| addr1-addr2 | Anonimleştirilmiş | Zaten kodlanmış |
| P_emaildomain | Email domain | Domain seviyesinde, kişi bilgisi yok |
| R_emaildomain | Email domain | Domain seviyesinde, kişi bilgisi yok |
| DeviceType | Cihaz tipi | Genel kategori |
| DeviceInfo | Cihaz bilgisi | Kısmen PII riski var |
| id_01-id_38 | Anonimleştirilmiş | IEEE-CIS tarafından zaten anonim |

IEEE-CIS veri seti kişisel bilgileri önceden anonimleştirmiştir. Gerçek isim, adres, telefon numarası veya TC kimlik numarası içermez.

### API Güvenliği (Önerilen)

Mevcut implementasyon geliştirme ortamı içindir. Production için aşağıdaki güvenlik önlemleri önerilir:

| Önlem | Açıklama | Öncelik |
|-------|----------|---------|
| **API Key Authentication** | Her istekte `X-API-Key` header'ı zorunlu | Yüksek |
| **Rate Limiting** | IP başına 100 istek/dakika | Yüksek |
| **HTTPS** | TLS 1.3 ile şifreli iletişim | Yüksek |
| **Input Validation** | Pydantic zaten var, ek sanitization eklenebilir | Orta |
| **CORS Policy** | Sadece güvenilen origin'lere izin | Orta |
| **Audit Logging** | Tüm API çağrularını logla (PII hariç) | Orta |
| **Data Retention** | Anomali skorları 90 gün sonra otomatik sil | Düşük |

### Veri Saklama Politikası

| Veri Türü | Saklama Süresi | Konum | Erişim |
|-----------|---------------|-------|--------|
| Ham CSV verisi | Süresiz (geliştirme) | `data/raw/` | Local filesystem |
| İşlenmiş Parquet | Süresiz (geliştirme) | `data/processed/` | Local filesystem |
| Anomali skorları | Süresiz (geliştirme) | `data/outputs/` | Local filesystem |
| ChromaDB indeksi | Süresiz (geliştirme) | `data/chroma_db/` | Local filesystem |
| API logları | 30 gün | stdout / loguru | Sadece admin |
| LLM prompt/yanıt | Kaydedilmiyor | - | - |

**Önemli:** LLM prompt'ları ve yanıtları kaydedilmemektedir. Transaction verileri LLM'e gönderilirken sadece sayısal özetler kullanılır, ham PII gönderilmez.

### Ollama Güvenliği

- Ollama varsayılan olarak `localhost:11434` üzerinde çalışır — dış erişime kapalıdır
- Production'da Ollama'nın sadece internal network'ten erişilebilir olması sağlanmalıdır
- Model dosyaları local filesystem'de saklanır, dışarıya gönderilmez
