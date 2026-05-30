# Anomali Tespiti Yönerge Dokümanı

## 1. Çok Katmanlı Tespit Mimarisi

Sistemimiz beş anomali tespit katmanı kullanır, her biri farklı bir perspektif sunar:

### 1.1 Kolon Anomali Tespiti
En yüksek varyansa sahip 30 numeric kolon üzerinde Isolation Forest kullanılarak tekil kolonlardaki sıradışı değerler tespit edilir. Ağırlık: %10.

### 1.2 Çok Değişkenli Anomali Tespiti
26 mühendislik feature'ı (zamansal, entity, ilişkisel, bağlam) 200 estimatörlü Isolation Forest ile birleştirilir. Bu katman çok boyutlu sahtekarlık pattern'lerini yakalar. Ağırlık: %15.

### 1.3 Entity Anomali Tespiti
Genişleyen pencere (expanding window) istatistikleri kullanılarak kullanıcı düzeyinde davranış sapmaları değerlendirilir. Temel sinyaller:
- Kullanıcı geçmişine göre işlem tutarının Z-score'u
- Kullanıcı ortalamasına göre tutar oranı
- Kullanıcı işlem sayısı (ters — az işlem = yüksek risk)
- Kullanılan cihaz tipi sayısı

Ağırlık: %10.

### 1.4 Zamansal Anomali Tespiti
Zaman bazlı pattern'leri analiz eder:
- Gece saati işlem flag'i (22:00-05:00)
- Hafta sonu işlem flag'i
- Velocity (son işlemden bu yana geçen süre)
- Kullanıcının tipik işlem saatlerinden sapma

Ağırlık: %10.

### 1.5 Gözetimli Anomali Tespiti (SupervizedDetector)
XGBoost classifier ile time-based split (80/20) üzerinde eğitilmiş gözetimli model. 443 feature (orijinal 434 + 36 engineered + freq encoding + log transform) kullanılır. Preprocessing: >%95 null düşürme, median imputation, frequency encoding, log1p(TransactionAmt). Sonuç: predict_proba()[:,1] ile fraud olasılığı. Test AP=0.556, AUC-ROC=0.919. Ağırlık: %55.

## 2. Feature Engineering Yaklaşımı

### 2.1 Zamansal Feature'lar
- İşlem saati, haftanın günü, is_weekend, is_night, is_business_hours
- Son işlemden bu yana geçen süre (kullanıcı bazlı, diff ile)
- Önceki işlem sayısı (cumulative count ile — veri sızıntısı yok)

### 2.2 Entity Feature'lar (Genişleyen Pencere)
Tüm entity istatistikleri veri sızıntısını önlemek için shift(1) ile genişleyen pencere kullanır:
- İşlem tutarının genişleyen mean, std, median'ı
- Önceki işlem sayısının genişleyen count'u
- Kullanıcının genişleyen istatistiklerine göre tutar Z-score'u
- Kullanıcının genişleyen ortalamasına göre tutar oranı
- Varyasyon katsayısı (tutar tutarlılık ölçüsü)

### 2.3 İlişkisel Feature'lar
- Kart-adres frekans encoding
- Kart başına benzersiz adres sayısı
- Purchaser ve receiver arasında email domain eşleşmesi
- Ülke-kart frekans encoding
- C kolonları (sayma), D kolonları (zaman delta), M kolonları (eşleşme) aggregasyonları

### 2.4 Bağlam Feature'lar
- Güvenilir kullanıcı flag'i (expanding count > 50)
- Yüksek hacimli kullanıcı flag'i (expanding count > 100)
- Coğrafi risk skoru (ülke frekansının tersi)
- Yabancı işlem flag'i
- Ürün nadirlik skoru
- Bileşik flag'ler (gece + yüksek tutar, hafta sonu + yüksek tutar)

## 3. Skor Agregasyonu

Katman skorları MinMax normalizasyonu ile [0,1] aralığına normalize edilir, ardından ağırlıklı toplama ile birleştirilir:
- Kolon: 0.10
- Çok değişkenli: 0.15
- Entity: 0.10
- Zamansal: 0.10
- Gözetimli: 0.55

## 4. Veri Sızıntısı Önleme Notları

- Entity feature'lar shift(1) ile genişleyen pencere kullanır — sadece geçmiş verisi kullanılır
- Feature set içinde sahtekarlık oranı veya etiket tabanlı feature bulunmaz
- Frekans encoding'ler tam veri setinden hesaplanmıştır (prototip için kabul edilebilir, production'da train-only frekans haritaları kullanılmalıdır)
- Zaman bazlı feature'lar TransactionDT'den türetilmiştir (göreceli, mutlak değil)
