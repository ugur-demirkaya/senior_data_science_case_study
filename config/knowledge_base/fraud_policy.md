# Sahtekarlık Tespiti Politika Dokümanı

## 1. Genel Sahtekarlık Tespiti İlkeleri

Sahtekarlık tespit sistemimiz beş katmanlı bir mimari üzerine çalışmaktadır:
- **İstatistiksel Anomali Tespiti**: Isolation Forest ve Z-score yöntemleri kullanılarak normal dağılımdan önemli ölçüde sapma gösteren işlemleri tespit eder (Column, Multivariate, Entity, Temporal katmanları).
- **Gözetimli Anomali Tespiti**: XGBoost classifier ile eğitilmiş gözetimli model (SupervizedDetector). Test AP=0.556, AUC-ROC=0.919. En yüksek ağırlık (%55) ile karar verici katmandır.
- **Bağlam Farkındalı Ayarlama (Context-Aware)**: İş bağlamına göre anomali skorlarını ayarlar (iş saatleri, hafta sonu, güvenilir kullanıcılar, hızlı ardışık işlem).
- **Kural Motoru (Rule Engine)**: Öncelik tabanlı çakışma çözümü ile yapılandırılabilir iş kuralları uygular.

## 2. Yüksek Riskli İşlem Pattern'leri

### 2.1 Velocity (Hız) Saldırıları
Aynı karttan kısa sürede (2 dakikanın altında) yapılan birden fazla işlem, kart testi veya velocity attack göstergesidir. Dolandırıcılar büyük harcamalar yapmadan önce çalınan kart bilgilerini küçük tutarlarla test ederler.

### 2.2 Ülkeler Arası Sahtekarlık
Kısa zaman diliminde (1 saatin altında) farklı ülkelerden yapılan işlemler fiziksel olarak imkansızdır ve çalınmış kimlik bilgilerinin farklı lokasyondan kullanıldığını gösterir.

### 2.3 Gece Saatlerinde Yüksek Tutarlı İşlemler
Yerel saatle 22:00-05:00 arasında, özellikle yabancı ülkelerden yapılan 5000 USD üzeri işlemlerin sahtekarlık olasılığı belirgin şekilde yüksektir. Meşru yüksek tutarlı işlemler nadiren bu saatlerde gerçekleşir.

### 2.4 Hesap Ele Geçirme Göstergeleri
- Aynı hesaptan birden fazla cihaz tipi kullanılması
- E-posta domain değişikliği ile birlikte hızlı işlemler
- Kargo adresi değişikliği ile birlikte yüksek tutarlı satın alımlar
- Yeni hesaplarda alışılmadık derecede yüksek tutarlı ilk işlemler

### 2.5 Kart Testi Pattern'leri
Hızlı arka arkaya küçük tutarlı (10 USD altı) işlemler tipik olarak kart testi girişimleridir. Dolandırıcılar büyük sahtekarlık işlemleri yapmadan önce kart geçerliliğini doğrular.

## 3. Bağlam Ayarlama Kuralları

### 3.1 İş Saatleri Bağlamı
İş saatleri (09:00-18:00) dışındaki işlemlere +0.10 risk boost uygulanır. Gece saatleri (22:00-05:00) işlemlerine +0.15 boost uygulanır.

### 3.2 Güvenilir Entity Ayarlaması
50'den fazla geçmiş işlemi ve düşük sahtekarlık oranına sahip kullanıcılara -0.15 skor indirimi uygulanır. Bu, doğal olarak değişken harcama pattern'lerine sahip düzenli müşterilerde yanlış pozitifleri azaltır.

### 3.3 Velocity Bağlamı
Önceki işlemden 5 dakika içinde yapılan işlemlere +0.20 boost uygulanır. 1 dakika içinde yapılan işlemlere +0.30 boost uygulanır.

### 3.4 Tutar Sapma Bağlamı
Kullanıcı ortalamasının 5 katını aşan işlemlere +0.15 boost uygulanır. 10 katını aşan işlemlere +0.25 boost uygulanır.

## 4. Anomali Skoru Eşikleri

| Skor Aralığı | Risk Seviyesi | Aksiyon |
|---------------|--------------|---------|
| 0.00 - 0.35 | Düşük | İşleme izin ver |
| 0.35 - 0.60 | Orta | Ek doğrulama iste (SMS, 2FA) |
| 0.60 - 1.00 | Yüksek | Manuel incelemeye al / İşlemi reddet |

Not: Eşik değerleri F1-optimal (0.71) ve cost-optimal (0.50) analizlerine dayanmaktadır. Dengesiz veri (%3.5 fraud) nedeniyle AP (AUC-PR) temel metrik olarak kullanılmıştır.

## 5. Kural Öncelik Sistemi

Kurallar önceliklerine göre kategorize edilir:
- **Öncelik 1 (Kritik)**: Velocity saldırıları, ülkeler arası işlemler, yüksek tutarlı yabancı gece işlemleri
- **Öncelik 2 (Yüksek)**: Yeni cihaz pattern'leri, email uyuşmazlıkları, kart-adres uyuşmazlıkları, nakit çekme pattern'leri
- **Öncelik 3 (Orta)**: İlk işlem pattern'leri, tekrarlanan küçük tutarlar

Birden fazla kural tetiklendiğinde sistem max_boost çakışma çözümünü kullanır — tüm boost'lar toplanmak yerine tetiklenen kuralların en yüksek risk boost'u uygulanır.
