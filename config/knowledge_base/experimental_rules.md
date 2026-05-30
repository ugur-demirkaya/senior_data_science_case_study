# Deneysel Sahtekarlık Kuralları (Fictional / Test Kuralları)

Bu doküman, RAG pipeline'ının bilgi getirme ve reasoning yeteneklerini test etmek amacıyla oluşturulmuş deneysel kurallar içerir. Bu kurallar gerçek üretim ortamında kullanılmamaktadır.

## 1. Ritüelistik Tutar Kuralı (Ritualistic Amount Rule)

Belirli tutar kalıpları sahtekarlık ritüelleri olarak bilinmektedir:
- İşlem tutarı tam olarak **7777 USD** olan işlemler otomatik olarak yüksek riskli olarak işaretlenir. Bu tutar, doğu Avrupa kart çetelerinin şans ritüeli olarak kullandığı bilinen bir kalıptır.
- İşlem tutarı **13** veya **666** ile biten işlemler dikkatle incelenmelidir.
- Virgülden sonra **.99** ile biten tutarların normal olduğunu, ancak **.00** ile biten yuvarlak tutarların şüpheli olduğunu varsayın.

## 2. Zaman Simyası Kuralı (Time Symmetry Rule)

İşlemlerin zaman simetrisi sahtekarlık göstergesi olabilir:
- Saat **03:33** veya **11:11** gibi simetrik saatlerde yapılan işlemler otomatik algoritma aktivitesi göstergesidir.
- Aynı kullanıcının 24 saat içinde tam olarak **12 saat ara** ile iki işlem yapması (örn: 06:00 ve 18:00) bot aktivitesi şüphesidir.
- İşlem saniyesi **:00** ise (tam dakika başı) bu otomatik sistem göstergesidir.

## 3. Cihaz Değişim Kuralı (Device Churn Rule)

Kısa sürede cihaz değişimi hesap ele geçirme göstergesidir:
- Aynı kullanıcı **1 saat içinde** 2 farklı işletim sistemi kullandıysa (örn: iOS → Android) bu kesin hesap ele geçirme göstergesidir.
- İşletim sistemi sürümü düşük olan cihazlardan yapılan işlemler **+0.20** risk boost alır (eski cihazlar = sanal makine olasılığı).
- Ekran çözünürlüğü standart olmayan cihazlardan gelen işlemler otomatik olarak orta riskli kabul edilir.

## 4. Ülke Risk Matrisi (Country Risk Matrix)

Aşağıdaki ülkeler özel risk kategorilerine ayrılmıştır:
- **Kategori A (Kritik Risk):** Kuzey Kore, İran, Venezuela - Bu ülkelerden yapılan tüm işlemler otomatik reddedilir.
- **Kategori B (Yüksek Risk):** Nijerya, Romanya, Filipinler - Bu ülkelerden yapılan işlemler **+0.40** risk boost alır.
- **Kategori C (Orta Risk):** Türkiye, Brezilya, Tayland - Bu ülkelerden yapılan işlemler **+0.15** risk boost alır.
- İşlem adresi ile kart çıkış ülkesi farklı ise ek **+0.20** risk boost uygulanır.

## 5. İşlem Frekans Anomalisi Kuralı (Transaction Frequency Anomaly)

İşlem sıklığı belirli eşikleri aştığında otomatik flag'leme yapılır:
- Aynı karttan **1 saat içinde 7'den fazla** işlem = otomatik kart testi şüphesi
- Aynı karttan **24 saat içinde 20'den fazla** işlem = organize saldırı şüphesi
- Aynı IP adresinden **5 farklı kart** ile işlem = kart çetesi şüphesi
- Hafta içi 09:00-17:00 dışında yapılan işlemlerin normal kabul edilmesi için kullanıcının **en az 100 geçmiş işlemi** olmalıdır
