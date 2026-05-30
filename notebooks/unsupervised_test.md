Algoritma Bazlı Değerlendirme
1. COPOD → Column: +%19 ama değmez
Zaten notebook 10'da test ettik. Aggregate'a etkisi +0.002 AP.
2. Elliptic Envelope → Multivariate: +%23 ama tehlikeli
- Full dataset'te AP=0.065, subsample'da 0.072 — veri arttıkça KÖTÜLEŞİYOR
- Neden? 20K fraud MCD'yi contaminating ediyor, robust covariance bozuluyor
- 590K×50 matriste 25s — IF'in 1.2s'ine göre 20x yavaş
- Gaussian varsayımı fraud için yanlış — fraud adversarial, rastgele sapma değil
3. DBSCAN → Entity: -39% DAHA KÖTÜ
- 50K subsample'da sadece 4 küme buldu — entity feature'lar çok az (7 kolon)
- DBSCAN eps=2.0 ile neredeyse her şey aynı kümede
- HDBSCAN 67 küme buldu ama predict() metodu yok — yeni noktalar için skor üretilemiyor
- Künye: DBSCAN kümeleme yapar, anomaly score üretmez. Ikisi farklı problem.
4. S-H-ESD → Temporal: AP +%129 AMA yapısal olarak yanlış yaklaşım
- Saatlik aggregate'te AP=0.096 (IF'ten 2.3x iyi)
- AMA: Her saatte ~135 işlem var → aynı skoru 135 kişiye atıyor
- Outlier saatlerde fraud oranı %20.5 (genel %3.5) — saatlik sinyal VAR
- Ama sadece toplam fraud'un %9.5'i yakalanıyor — saat değil, işlem seviyesinde anomali lazım
- Künye: S-H-ESD time series anomaly içindir, transaction-level anomaly değil