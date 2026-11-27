# EEG02 — Eğitim Sonuçları Özeti

**Tarih:** 2026-11-27 · **Durum:** Faz 1–8 tamamlandı; tüm deneyler (D1, D2, D3) bitti.
**Kaynak:** `docs/results/` altındaki CSV/JSON dosyaları (`scripts/09_report.py` ile üretildi). Bu dosyadaki sayılar elle hesaplanmadı, bu dosyalardan aktarıldı.

## 1. Deney düzeni (kısa)

- **Veri:** Bonn (Z, O, N, F, S), 4096 örnek/segment, 0.5–85 Hz bant geçiren filtre.
- **Protokoller:** **P3** = Healthy (Z,O) / Interictal (N,F) / Ictal (S), 500 segment (ana deney). **P2** = Interictal (N,F) / Ictal (S), 300 segment (destekleyici).
- **Temsiller:** Connectogram, NVG, HVG, RP (m=3, τ=1 a priori, RR %10). Referans olarak ham sinyal genlik özellikleri (std, min, max) ile lojistik regresyon (**Genlik LR**) da aynı fold'larda değerlendirildi.
- **Model:** ResNet18 (ImageNet, tam fine-tune), AdamW 1e-4, cosine + warm-up, batch 32, ≤60 epoch, early stopping (iç val %15, macro-F1, sabır 10), ağırlıklı CE, augmentation yok.
- **Değerlendirme:** 3 tekrar × stratified 5-fold = yöntem başına 15 koşu. Toplam **120 eğitim** (4 temsil × 2 protokol × 15). Segment düzeyinde, kişiye bağımlı (subject-dependent) değerlendirme.
- **Sızıntı kontrolleri:** her koşuda train/val/test `seg_id` kesişiminin boş olduğu assert ile doğrulandı. Test fold'u hiçbir karar için kullanılmadı.
- **Donanım:** RTX 5060 Ti. 120 koşunun toplamı yaklaşık 8 dakika sürdü. NaN, çökme veya anormal sonuç görülmedi.

## 2. D1 — Sınıflandırma performansı (15 koşu, ortalama ± std)

### P3 (3 sınıf, ana deney)

| Temsil | Accuracy | Macro-F1 | Ictal Recall | Balanced Acc. | Cohen's κ |
|---|---|---|---|---|---|
| **Connectogram** | **0.946 ± 0.018** | **0.948 ± 0.018** | 0.933 ± 0.041 | **0.944 ± 0.020** | **0.915 ± 0.029** |
| NVG | 0.915 ± 0.026 | 0.905 ± 0.028 | 0.817 ± 0.086 | 0.898 ± 0.031 | 0.866 ± 0.041 |
| HVG | 0.929 ± 0.031 | 0.923 ± 0.031 | 0.850 ± 0.071 | 0.916 ± 0.033 | 0.888 ± 0.049 |
| RP | 0.926 ± 0.022 | 0.929 ± 0.024 | **0.950 ± 0.050** | 0.930 ± 0.023 | 0.884 ± 0.034 |
| Genlik LR (ref.) | 0.604 ± 0.046 | 0.648 ± 0.042 | 0.910 ± 0.076 | 0.655 ± 0.047 | 0.381 ± 0.074 |

### P2 (2 sınıf, destekleyici)

| Temsil | Accuracy | Macro-F1 | Ictal Recall | Balanced Acc. | Cohen's κ | ROC-AUC |
|---|---|---|---|---|---|---|
| Connectogram | 0.964 ± 0.025 | 0.959 ± 0.029 | 0.927 ± 0.068 | 0.955 ± 0.034 | 0.919 ± 0.058 | 0.993 ± 0.009 |
| NVG | 0.903 ± 0.051 | 0.885 ± 0.063 | 0.777 ± 0.131 | 0.872 ± 0.067 | 0.772 ± 0.123 | 0.950 ± 0.036 |
| HVG | 0.924 ± 0.032 | 0.911 ± 0.040 | 0.817 ± 0.103 | 0.898 ± 0.046 | 0.823 ± 0.079 | 0.970 ± 0.025 |
| **RP** | **0.971 ± 0.018** | **0.967 ± 0.021** | **0.953 ± 0.035** | **0.967 ± 0.021** | **0.935 ± 0.041** | **0.996 ± 0.005** |
| Genlik LR (ref.) | 0.943 ± 0.031 | 0.936 ± 0.036 | 0.910 ± 0.066 | 0.935 ± 0.039 | 0.872 ± 0.072 | — |

### OOF karışıklık matrisleri (3 tekrar birleşik)

P3, satır = gerçek, sütun = tahmin (Healthy / Interictal / Ictal):

| Temsil | Healthy | Interictal | Ictal |
|---|---|---|---|
| Connectogram | 567 / 30 / 3 | 26 / 572 / 2 | 6 / 14 / 280 |
| NVG | 567 / 25 / 8 | 25 / 560 / 15 | 14 / 41 / 245 |
| HVG | 574 / 22 / 4 | 29 / 564 / 7 | 10 / 35 / 255 |
| RP | 563 / 25 / 12 | 53 / 541 / 6 | 5 / 10 / 285 |

Görsel: `docs/figures/confusion_oof.{png,pdf}`.

**Özet:**
- **P3:** Macro-F1'de en yüksek ortalama Connectogram'da. Sıralama Connectogram > RP ≈ HVG > NVG. Ictal recall'da en yüksek RP (0.950), en düşük NVG (0.817).
- **P2:** RP ≳ Connectogram ≫ HVG > NVG.
- **Kısayol uyarısı:** P2'de basit genlik LR'si 0.936 F1'e ulaşıyor ve NVG ile HVG bu referansın altında kalıyor. N,F ile S büyük ölçüde genlikle ayrılabiliyor, bu yüzden P2 sonuçları bu referansla birlikte yorumlanmalı. P3'te genlik LR'si 0.648'de kalıyor; Z,O ile N,F'yi genlikle ayırmak zor.

## 3. İstatistiksel karşılaştırma (D1, Macro-F1)

### Birincil test: düzeltilmiş tekrarlı k-fold t-testi (Nadeau-Bengio), Holm (6 çift)

| Çift | P3 Δ | P3 p / p_Holm | P2 Δ | P2 p / p_Holm |
|---|---|---|---|---|
| Connectogram − NVG | +0.043 | 0.046 / 0.276 | +0.075 | 0.045 / 0.240 |
| Connectogram − HVG | +0.025 | 0.243 / 0.876 | +0.049 | 0.077 / 0.240 |
| Connectogram − RP | +0.019 | 0.173 / 0.863 | −0.008 | 0.460 / 0.921 |
| NVG − HVG | −0.018 | 0.371 / 0.876 | −0.026 | 0.511 / 0.921 |
| NVG − RP | −0.024 | 0.219 / 0.876 | −0.083 | 0.040 / 0.240 |
| HVG − RP | −0.006 | 0.782 / 0.876 | −0.057 | 0.059 / 0.240 |

➡ **Holm düzeltmesinden sonra hiçbir çift anlamlı değil.** Accuracy, Ictal Recall ve AUC için de durum aynı (en küçük p_Holm = 0.19).

### Destekleyici, daha liberal testler

- **Friedman (15 blok):** P3'te χ² = 18.04, p = 4.3e-4. Ortalama sıralar: Connectogram 1.53, HVG 2.47, RP 2.47, NVG 3.53. P2'de χ² = 27.54, p = 4.5e-6. Ortalama sıralar: RP 1.47, Connectogram 1.87, HVG 3.13, NVG 3.53.
- **Nemenyi (CD = 1.21) ve Holm post-hoc:** P3'te yalnız Connectogram > NVG anlamlı (p_Holm = 1e-4). P2'de {RP, Connectogram} > {HVG, NVG}, dört çift de anlamlı (p_Holm ≤ 0.022).
- **McNemar (OOF, her tekrar ayrı):** P3'te yalnız tekrar 0'da Connectogram > NVG anlamlı. P2'de Connectogram > NVG ve RP > NVG üç tekrarın üçünde de anlamlı. Connectogram ile RP hiçbir tekrarda ayrışmıyor.
- **Yorum:** Sıralamada tutarlı bir eğilim var. Ancak önceden belirlenen muhafazakâr testte farklar anlamlı değil. Friedman ve McNemar, fold'ların eğitim kümeleri örtüştüğü için liberal kalıyor.

Görsel: `docs/figures/cd_diagram.{png,pdf}`.

## 4. D2 — Hesaplama maliyeti

| Temsil | Dönüşüm (ms, medyan [IQR]) | Ham matris | Tepe RAM (MB) | PNG (KB) | Eğitim P3 (s/koşu) | Durma epoch'u (P3) | Uçtan uca CPU (ms) | Uçtan uca GPU (ms) |
|---|---|---|---|---|---|---|---|---|
| Connectogram | **0.60 [0.02]** | 256×63×3 | 3.8 | 23.9 | 5.0 ± 3.3 | 15.7 | **28.9** | **1.87** |
| NVG | 5.87 [2.14] | 4096×4096 | 4.0 | 6.1 | 5.4 ± 1.2 | 20.2 | 33.5 | 6.46 |
| HVG | 1.78 [0.06] | 4096×4096 | 1.5 | 3.8 | 5.7 ± 1.0 | 21.3 | 29.8 | 3.02 |
| RP | 99.94 [13.70] | 4094×4094 | 144.0 | 75.7 | 4.3 ± 0.8 | 16.1 | 131.1 | 101.9 |

- Dönüşüm süresi tek çekirdek CPU'da ölçüldü (10 ısınma + 100 ölçüm). CNN çıkarım süresi temsilden bağımsız, CPU'da yaklaşık 27–30 ms. Uçtan uca süredeki fark dönüşüm adımından geliyor.
- Connectogram en hızlı ve en küçük temsil. RP, Connectogram'dan yaklaşık 170 kat daha yavaş ve 38 kat daha fazla RAM kullanıyor.
- Eğitim süreleri küçük ve yöntemler arasında benzer (yaklaşık 5 s/koşu). Connectogram'daki büyük std, ilk koşunun CUDA ısınma süresini içermesinden kaynaklanıyor.

Görseller: `docs/figures/d2_cost_log`, `d2_transform`, `pareto_f1_time`.

## 5. D3 — Gürültüye dayanıklılık (yalnız test segmentlerine beyaz Gauss gürültüsü, 5 gerçekleşme, yeniden eğitim yok)

Sanity kontrolü: temiz koşuldaki tahminler D1 ile birebir aynı (120 koşuda 0 etiket farkı, max |Δolasılık| = 3e-8).

### Macro-F1

| Prot. | Temsil | Temiz | 30 dB | 20 dB | 10 dB | ΔF1 (10 dB) | AUC_F1 |
|---|---|---|---|---|---|---|---|
| P3 | Connectogram | 0.948 | 0.945 | 0.933 | 0.581 ± 0.072 | 0.367 | 0.881 |
| P3 | NVG | 0.905 | 0.905 | 0.885 | 0.593 ± 0.057 | 0.312 | 0.846 |
| P3 | HVG | 0.923 | 0.910 | 0.834 | 0.382 ± 0.058 | 0.541 | 0.799 |
| P3 | **RP** | 0.929 | 0.930 | 0.922 | **0.763 ± 0.053** | **0.167** | **0.899** |
| P2 | Connectogram | 0.959 | 0.958 | 0.949 | 0.878 ± 0.066 | 0.082 | 0.942 |
| P2 | NVG | 0.885 | 0.865 | 0.861 | 0.784 ± 0.083 | 0.101 | 0.853 |
| P2 | HVG | 0.911 | 0.899 | 0.873 | 0.758 ± 0.102 | 0.153 | 0.869 |
| P2 | **RP** | 0.967 | 0.967 | 0.964 | **0.901 ± 0.046** | **0.067** | **0.955** |

- **30 dB:** yöntemler pratikte etkilenmiyor. **20 dB:** yalnız HVG belirgin düşüyor (P3'te ΔF1 ≈ 0.09).
- **10 dB, P3:** RP en dayanıklı temsil. ΔF1'de diğer üç yöntemden anlamlı ölçüde az bozuluyor (p_Holm ≤ 0.022). HVG ise diğer üçünden anlamlı ölçüde fazla bozuluyor. Connectogram ile NVG arasındaki fark anlamlı değil.
- **P2:** 20 dB'de {Connectogram, RP} > {NVG, HVG} anlamlı. 10 dB'de varyans büyük olduğu için anlamlı çift yok.
- **Beklenmedik bulgu:** P3'te 10 dB'de hatalar sistematik olarak **Healthy** sınıfına kayıyor. Örneğin HVG'de Interictal segmentlerin %97'si Healthy olarak tahmin ediliyor. P2'de ise gürültü tahminleri Ictal yönüne itiyor, yani recall artarken özgüllük düşüyor. Bu durum bir dağılım kayması olarak tartışılmalı; nedeni test edilmedi.

Görseller: `docs/figures/d3_snr_f1`, `d3_noise_grid`.

## 6. Genel değerlendirme

| Boyut | Öne çıkan |
|---|---|
| Temiz performans, P3 | Connectogram (F1 0.948). Farklar muhafazakâr testte anlamlı değil. |
| Temiz performans, P2 | RP (F1 0.967) ≈ Connectogram (0.959) |
| Ictal duyarlılığı | RP (P3 0.950, P2 0.953) |
| Hesaplama maliyeti | Connectogram (0.6 ms dönüşüm, en düşük uçtan uca süre) |
| Gürültü dayanıklılığı | RP (10 dB'de en küçük kayıp) |
| En zayıf | NVG (temiz) ve HVG (gürültülü) |

Ana mesaj: Connectogram, düşük maliyetle en yüksek veya ona yakın doğruluğu veriyor. RP ise gürültüye en dayanıklı temsil, ancak yaklaşık 170 kat daha pahalı. Görünürlük grafikleri (NVG, HVG) her iki açıdan da geride kalıyor.

## 7. Sınırlılıklar ve notlar

- Bonn'da hasta kimliği olmadığı için değerlendirme segment düzeyinde ve kişiye bağımlıdır.
- Veri seti küçük (eğitim fold'unda yaklaşık 340 görüntü). Std değerleri ve fold'lar arası varyans görece büyük.
- Önceki bildirideki %91 sonucu (ResNet50, 3 sınıf) farklı bir protokolle elde edildi. Bu sonuçlarla doğrudan karşılaştırılamaz.
- Hiçbir parametre test verisine bakılarak ayarlanmadı. Anlamsız çıkan farklar da olduğu gibi raporlandı.

## 8. Dosya referansları

- Koşu başına metrikler: `docs/results/d1_metrics.csv`. Özet: `d1_summary.csv`. OOF karışıklık: `d1_confusion_oof.csv`.
- İstatistik: `docs/results/stats_*.csv`, `stats_summary.json`.
- Maliyet: `docs/results/d2_transform.csv`, `d2_train_infer.csv`.
- Gürültü: `docs/results/d3_noise*.csv`, `d3_sanity.json`.
- Makale tabloları: `docs/results/tables/table3–8, tableS1`.
- Checkpoint ve loglar: `/mnt/data/datasets/eeg02/runs/{P3,P2}/{method}/rep{r}_fold{k}/`.
