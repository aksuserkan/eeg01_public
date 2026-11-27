# EEG02 — İlerleme Raporu (Faz 1–8)

**Tarih:** 2026-11-27 · **Depo:** `/home/serkan/git/eeg02` (`main`) · **Dökümanlar:** `docs/` (bu dosya: `docs/reports/progress_report.md`; `results/`, `figures/` ve `reports/` yolları `docs/`a göredir) · **Büyük veri:** `/mnt/data/datasets/eeg02` (`bonn/`, `splits/`, `cache/`, `runs/`, `logs/`)
**Makale:** *A Comparative Evaluation of Graph-Based EEG Representations for Epileptic Seizure Classification*

## 1. Yönetici özeti

- 8 fazın hepsi tamamlandı. Faz dosyalarındaki zorunlu görev kutularının hepsi işaretli; yalnızca onay verilmeyen iki opsiyonel ablasyon çalıştırılmadı.
- 4 temsil (Connectogram, NVG, HVG, RP) aynı protokolle karşılaştırıldı: ResNet18, 3 tekrar × 5 fold, P3 ve P2. Toplam **120 eğitim** yapıldı, 120 × 16 gürültü koşulunda değerlendirildi.
- **Ana bulgu (D1):** P3'te sıralama Connectogram (F1 0.948) > RP (0.929) ≈ HVG (0.923) > NVG (0.905). P2'de RP (0.967) ≈ Connectogram (0.959) > HVG (0.911) > NVG (0.885). Önceden birincil test olarak belirlenen **düzeltilmiş t-testinde Holm sonrası hiçbir fark anlamlı değil**. Daha liberal testler (Friedman/Nemenyi, McNemar) sıralamayı tutarlı biçimde destekliyor.
- **Maliyet (D2):** Bir segmentin dönüşüm süresi Connectogram 0.60 ms, HVG 1.78 ms, NVG 5.87 ms, RP 99.9 ms. Connectogram RP'den yaklaşık 170× hızlı.
- **Gürültü (D3):** 10 dB'de P3'te en dayanıklı yöntem RP (F1 0.763), en kırılgan yöntem HVG (0.382). RP'nin daha az, HVG'nin daha çok bozulması istatistiksel olarak anlamlı.
- Makale IEEEtran journal formatında: 13 sayfa ve 2 sayfa ek materyal. Tekrar üretilebilirlik kontrol listesi 5/5 geçti, metindeki 109 sayı kontrolünün hepsi geçti. `pytest tests` → **55/55 geçti** (bugün yeniden çalıştırıldı).
- Gönderimden önce **5 açık madde** kullanıcı girdisi bekliyor (§9).

## 2. Faz durum tablosu

| Faz | İş | Durum | Ana çıktı |
|---|---|---|---|
| 1 | Ortam, veri, QC, bölmeler | ✔ | `bonn/meta.csv`, `bonn/qc/`, `splits/{P3,P2}/` (30 dosya, gruplu) |
| 2 | Dört temsil + testler | ✔ (opsiyonel çok ölçekli RGB ablasyonu yapılmadı) | `src/eeg02/reps/`, `figures/rep_examples` |
| 3 | Temiz önbellek + D2 dönüşüm | ✔ | `cache/*/clean/` (2000 PNG), `results/d2_transform.csv` |
| 4 | D1 eğitim (120) + D2 eğitim/inference | ✔ | `runs/`, `results/d1_*.csv`, `d2_train_infer.csv` |
| 5 | D3 gürültü | ✔ (opsiyonel eğitim-zamanı gürültü ablasyonu yapılmadı) | `cache/*/snr*_s*/`, `results/d3_*.csv` |
| 6 | İstatistik, tablolar, figürler | ✔ | `results/stats_*.csv`, `results/tables/`, `figures/` |
| 7 | Makale taslağı | ✔ | `reports/paper/` (LaTeX) |
| 8 | İç gözden geçirme, IEEE formatı | ✔ | `main.pdf`, `supplementary.pdf`, `supplementary_package.zip` |

## 3. Veri ve protokol (Faz 1–2)

**Veri.** Bonn Z/O/N/F/S zip'leri resmi sayfadan indirildi ve SHA-256 değerleri `bonn/sha256.txt` dosyasına yazıldı. Her sette 100, toplam 500 segment var. Segmentlerin tamamı 4097 örnek uzunluğunda ve yükleyici bunları 4096'ya kırpıyor. Ön işleme: 4. derece sıfır-fazlı Butterworth, 0.5–85 Hz (`sosfiltfilt`).

**QC / yakın-duplikat (L9).** Birebir aynı dosya yok. Normalize çapraz-korelasyonu ≥0.98 olan 6 çift bulundu; hepsi küme içinde, F ve S'de. Bunlar 5 bağlı grup oluşturuyor ve 11 segmenti etkiliyor. Kullanıcı kararıyla bölmeler `StratifiedGroupKFold` (`--groups qc`) ile üretildi; bu durum makalede belirtildi. Örnek fold (rep0 fold0) için train/val/test: P3 343/57/100, P2 205/35/60.

**Temsiller** (`transform(x[4096]) → uint8[224,224,3]`):

| Yöntem | Ham çıktı | Not |
|---|---|---|
| Connectogram | 256×63×3 | Bildiri parametreleri; vektörize, ~5 ms → bench'te 0.6 ms |
| NVG / HVG | 4096×4096 (seyrek) | `ts2vg`, yönsüz, ağırlıksız; alan havuzlama |
| RP | 4094×4094 ikili | m=3, **τ=1 a priori** (AMI kullanılmadı → fold-bağımsız), RR %10 |

Belgelenmiş kararlar:
- NVG/HVG/RP'de havuzlanmış yoğunluk, örnek başına maksimuma bölünüyor. Protokol bu konuda bir şey söylemiyordu; karar Faz 2 raporunda bildirildi.
- Connectogram çıktısı yazarların `gGram` koduyla birebir aynı değil: ortalama fark tam ölçeğin %0.60'ı. Nedeni orijinal koddaki NumPy *view* aliasing hatası. Kopya kullanan doğru sürüm benimsendi ([redacted: internal project] D5 kararıyla aynı).

## 4. D1 — Performans (Faz 4, 6)

Her değer 15 koşunun ortalaması ± std'sidir. Eğitimlerin toplamı yaklaşık 8 dk sürdü (RTX 5060 Ti); en uzun koşu 29 epoch. Koşuların hiçbirinde NaN, çökme veya anormal %100 görülmedi.

**P3 (Healthy / Interictal / Ictal, 500 segment)**

| Yöntem | Accuracy | Macro-F1 | Ictal Recall | κ |
|---|---|---|---|---|
| Connectogram | 0.946 ± 0.018 | **0.948 ± 0.018** | 0.933 ± 0.041 | 0.915 |
| HVG | 0.929 ± 0.031 | 0.924 ± 0.032 | 0.850 ± 0.071 | 0.888 |
| NVG | 0.915 ± 0.026 | 0.905 ± 0.029 | 0.817 ± 0.086 | 0.866 |
| RP | 0.926 ± 0.022 | 0.929 ± 0.024 | **0.950 ± 0.050** | 0.885 |
| Genlik LR (ref.) | 0.604 | 0.648 | 0.910 | 0.381 |

**P2 (Interictal / Ictal, 300 segment)**

| Yöntem | Accuracy | Macro-F1 | Ictal Recall | ROC-AUC |
|---|---|---|---|---|
| Connectogram | 0.964 ± 0.025 | 0.959 ± 0.029 | 0.927 | 0.993 |
| HVG | 0.924 ± 0.032 | 0.911 ± 0.040 | 0.817 | 0.970 |
| NVG | 0.903 ± 0.051 | 0.885 ± 0.063 | 0.777 | 0.950 |
| RP | **0.971 ± 0.018** | **0.968 ± 0.021** | **0.953** | **0.996** |
| Genlik LR (ref.) | 0.943 | 0.936 | 0.910 | — |

**İstatistik:**
- **Birincil test:** Nadeau-Bengio düzeltilmiş t-testi, Macro-F1, 6 çift, Holm. **Anlamlı çift yok.** Düzeltme öncesi p<0.05 olanlar: P3 ve P2'de Connectogram>NVG, P2'de RP>NVG. Accuracy, Ictal Recall ve AUC için de anlamlı çift yok (en küçük p_Holm = 0.19).
- **Friedman:** P3 p = 4.3e-4, P2 p = 4.5e-6. Nemenyi CD = 1.21. P3'te yalnız Connectogram > NVG anlamlı. P2'de {RP, Connectogram} > {HVG, NVG}.
- **McNemar (OOF, tekrar başına):** P2'de Connectogram>NVG ve RP>NVG 3/3 tekrarda anlamlı. Connectogram ile RP hiçbir tekrarda ayrışmıyor.
- **Yorum:** Sıralama eğilimi tutarlı, ancak muhafazakâr testte anlamlı değil. Friedman ve McNemar, örtüşen eğitim kümeleri nedeniyle liberaldir. Makalede bu ayrım açıkça yazıldı.

**Kısayol uyarısı (L10b):** Yalnızca std/min/max kullanan genlik lojistik regresyonu P2'de F1 0.936'ya ulaşıyor ve NVG/HVG'yi geçiyor. P2 sonuçları bu referansla birlikte yorumlanmalı. P3'te aynı referans 0.648'de kalıyor.

## 5. D2 — Hesaplama maliyeti (Faz 3, 4)

Ölçüm koşulları: tek çekirdek CPU, 10 ısınma + 100 ölçüm, medyan değerler.

| Yöntem | Dönüşüm (ms) | Tepe RAM | PNG ort. | Uçtan uca CPU (ms) | Uçtan uca GPU (ms) |
|---|---|---|---|---|---|
| Connectogram | **0.60** | 3.8 MB | 23.9 KB | **28.9** | **1.87** |
| HVG | 1.78 | 1.5 MB* | 3.8 KB | 29.8 | 3.02 |
| NVG | 5.87 | 4.0 MB* | 6.1 KB | 33.5 | 6.46 |
| RP | 99.9 | 144 MB | 75.7 KB | 131.1 | 101.9 |

- CNN inference temsilden bağımsız: GPU'da ~1.1 ms, CPU'da ~28 ms. Uçtan uca farkı dönüşüm süresi belirliyor.
- Eğitim süresi P3'te koşu başına yaklaşık 4–6 s.
- \* `tracemalloc`, ts2vg'nin C tarafındaki tahsisleri görmüyor. Bu ölçüm sınırı makalede dipnotla belirtildi.
- ts2vg (C/Cython) ile saf NumPy NVG arasındaki hız farkı ≈12.7×; kenar kümeleri birebir aynı. Süreler makalede "optimize kütüphane uygulaması" olarak etiketlendi.
- Teorik karmaşıklık kodla teyit edildi: HVG O(N), NVG O(N log N) ortalama, RP O(K²·m), Connectogram ≈ O(N). todo.md'deki "O(N·w·|jump|)" ifadesi gevşekti; düzeltilmiş hâli rapora yazıldı.

## 6. D3 — Gürültü dayanıklılığı (Faz 5, 6)

Beyaz Gaussian gürültü ham sinyale, örnek başına SNR ile ve yalnızca test segmentlerine eklendi; 5 gerçekleşme kullanıldı. Modeller yeniden eğitilmedi. Sanity kontrolü: temiz tahminler Faz 4 ile birebir aynı (0 etiket farkı, max |Δp| = 3e-8).

**Macro-F1, P3**

| Yöntem | Temiz | 30 dB | 20 dB | 10 dB | ΔF1 (10 dB) |
|---|---|---|---|---|---|
| Connectogram | 0.948 | 0.945 | 0.933 | 0.581 | 0.367 |
| NVG | 0.905 | 0.905 | 0.885 | 0.593 | 0.312 |
| HVG | 0.923 | 0.910 | 0.834 | 0.382 | 0.541 |
| RP | 0.929 | 0.930 | 0.922 | **0.763** | **0.167** |

**Macro-F1, P2, 10 dB:** RP 0.901, Connectogram 0.878, NVG 0.784, HVG 0.758. Bu SNR'de çiftler arasında anlamlı fark yok.

**İstatistik:**
- P3, 10 dB: Connectogram–NVG dışındaki 5 çift anlamlı.
- ΔF1'de RP, diğer üç yöntemden anlamlı ölçüde az bozuluyor (p_Holm < 0.023).
- ΔF1'de HVG, diğer üç yöntemden anlamlı ölçüde çok bozuluyor (p_Holm < 0.026).

**Beklenmedik bulgular:**
- **P3, 10 dB:** Hatalar sistematik olarak Healthy sınıfına kayıyor. Örneğin HVG'de Interictal→Healthy oranı 0.97. Olası açıklama: gürültünün yüksek frekans içeriği, segmentleri yüzey EEG kayıtlarına (Z/O) benzetiyor olabilir. Bu açıklama makalede hipotez olarak yazıldı ve test edilmedi.
- **P2, 10 dB:** Ictal Recall artıyor. F1'deki düşüş özgüllük kaybından geliyor.

## 7. Makale (Faz 7–8)

- **Konum:** `reports/paper/` → `main.tex` (IEEEtran journal), `sections/00–08`, `refs.bib` (37 künye), `numbers.md`, `main.pdf` (13 sayfa), `supplementary.pdf`.
- Tablolar `results/tables/*.tex` dosyalarından `\input` ile doğrudan alınıyor. Elle yazılan tablolar yalnızca parametre ve hiperparametre tablolarıdır.
- **Sayı denetimi** (`scripts/12_check_numbers.py`, 109 kontrol): 4 Holm sınırı yuvarlama hatası, P2'de "RP her metrikte en iyi" ifadesindeki ictal precision istisnası ve "40×" yerine 37.7× düzeltildi.
- **Künyeler:** 35 künye tam doğrulandı; Holm 1979 ve Hatami 2018 Faz 8'de doğrulandı. Zhu 2014 ve Wang 2017 özetleri düzeltildi. Brookshire 2024 rakamları tam metinden teyit edildi.
- **Önceki bildiri:** Doğru sayı **%91** (ResNet50, 3 sınıf). CLAUDE.md'deki %98.67 notu yanlıştı ve düzeltildi. Bildirinin protokol farkları metinde açıkça yazıldı: bölmeden önce çevrimdışı çoğaltma, geometrik augmentation ve tek bölme. Bu nedenle sonuç doğrudan karşılaştırılmıyor.
- **Ek paket:** `reports/supplementary_package.zip` (73 dosya). İçerik: sonuç CSV'leri, fold dosyaları, config, run manifesti, denetim çıktıları, env/hardware.
- Faz 7 sürümünün yedeği: `reports/paper_phase7_backup/`.

## 8. Tekrar üretilebilirlik ve sızıntı denetimi

`scripts/11_repro_check.py` çıktısı `reports/repro/checklist.json` dosyasındadır. Beş kontrolün hepsi geçti:

| Kontrol | Sonuç |
|---|---|
| C1 Fold, tohum, config ve commit arşivi | ✔ |
| C2 Test fold'u hiçbir kararda kullanılmadı (120/120 best_epoch = ilk val argmax) | ✔ |
| C3 Segment türevleri tek fold'da (30 split, 64 önbellek dizini) | ✔ |
| C4 Gürültü yalnız test segmentlerinde (1920 koşul) | ✔ |
| C5 Yöntemler arasında aynı fold, tohum ve ayar bütçesi | ✔ |

Notlar:
- 102 koşu `dirty=True` olarak işaretli. Nedeni, eğitim sırasında izlenmeyen eval scriptleriydi. Eğitimle ilgili dosyaların `f639bee` ile HEAD arasında değişmediği git ile doğrulandı.
- `train.py` sınıf sayısını hesaplarken test etiketlerini de kullanıyor. Bu yalnız yapısal bir değer ve eğitim etiketlerinden çıkan değerle aynı; sonuca etkisi yok. İstenirse kozmetik olarak düzeltilebilir.

## 9. Açık maddeler (kullanıcı girdisi gerekli)

Metinde bu maddeler kırmızı `[CHECK]` ile işaretlidir.

1. **Yazar sırası ve kurumlar.** ICADA el yazmasından alındı; onay gerekli.
2. **Kod deposu URL/DOI.** Data Availability ve Ek S2'de kullanılacak. Depo henüz push edilmedi.
3. **Andrzejak 2001'de N ve F setlerinin elektrot konumları.** İkincil kaynaklar çelişkili; birincil kaynağın Sec. II'si kontrol edilmeli.
4. **`aksu2025` künyesi.** Bildiri kitabı adı, sayfa ve DOI eksik. Yayımlanan başlık sertifikadaki mi, el yazmasındaki mi, belirlenmeli.
5. **Hedef IEEE dergisi.** `\markboth` satırı ve özet uzunluğu sınırı buna göre ayarlanacak; özet şu an 234 kelime.

## 10. Önerilen sonraki adımlar (onaya bağlı)

- Maliyet tablosu (Tablo VI, 20+ sütun) iki sütunlu düzende fazla küçülüyor. `09_report.py` içinde iki tabloya bölünmesi öneriliyor.
- `reports/paper/` şu an git dışında. Sürüm takibi için depoya taşınabilir (ör. `paper/`).
- Belge bakımı:
  - CLAUDE.md'deki "Mevcut durum" bölümü güncel değil; hâlâ "yalnızca CLAUDE.md ve todo.md var" diyor.
  - `todo.md` başlığında hâlâ "TASLAK" yazıyor.
  - Faz indeksindeki Faz 1–2 durum metinleri ("onayı bekleniyor") güncellenmeli.
- İsteğe bağlı ablasyonlar: çok ölçekli RGB (NVG/HVG/RP) ve eğitim-zamanı gürültü çoğaltması. Bunlar ana protokolün dışında ve onay gerektirir.
- `bonn/raw/*/._*` (`__MACOSX` artıkları) ham veri salt okunur olduğu için duruyor. Yükleyici bunları yok sayıyor. Onay verilirse silinebilir.
- Gelecek çalışma: hasta-bağımsız değerlendirme için CHB-MIT veya Siena veri setleri.
