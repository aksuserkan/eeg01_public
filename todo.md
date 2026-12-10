# TODO — Connectogram, Visibility Graph and Recurrence Plot Images of EEG versus Spectral and Raw-Signal Baselines for Seizure Classification: A Pre-Registered, Leakage-Controlled Comparison

> Kaynak çalışma: Aksu, Akgül, Dinç (2025), *Connectogram: A Novel Time-Aware Graph Representation for EEG-Based Epileptic Seizure Detection* (bildiri).
> Kod: `/home/serkan/git/eeg02/`  ·  Modeller/sonuçlar: `/mnt/data/datasets/eeg02/`  ·  Veri: `/mnt/data/datasets/eeg02/bonn/`
> Durum: **TASLAK. Onay verilmeden deney başlatılmayacak.**

---

## 0. Önce karar verilmesi gerekenler (onay listesi)

- [ ] **Örnek birimi = 23.6 s'lik tam Bonn segmenti** (1 segment = 1 görüntü). Alt pencereleme (ör. 4×1024) ana deneyde **yok**; bu, sızıntının en büyük kaynağını baştan kapatır. (Bkz. §2)
- [ ] **Çevrimdışı veri çoğaltma yok.** Bildirideki "Gaussian noise ile 2× + 3 jump seti ile 3×" çoğaltma, bölmeden *önce* yapıldığı için aynı kaydın kopyaları train ve test'e birlikte düşmüş olabilir. Yeni makalede: tek jump seti `[1,3,5]`, gürültü çoğaltması yok. (Bkz. §2.2-L3)
- [ ] **Geometrik augmentation yok** (flip / 90° döndürme / transpoz yok). Gerekirse yalnızca hiç augmentation olmadan + weight decay + early stopping.
- [ ] **Model: ResNet18 (ImageNet ön-eğitimli, tam fine-tune), 224×224 RGB**, dört yöntem için birebir aynı.
- [ ] **Değerlendirme: 3 tekrar × Stratified 5-fold** (tekrar başına farklı fold tohumu) → yöntem başına 15 eğitim. Validation yalnızca eğitim fold'undan.
- [ ] Önceki bildirideki %91 (Faz 8: %98.67 notu yanlıştı, yerel bildiri metni esas) ile yeni sonuçlar **doğrudan karşılaştırılmayacak**; protokol farkı makalede açıkça yazılacak.

---

## 1. Dizin yapısı ve ortam

İki ayrı kök vardır. Kod ile veri/sonuçları karıştırma.

**Kod (git deposu):** `/home/serkan/git/eeg02/` — CLAUDE.md ve todo.md depo kökünde durur. Scriptler buradan çalıştırılır.

```
/home/serkan/git/eeg02/
├── CLAUDE.md  todo.md  README.md  requirements.txt
├── configs/common.yaml        # ortak hiperparametreler, yollar
├── src/eeg02/
│   ├── reps/{connectogram,nvg,hvg,rp}.py
│   └── data.py splits.py noise.py train.py eval.py bench.py stats.py
├── scripts/                   # 01_download.py, 02_splits.py, 03_cache.py, 04_train.py, ...
└── tests/                     # birim testleri + sızıntı assert'leri
```

**Veri, modeller, sonuçlar:** `/mnt/data/datasets/eeg02/` — kod deposuna veri, checkpoint veya sonuç yazılmaz (`.gitignore`).

```
/mnt/data/datasets/eeg02/
├── bonn/raw/{Z,O,N,F,S}/   ham veri (salt okunur)   bonn/meta.csv   bonn/qc/
├── splits/{P3,P2}/         rep{r}_fold{k}.json (dondurulmuş, gruplu: --groups qc)
├── cache/{method}/{clean,snr30,snr20,snr10_s{seed}}/
├── runs/{P3,P2}/{method}/rep{r}_fold{k}/   checkpoint (.pt), log, config kopyası, oof_pred.csv
├── results/  figures/
└── reports/                env.txt, hardware.txt, paper/   (faz raporları: kod deposunda phases/phase_<N>.md sonunda)
```

- Yollar kodda sabit yazılmaz. `configs/common.yaml` içindeki `paths.code_root` ve `paths.data_root` değerleri kullanılır; `EEG02_DATA_ROOT` ortam değişkeni bunları ezebilir.
- Her çalıştırma, kod deposunun commit hash'ini `runs/.../` altına kaydeder. Commit edilmemiş değişiklikle deney çalıştırılırsa bu durum logda uyarı olarak belirtilir.

- [ ] `configs/common.yaml` içinde tüm ortak hiperparametreler (§4) ve tohumlar.
- [ ] Ortam: Python 3.11, PyTorch + torchvision, `ts2vg` (NVG/HVG, C-hızlandırmalı), `numpy`, `scipy`, `pywt`, `scikit-learn`, `statsmodels`, `pandas`, `matplotlib`. Versiyonlar `reports/env.txt`'e yazılsın.
- [ ] Donanım bilgisi (CPU modeli, çekirdek, GPU, RAM) `reports/hardware.txt`'e (Deney 2 için şart).
- [ ] `torch.backends.cudnn.deterministic=True`, tüm tohumlar sabit.

## 2. Veri sızıntısı önlemleri (literatür destekli)

### 2.1 Bonn veri setinin yapısından gelen riskler

| Gerçek | Sonuç |
|---|---|
| 5 set × 100 tek-kanallı segment, 23.6 s, 173.61 Hz, ~4097 örnek; daha uzun çok kanallı kayıtlardan kesilmiş, artefaktlar görsel olarak ayıklanmış (Andrzejak ve ark., 2001). | Aynı kişiden (ve muhtemelen aynı kayıttan) birden fazla segment var. |
| Z, O: 5 sağlıklı gönüllü, yüzey EEG. N, F, S: 5 hasta, intrakraniyal EEG. | 3 sınıflı görevde modalite karıştırıcısı (sizin belirttiğiniz sınırlama). |
| Hasta/kayıt kimliği yayınlanmamış. | Hasta-bağımsız (subject-wise) doğrulama **yapılamaz**; segment-düzeyi bölme kaçınılmaz. |
| İndirilebilir dosyalar 0.5–85 Hz donanım bant genişliğinde, 40 Hz alçak geçiren uygulanmamış (Bonn sayfası). | Ön işleme her segmente ayrı ve aynı şekilde uygulanmalı. |

Brookshire ve ark. (2024), EEG'de segment-düzeyi bölmenin subject-düzeyine göre doğruluğu nöbet tespitinde ~14, Alzheimer görevinde ~47 puan şişirdiğini ve 63 DNN-EEG çalışmasından yalnızca %27'sinin bu sızıntıdan açıkça kaçındığını gösterdi. Saeb ve ark. (2017) kayıt-bazlı CV'nin kullanım senaryosunu yansıtmadığını; Kapoor & Narayanan (2023) sızıntının ML-tabanlı bilimde yaygın bir tekrarlanabilirlik sorunu olduğunu raporladı. Bonn'da subject-wise bölme imkânsız olduğundan **yapılabilecek en iyi şey: segment-içi ve işlem-kaynaklı tüm sızıntıları sıfırlamak ve kalan subject-düzeyi riski açıkça raporlamak.**

### 2.2 Uygulanacak önlemler

- [ ] **L1 — Bölme birimi orijinal segmenttir.** `seg_id` grup anahtarı. Bir segmentten türeyen her şey (görüntü, gürültülü versiyon, varsa alt pencereler) aynı fold'da kalır. Alt pencereleme ileride eklenirse `StratifiedGroupKFold(groups=seg_id)` zorunlu.
- [ ] **L2 — Önce böl, sonra türet.** Fold listeleri (`splits/`) ham veriden, temsiller üretilmeden önce oluşturulur ve dondurulur; tüm yöntemler ve tüm deneyler **aynı fold dosyalarını** kullanır (eşleştirilmiş karşılaştırma için de şart).
- [ ] **L3 — Çoğaltma yalnızca eğitim fold'unda.** Gürültü/jump çoğaltması kullanılacaksa sadece eğitim kısmına, bölmeden sonra uygulanır. Ana protokolde çoğaltma yok (§0).
- [ ] **L4 — Pencere örtüşmesi.** Connectogram'ın `winLength=128, hop=64` çerçevelemesi tek segmentin *içinde* kalır, sorun değil. Segmentler arası örtüşen pencere üretilmez.
- [ ] **L5 — Normalizasyon/istatistikler örnek-başı veya yalnızca eğitim fold'undan.** Connectogram min-max ve görüntü [0,1] ölçekleme örnek-başı (sızıntısız). Veri-kümesi düzeyinde istatistik gerekiyorsa (ör. RP gömme parametreleri, piksel ortalaması) yalnız eğitim fold'unda hesaplanır. ImageNet mean/std sabit olduğu için serbest.
- [ ] **L6 — Temsil parametreleri testten seçilmez.** Connectogram parametreleri bildiriden a priori sabit (Tablo 1). RP `m, τ` ve eşik kuralı a priori sabitlenir veya yalnız eğitim fold'unda (AMI/FNN) belirlenir; fold'lar arası kararlıysa tek değer raporlanır.
- [ ] **L7 — Model seçimi yalnızca iç validation ile.** Her dış fold'un eğitim kısmından stratified %15 validation; early stopping, LR seçimi, eşik vb. buna göre. Test fold'u yalnız bir kez, en sonda kullanılır (Cawley & Talbot, 2010). Her yöntem aynı ayar bütçesini alır.
- [ ] **L8 — Sınıf ağırlıkları eğitim fold'undan.**
- [ ] **L9 — Duplikat/yakın-duplikat kontrolü.** Tüm segment çiftleri arasında maksimum normalize çapraz-korelasyon ve SHA-256; eşik üstü çiftler `bonn/qc/`'ye raporlanır, varsa aynı fold'a zorlanır ("doppelgänger" etkisi).
- [ ] **L10 — Kısayol (shortcut) kontrolleri.** (a) Dört temsil de ölçek-değişmez olmalı: NVG/HVG afin dönüşümlere değişmezdir, Connectogram min-max, RP sabit recurrence rate ile ölçek-bağımsız olur. Böylece yüzey/intrakraniyal genlik farkı doğrudan bir ipucu olmaz. (b) Basit bir referans: ham genlik istatistikleriyle (std, min, max) lojistik regresyon. Bu çok yüksek çıkıyorsa 3 sınıflı sonucun modalite farkını yansıtabileceği makalede tartışılır.
- [ ] **L11 — Gürültü deneyinde temiz eğitim.** Model temiz eğitim fold'uyla eğitilir; gürültü yalnız test segmentlerine, ham sinyal düzeyinde eklenir (bkz. phases/phase_5.md).
- [ ] **L12 — Raporlama.** Makalede "segment-level, subject-dependent evaluation" ifadesi, Brookshire (2024) ve Saeb (2017) atıflarıyla açıkça yazılır; sonuçlar hasta-bağımsız genelleme olarak sunulmaz. 2 sınıflı deneyde de C, D (derin elektrot) ve E (iktal aktivite gösteren tüm kayıt bölgeleri) arasında elektrot konumu farkı kalabileceği not edilir (Andrzejak 2001'den teyit edilecek).

## Faz indeksi (token dostu çalışma düzeni)

Her faz kendi dosyasında (`phases/phase_<N>.md`): görevler, çıktılar, kabul kriteri ve sonunda **Rapor** bölümü. Bir oturumda yalnızca CLAUDE.md + ilgili faz dosyası okunur; bu dosyadan yalnızca faz dosyasının işaret ettiği bölümler (§2.2 L-maddeleri, §4, §9, §10).

**Akış:** faz dosyasını oku → işi yap → dosyanın sonundaki **Rapor** bölümünü doldur (yapılanlar, çıktı yolları, sayılar, sapmalar, beklenmedik bulgular) → kullanıcıya özetle → **sonraki faz için onay bekle**. Onaysız sonraki faza geçme. Onaylanınca dosyanın başındaki `Durum`'u güncelle.

| Faz | İş | Dosya | Süre | Durum |
|---|---|---|---|---|
| 1 | Ortam, veri indirme + QC, bölmeler | [phase_1.md](phases/phase_1.md) | 0.5 g | TAMAMLANDI (Faz 2 onayı bekleniyor) |
| 2 | Dört temsil + birim testleri + örnek figür | [phase_2.md](phases/phase_2.md) | 2 g | TAMAMLANDI (Faz 3 onayı bekleniyor) |
| 3 | Temiz önbellek + D2 dönüşüm benchmark'ı | [phase_3.md](phases/phase_3.md) | 0.5 g | TAMAMLANDI |
| 4 | D1: 120 eğitim + D2 eğitim/inference | [phase_4.md](phases/phase_4.md) | 1–2 g | TAMAMLANDI |
| 5 | D3 gürültü önbelleği + değerlendirme | [phase_5.md](phases/phase_5.md) | 1 g | TAMAMLANDI |
| 6 | İstatistik, tablolar, figürler | [phase_6.md](phases/phase_6.md) | 1 g | TAMAMLANDI |
| 7 | Makale taslağı (`reports/paper/`) | [phase_7.md](phases/phase_7.md) | 4–5 g | TAMAMLANDI |
| 8 | İç gözden geçirme, dil, dergi formatı | [phase_8.md](phases/phase_8.md) | 2 g | TAMAMLANDI |

**Kabul edilebilirlik genişlemesi (Faz 9–16)** — kaynak: `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5. Hepsi protokol genişlemesi; her faz ayrı açık onay ister. Faz 9 önce gelir, çünkü sonucu (Senaryo A/B/C) makalenin çerçevesini ve sonraki fazların önceliğini belirler.

| Faz | İş | Dosya | Süre | Durum |
|---|---|---|---|---|
| 9 | **Güçlü baseline'lar (STFT+ResNet18, 1D-ResNet), eşit lr bütçesi, seed/split ayrımı, Connectogram uyumu, karar kapısı** | [phase_9.md](phases/phase_9.md) | 2–3 g | TAMAMLANDI (Senaryo C) |
| 10 | Literatür/yenilik denetimi, başlık ve çerçeve, künye, yazar maddeleri | [phase_10.md](phases/phase_10.md) | 1–2 g | TAMAMLANDI (3 yazar maddesi Faz 16'ya devredildi; makale çerçevesi yeniden yazıldı) |
| 11 | Etki büyüklüğü + bootstrap CI, kalibrasyon, hata analizi | [phase_11.md](phases/phase_11.md) | 1–2 g | TAMAMLANDI |
| 12 | Renkli gürültü ve artefaktlar (pink, 50 Hz, EMG-/EOG-benzeri) | [phase_12.md](phases/phase_12.md) | 1–2 g | TAMAMLANDI |
| 13 | Validation-only duyarlılık/ablasyon (eşit bütçe) | [phase_13.md](phases/phase_13.md) | 2–4 g | TAMAMLANDI |
| 14 | Yapısal kararlılık + gürültüyle eğitim | [phase_14.md](phases/phase_14.md) | 2–3 g | TAMAMLANDI |
| 15 | CHB-MIT hasta-bağımsız değerlendirme | [phase_15.md](phases/phase_15.md) | 4–7 g | RAPOR DOLDURULDU (2026-12-11), onay bekliyor |
| 16 | Makale yeniden yapılandırma ve gönderime hazırlık | [phase_16.md](phases/phase_16.md) | 3–5 g | TASLAK |

Asgari gönderilebilir paket: Faz 9 + 10 + 11 + 12 (+ 16). Q1 hedefi için ayrıca 13, 14, 15.

Protokoller: **P3** = Healthy(Z,O)/Interictal(N,F)/Ictal(S), 500 segment (ana). **P2** = Interictal(N,F)/Ictal(S), 300 segment (destekleyici). Toplam eğitim: 4 yöntem × 2 protokol × 3 tekrar × 5 fold = 120.

## 4. Ortak hiperparametreler

| Parametre | Değer | Not |
|---|---|---|
| Girdi | 224×224×3, [0,1] → ImageNet mean/std | Tüm yöntemler |
| Yeniden boyutlandırma | Alan (area) interpolasyonu | Büyük matrislerde ortalama havuzlama = kenar yoğunluğu |
| Model | ResNet18, ImageNet ağırlıkları, son katman → 3 veya 2 sınıf, tam fine-tune | Gerekirse tek bir ek kontrol: EfficientNet-B0 (yalnız ek analiz) |
| Optimizasyon | AdamW, lr = 1e-4, weight decay = 1e-4 | |
| LR planı | Cosine annealing, 1 epoch warm-up | |
| Batch | 32 | |
| Epoch | en çok 60, early stopping sabrı 10 (val macro-F1) | En iyi val checkpoint'i |
| Kayıp | Ağırlıklı cross-entropy (ağırlıklar eğitim fold'undan) | |
| Dropout | 0.25 (FC öncesi) | Bildiriyle tutarlı |
| Augmentation | Yok | §0 |
| Hassasiyet | AMP (fp16), deterministik mod | |
| Tohumlar | Bölme r ∈ {0,1,2}; eğitim tohumu = 42 + r | |
| Ayar bütçesi (opsiyonel) | lr ∈ {1e-4, 3e-4, 1e-3}, yalnız iç validation, **her yönteme aynı ızgara** | Varsayılan: ayar yok, sabit değerler |


## 9. Tekrar üretilebilirlik kontrol listesi

- [x] Tüm fold dosyaları, tohumlar, config ve kod commit hash'i `reports/`'ta.
- [x] Test fold'u hiçbir karar için kullanılmadı (loglardan doğrulanabilir).
- [x] Her segmentin tüm türevleri tek fold'da (otomatik assert).
- [x] Gürültü yalnız test segmentlerinde (otomatik assert).
- [x] Yöntemler arası aynı fold, aynı hiperparametre, aynı ayar bütçesi.

## 10. Kaynaklar (sızıntı ve yöntem)

- Andrzejak R.G. ve ark. (2001). Phys. Rev. E 64, 061907. (Bonn veri seti)
- Brookshire G. ve ark. (2024). Data leakage in deep learning studies of translational EEG. Front. Neurosci. 18:1373515.
- Saeb S. ve ark. (2017). The need to approximate the use-case in clinical machine learning. GigaScience 6(5).
- Kapoor S., Narayanan A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4(9):100804.
- Cawley G.C., Talbot N.L.C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. JMLR 11.
- Varoquaux G. (2018). Cross-validation failure: small sample sizes lead to large error bars. NeuroImage 180.
- Nadeau C., Bengio Y. (2003). Inference for the generalization error. Machine Learning 52.
- Bouckaert R.R., Frank E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. PAKDD.
- Dietterich T.G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation 10(7).
- Demšar J. (2006). Statistical comparisons of classifiers over multiple data sets. JMLR 7.
- Lacasa L. ve ark. (2008). From time series to complex networks: the visibility graph. PNAS 105(13).
- Luque B. ve ark. (2009). Horizontal visibility graphs: exact results for random time series. Phys. Rev. E 80, 046103.
- Eckmann J.-P. ve ark. (1987). Recurrence plots of dynamical systems. Europhys. Lett. 4(9).
- Marwan N. ve ark. (2007). Recurrence plots for the analysis of complex systems. Phys. Rep. 438.
- Hatami N. ve ark. (2018). Classification of time-series images using deep convolutional neural networks. ICMV 2017, Proc. SPIE 10696.
- Türker İ., Aksu S. (2022). Connectogram – A graph-based time dependent representation for sounds. Appl. Acoust. 191:108660.

> Not: Künye ayrıntıları (cilt/sayfa) makaleye girmeden önce tek tek doğrulanacak.
