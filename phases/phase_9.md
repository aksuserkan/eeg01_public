# Faz 9 — Güçlü baseline'lar ve "temsile neden gerek var?" karar kapısı (2–3 gün)

**Durum:** TAMAMLANDI (2026-12-08; Senaryo C, kullanıcı kararı ii + iii) · **Önkoşul:** Faz 8 tamam + **bu faz için açık onay** (protokol genişlemesi: yeni yöntemler, yeni eğitimler) · **Okunacaklar:** CLAUDE.md (Sızıntı, Ortak hiperparametreler), `todo.md` §2.2 (L5–L8), §4, `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 1, 6, 12

**Neden ilk faz:** [redacted: internal project] Q1 Faz 9–10'da, temiz Bonn verisinde STFT spektrogram + ResNet18 (macro-F1 0.973) ve ham sinyal 1D-ResNet (0.957) dört temsilin hepsini geçti; farkların çoğu Holm sonrası anlamlıydı. eeg02 bu baseline'ları içermiyor. Hakemin "temsile neden gerek var?" sorusu şu an yanıtsız. Bu fazın sonucu makalenin çerçevesini, başlığını (Faz 10) ve sonraki fazların önceliğini belirler. Bu yüzden diğer fazlardan önce yapılır.

**Değişmeyenler:** dondurulmuş 30 split (`splits/{P3,P2}/`, gruplu), iç validation (%15), ağırlıklı CE (ağırlıklar eğitim fold'undan), augmentation yok, D3 gürültü üreteci ve tohumları. Mevcut 120 D1 koşusu ve D1–D3 sonuç dosyaları **üzerine yazılmaz**. Yeni sonuçlar ayrı dosyalara yazılır.

## 0. Ön karar (eğitimden önce kullanıcıya sorulur)
- [x] **Connectogram uyumu** (öneri madde 6). (a) Yazarların `gGram` koduyla birebir uyumlu hale getir (`prev` kopya semantiği; [redacted: internal project] Q1 F2'de 500/500 eşitlik sağlandı), Connectogram önbelleği ile D1/D3 koşularını **yeni sürüm olarak** yeniden üret. (b) Mevcut sürümü koru, fark ek tabloda raporlanır. Seçim (a) ise bu fazdaki tüm karşılaştırmalar yeni Connectogram ile yapılır. Böylece baseline karşılaştırması sonradan tekrarlanmaz. Eski Connectogram sonuçları `connectogram_v1` etiketiyle saklanır.

## 1. Ön-kayıt (herhangi bir baseline eğitilmeden önce commit'lenir)
- [x] `docs/reports/preregistration_phase9.md`: yöntem tanımları, hiperparametreler, ayar bütçesi, birincil sonlanım (P3 macro-F1), istatistik planı ve **karar kuralı (§4)**. Bu dosyanın commit hash'i Rapor'a yazılır. Sonuç görüldükten sonra yapılan her değişiklik *exploratory* diye etiketlenir.

## 2. Baseline yöntemleri
- [x] **B1 — STFT spektrogram + ResNet18** (`src/eeg02/reps/stft.py`, `transform(x) -> uint8[224,224,3]`; mevcut arayüzle aynı). Aynı 0.5–85 Hz ön işleme. Hann penceresi 256 örnek (≈1.47 s), hop 32, log-genlik (dB), 0–85 Hz bandı, örnek başına min-max → [0,1], alan havuzlama → 224×224, 3 kanala kopya. Parametreler **a priori** sabitlenir (temsiller de a priori, eşit bütçe). STFT parametre ayarı ancak Faz 13'te, temsillerle aynı bütçeyle yapılır. Önbellek: `cache/stft/clean/`.
- [x] **B2 — Ham sinyal 1D-ResNet** (`src/eeg02/models_1d.py`). 4096 örneklik, ön işlenmiş, örnek başına z-skorlu sinyal. ResNet18'in 1D karşılığı (4 aşama [2,2,2,2], kanal 64→512, global average pooling, dropout 0.25). Sıfırdan eğitim (ImageNet ağırlığı yok; bu fark makalede yazılır). Diğer her şey ortak: AdamW, wd 1e-4, cosine + warm-up, batch 32, ≤60 epoch, sabır 10 (val macro-F1), AMP, deterministik.
- [x] (Ref.) Genlik-LR mevcut; tablolarda kısayol referansı olarak kalır.

## 3. Eğitim tasarımı
- [x] **Eşit ayar bütçesi:** `todo.md` §4'teki lr ızgarası {1e-4, 3e-4, 1e-3} **altı yöntemin hepsine** uygulanır (4 temsil + B1 + B2). Seçim fold başına yalnız iç validation macro-F1 ile yapılır (eşitlikte val loss). Gerekçe: sıfırdan eğitilen 1D-ResNet'in sabit lr=1e-4 ile cezalandırılmasını önlemek ve temsillere de aynı fırsatı vermek. Raporlanan iki kol:
  - `fixed`: lr = 1e-4 (mevcut D1 protokolü; temsiller için mevcut koşular yeniden kullanılır).
  - `lr_tuned`: yöntem başına validation ile seçilen lr (birincil karşılaştırma bu kolda).
- [x] **Seed / split ayrımı** (öneri madde 12): her split r ∈ {0,1,2} için eğitim tohumu t ∈ {0,1,2}, `seed = 42 + r + 100·t` (t=0 mevcut koşularla aynı). Koşu dizini: `runs/{P}/{method}[_lr{lr}]/rep{r}_fold{k}[_t{t}]/`. Bütçe: 6 yöntem × 2 protokol × 3 lr × 3 split × 5 fold × 3 seed ≈ 3240 koşu (~5 s/koşu temsil, 1D-ResNet ölçülecek). Önce duman testi ve süre tahmini; tahmin > 6 saat ise t ∈ {0,1} ile sınırlamak için kullanıcıya sorulur.
- [x] Assert'ler her koşuda: train/val/test `seg_id` kesişimi boş; test hiçbir seçimde kullanılmıyor (lr seçimi `val` sütunlarından, seçim dosyası test tahmininden önce yazılır ve sha256'sı koşu kaydında).
- [x] Resumable (`DONE` işareti), config + commit hash + tohumlar her koşuda kayıtlı.

## 4. Değerlendirme ve karar kapısı
- [x] **D1:** altı yöntem için Accuracy, Macro-F1, Ictal Recall, balanced acc., κ, P2 AUC; seed'ler içinde ortalama, sonra 15 split-fold üzerinden ortalama ± std. Ayrıca varyans bileşenleri (split vs eğitim seed'i).
- [x] **İstatistik:** 15 yöntem çifti; birincil test Nadeau-Bengio düzeltilmiş t-testi + Holm. Ek olarak paired bootstrap %95 CI (ortalama fark, segment birimi, B = 10 000). "Anlamlı değil" ifadesi "eşdeğer" diye yazılmaz.
- [x] **D2 (baseline'lar):** STFT dönüşüm süresi (tek çekirdek, 10+100, medyan/IQR, mevcut `bench.py`), 1D-ResNet ve ResNet18 inference (GPU/CPU, batch=1), uçtan uca süre, parametre sayısı ve FLOPs (6 yöntem).
- [x] **D3 (baseline'lar):** mevcut AWGN üreteciyle (aynı tohumlar, aynı 5 gerçekleşme) 30/20/10 dB; yeniden eğitim yok; clean = D1 OOF bit-bit sanity.
- [x] **Karar kuralı (ön-kayıtlı; birincil: P3, `lr_tuned`, macro-F1):**
  - **Senaryo A — rekabetçi:** en iyi temsil ile en iyi baseline arasında Holm sonrası anlamlı fark yok **ve** fark CI'ı [−0.02, +0.02] içinde. Çerçeve: "temsiller güçlü baseline'larla rekabetçi; ek olarak maliyet/dayanıklılık profili".
  - **Senaryo B — doğrulukta geride, başka eksende önde:** baseline temizde anlamlı üstün, ama en az bir temsil 10 veya 20 dB'de ya da uçtan uca maliyette baseline'dan anlamlı/açık biçimde üstün. Çerçeve: "doğruluk–dayanıklılık–maliyet ödünleşimi". Başlık ve özet temizde baseline'ların üstün olduğunu açıkça söyler.
  - **Senaryo C — hiçbir eksende üstünlük yok:** katkı "sızıntı kontrollü karşılaştırma + negatif sonuç" düzeyine iner. Kullanıcıyla karar: (i) [redacted: internal project] ile tek makalede birleştirme, (ii) hedef dergiyi/iddiayı düşürme, (iii) Faz 12–15'teki deneylerle başka bir eksen arama (sonuç görülerek kurulan hipotez *exploratory* etiketlenir).
- [x] Rapor'da **"Temsile neden gerek var?"** sorusuna verilen yanıt tek paragrafta, yalnız bu fazın sayılarıyla yazılır.

## Çıktılar
- `docs/results/`: `d1b_metrics.csv` (koşu başına), `d1b_summary.csv`, `d1b_variance.csv`, `stats_ttest_d1b.csv`, `stats_bootstrap_d1b.csv`, `d2b_cost.csv`, `d3b_noise.csv`, `d3b_noise_summary.csv`, `phase9_decision.json` (senaryo + gerekçe sayıları), `lr_selection.json`.
- `docs/figures/`: 6 yöntem macro-F1 (nokta + CI), F1–uçtan uca süre Pareto (6 yöntem), SNR–F1 (6 yöntem), örnek STFT görüntüsü (mevcut örnek figürüne ek sütun).
- Testler: `tests/test_baselines.py` (STFT şekil/dtype/determinizm/afin ölçek, 1D model ileri geçişi, seed→dizin eşlemesi, lr seçiminin test kullanmadığı).

## Kabul / Durdurma
- Ön-kayıt commit'i eğitimden önce. Sızıntı assert'leri her koşuda geçti. D3 clean sanity bit-bit.
- Baseline'lar temsilleri geçerse sonuç **gizlenmez, yumuşatılmaz**. Senaryo seçimi yalnız ön-kayıtlı kurala göre yapılır.
- 1D-ResNet çökmesi, NaN veya val F1'in sürekli 0.33 altında kalması → dur ve bildir. Test verisine bakarak mimari değişikliği yapılmaz.
- Bitince **Rapor**'u doldur. Senaryoyu ve Faz 10–16 için önerilen öncelik değişikliğini özetle, **Faz 10 için onay bekle**.

---
## Rapor
**Tarih:** 2026-12-08 · **Ön-kayıt commit'i:** `ce1fce5` (`docs/reports/preregistration_phase9.md`; eğitimden önce) · **Senaryo (ön-kayıtlı kural): C** (`docs/results/phase9_decision.json`)

### Yapılanlar
- §0(a): Connectogram v2 (gGram uyumlu, 500/500 bit-eşit; `9ec5e72`). v1 önbellek ve koşular `connectogram_v1` adıyla arşivlendi; Faz 2–8 sonuç dosyaları değişmedi.
- B1 STFT (`src/eeg02/reps/stft.py`) ve B2 1D-ResNet (`src/eeg02/models_1d.py`, 3.85 M parametre, sıfırdan) eklendi.
- Eğitim ızgarası **1620/1620** (6 yöntem × P3/P2 × 3 lr × 15 split-fold × 3 tohum; 90 Faz 4 koşusu yeniden kullanıldı). Ölçülen süre ≈ 95 dk (3 paralel işçi). t ∈ {0,1,2} sınırlaması gerekmedi.
- Çökme, NaN veya val F1 < 0.33 yok; 1D-ResNet'in en düşük val macro-F1'i 0.911.
- lr seçimi yalnız iç validation ile yapıldı (`docs/results/lr_selection.json`, sha256 `35e36743…de4f6`). Dosya yazıldıktan **sonra** 973 koşunun test tahmini üretildi ve her koşu bu hash'i `test_pred.json` içine kaydetti. 540 hücrenin 325'inde val F1 eşitliği vardı; eşitlikler ön-kayıtlı kurala göre val CE ile çözüldü. Sıfırdan eğitilen 1D-ResNet ve STFT çoğunlukla lr = 1e-3 seçti; HVG/NVG çoğunlukla 1e-4.
- Testler: 70/70 geçti (`tests/test_baselines.py` dahil).

### D1b — P3 macro-F1, 15 split-fold (tohum ortalaması), ortalama ± SD
| Yöntem | `lr_tuned` (birincil) | `fixed` (lr = 1e-4) |
|---|---|---|
| Connectogram v2 | 0.948 ± 0.019 | 0.942 ± 0.014 |
| NVG | 0.908 ± 0.025 | 0.907 ± 0.025 |
| HVG | 0.917 ± 0.027 | 0.916 ± 0.027 |
| RP | 0.941 ± 0.017 | 0.938 ± 0.017 |
| **STFT + ResNet18** | **0.980 ± 0.009** | **0.970 ± 0.015** |
| 1D-ResNet | 0.965 ± 0.013 | 0.963 ± 0.011 |
| (Ref.) Genlik-LR | 0.648 | — |

P2 `lr_tuned`: STFT 0.975, 1D-ResNet 0.968, RP 0.968, Connectogram 0.945, HVG 0.917, NVG 0.898.

Varyans bileşenleri: `d1b_variance.csv`. Eğitim tohumu varyansı split varyansıyla aynı mertebede ya da daha büyük; tek tohumlu Faz 4 SD'leri bu kaynağı içermiyordu.

### Karar kapısı (P3, `lr_tuned`, macro-F1)
- En iyi temsil: Connectogram (0.948). En iyi baseline: STFT (0.980).
- Δ = **−0.032**. Nadeau-Bengio p = 0.006, Holm sonrası **p = 0.060**. Paired bootstrap %95 CI **[−0.042, −0.024]**.
- Temiz veri sonucu: **INCONCLUSIVE**. Holm eşiğinin hemen üstünde kaldığı için BASELINE_SUPERIOR değil. CI tümüyle −0.02'nin altında olduğu için de COMPETITIVE değil. Bu sonuç "eşdeğer" diye yazılmaz. Nokta tahmini ve CI'ın ikisi de baseline lehine.
- Anlamlı pairwise farklar (Holm): STFT > NVG, HVG, RP; 1D-ResNet > NVG, HVG.
- Destekleyici kollar:
  - `fixed` P3'te Connectogram ile STFT farkı −0.028, Holm p = 0.019 (anlamlı, baseline lehine).
  - P2'de iki kolda da temsil–baseline farkları anlamlı değil. RP − 1D-ResNet farkı P2 `lr_tuned`'da −0.0001.
- **Gürültü ekseni** (ön-kayıtlı: bir temsil, 20 veya 10 dB'de **iki** baseline'ı da Holm'la geçmeli; 16 test): **hiçbir temsil sağlamadı**.
  - Connectogram 20 dB: 0.932. STFT'yi +0.109 geçiyor (Holm p = 0.37) ama 1D-ResNet'in gerisinde (−0.021).
  - RP 10 dB: 0.775. STFT 0.669, 1D-ResNet 0.731; Holm p = 0.45 ve 1.0.
- **Maliyet ekseni** (uçtan uca süre her iki baseline'ın ≤ 0.5×'i olmalı): **sağlanmadı**.

  | Yöntem | Uçtan uca CPU-1 (ms) | Uçtan uca GPU (ms) |
  |---|---|---|
  | Connectogram | 29.3 | 1.88 |
  | HVG | 30.3 | 3.40 |
  | NVG | 33.9 | 6.46 |
  | RP | 132.9 | 101.3 |
  | STFT | 30.0 | 1.49 |
  | 1D-ResNet | 11.0 | 0.88 |

  1D-ResNet tüm yöntemlerden 2.7× ya da daha hızlı. 3.85 M parametre ve 1.39 GFLOPs; görüntü yöntemleri 11.2 M ve 3.63 GFLOPs.
- **Sonuç: Senaryo C.** Ön-kayıt §5 gereği seçenekler kullanıcıya sunulur. Faz 10 bu karar olmadan başlatılmadı.

### "Temsile neden gerek var?" (yalnız bu fazın sayılarıyla)
Sızıntı kontrollü, eşit ayar bütçeli bu karşılaştırmada temiz Bonn verisinde (P3) en iyi graf temsili Connectogram (macro-F1 0.948) STFT spektrogram + ResNet18'in (0.980) 0.032 gerisinde kaldı (%95 CI [−0.042, −0.024]; Holm p = 0.060). Ham sinyal 1D-ResNet (0.965) de dört temsilin hepsinden yüksek ortalamaya ulaştı ve NVG ile HVG'yi anlamlı biçimde geçti. Önceden belirlenen gürültü ölçütünde (20 veya 10 dB'de iki baseline'ı da anlamlı geçme) ve maliyet ölçütünde (uçtan uca sürenin ≤ 0.5×'i) hiçbir temsil üstünlük göstermedi. 1D-ResNet aynı zamanda en hızlı ve en küçük model oldu. Bu veriyle, incelenen graf temsillerinin güçlü spektral veya ham sinyal baseline'larına göre doğruluk, gürültü dayanıklılığı ya da maliyet açısından bir avantaj sağladığı gösterilemedi.

### Exploratory gözlemler (ön-kayıtta yok; hipotez üretir, iddia değildir)
- STFT gürültüde keskin düşüyor. P3 iktal recall değerleri: temiz 0.97, 20 dB 0.57, 10 dB 0.24. 20 dB'de Connectogram ve RP ortalamada STFT'nin ~0.11 üstünde, ama Holm sonrası anlamlı değil.
- P2 10 dB'de RP 0.934; STFT 0.647, 1D-ResNet 0.862. Ön-kayıtlı gürültü kuralı yalnız P3 için tanımlı olduğu için bu fark test edilmedi.
- Gürültü ekseni için en güçlü aday RP + P2/düşük SNR. Faz 12–15'te sınanırsa *exploratory* etiketi zorunlu.

### Sapmalar / notlar
- **D3 sanity:** 973/973 koşuda etiketler ve metrikler D1b ile aynı (|ΔF1| ≤ 2e-16). Olasılıklar bit-bit aynı değil, en büyük fark 3.0e-8. Bu, Faz 5'teki durumla aynı (2.98e-8; float32/CSV yuvarlama). Kabul ölçütündeki "bit-bit" ifadesi etiket/metrik düzeyinde karşılandı.
- **Git durumu:** Koşular `e0d5c4d` (1489), `ce1fce5` (41) ve Faz 4 `f639bee` (120) commit'leriyle "dirty" olarak kaydedildi. Dirty olmasının nedeni izlenmeyen Faz 10 literatür dosyaları ve `methods_overview.pdf`. `ce1fce5..e0d5c4d` arasında eğitim kodu değişmedi.
- P2 `lr_tuned`'da Connectogram ortalaması `fixed`'den düşük (0.945 < 0.956). Bunun nedeni val seçiminin (val F1 çoğunlukla 1.0, eşitlikler val CE ile çözülüyor) testle tam örtüşmemesi. Rapor olduğu gibi verildi.

### Çıktılar
- `docs/results/`: `lr_selection.json`, `d1b_metrics.csv`, `d1b_summary.csv`, `d1b_variance.csv`, `stats_ttest_d1b.csv`, `stats_bootstrap_d1b.csv`, `d2b_cost.csv`, `d3b_noise.csv`, `d3b_noise_summary.csv`, `d3b_sanity.json`, `stats_ttest_d3b.csv`, `phase9_decision.json`
- `docs/figures/`: `d1b_macro_f1_ci`, `d2b_pareto`, `d3b_snr_f1`, `rep_examples_p9` (png + pdf)

### Kullanıcı kararı (2026-12-08)
Senaryo C için **(ii) + (iii)** seçildi.
- (ii): Hedef ve iddia düşürülür. Makale "sızıntı kontrollü, eşit bütçeli karşılaştırma + negatif sonuç" olarak çerçevelenir; temiz veride baseline'ların önde olduğu başlıkta ve özette açıkça yazılır.
- (iii): Gürültü ekseni Faz 12–15'te **yeni bir ön-kayıtla** aranır. Bu fazın sonuçları görülerek kurulduğu için tüm bu hipotezler *exploratory* etiketlidir.

### Faz 10–16 için önerilen öncelik değişikliği
- Senaryo C'de Faz 10 (çerçeve/başlık) kullanıcının (i)/(ii)/(iii) seçimine bağlı.
- (iii) seçilirse Faz 12–15 içinde gürültü ekseni öne alınır: RP/Connectogram, P2 ve düşük SNR, gürültü çeşitleri. Bu yeni bir ön-kayıtla ve *exploratory* etiketiyle yapılır.
- Seçim ne olursa olsun, eşit bütçeli STFT ve 1D-ResNet baseline'ları makalenin ana tablolarına girer.
