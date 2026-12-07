# Faz 9 — Güçlü baseline'lar ve "temsile neden gerek var?" karar kapısı (2–3 gün)

**Durum:** TASLAK — onay bekleniyor · **Önkoşul:** Faz 8 tamam + **bu faz için açık onay** (protokol genişlemesi: yeni yöntemler, yeni eğitimler) · **Okunacaklar:** CLAUDE.md (Sızıntı, Ortak hiperparametreler), `todo.md` §2.2 (L5–L8), §4, `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 1, 6, 12

**Neden ilk faz:** [redacted: internal project] Q1 Faz 9–10'da, temiz Bonn verisinde STFT spektrogram + ResNet18 (macro-F1 0.973) ve ham sinyal 1D-ResNet (0.957) dört temsilin hepsini geçti; farkların çoğu Holm sonrası anlamlıydı. eeg02 bu baseline'ları içermiyor. Hakemin "temsile neden gerek var?" sorusu şu an yanıtsız. Bu fazın sonucu makalenin çerçevesini, başlığını (Faz 10) ve sonraki fazların önceliğini belirler. Bu yüzden diğer fazlardan önce yapılır.

**Değişmeyenler:** dondurulmuş 30 split (`splits/{P3,P2}/`, gruplu), iç validation (%15), ağırlıklı CE (ağırlıklar eğitim fold'undan), augmentation yok, D3 gürültü üreteci ve tohumları. Mevcut 120 D1 koşusu ve D1–D3 sonuç dosyaları **üzerine yazılmaz**. Yeni sonuçlar ayrı dosyalara yazılır.

## 0. Ön karar (eğitimden önce kullanıcıya sorulur)
- [x] **Connectogram uyumu** (öneri madde 6). (a) Yazarların `gGram` koduyla birebir uyumlu hale getir (`prev` kopya semantiği; [redacted: internal project] Q1 F2'de 500/500 eşitlik sağlandı), Connectogram önbelleği ile D1/D3 koşularını **yeni sürüm olarak** yeniden üret. (b) Mevcut sürümü koru, fark ek tabloda raporlanır. Seçim (a) ise bu fazdaki tüm karşılaştırmalar yeni Connectogram ile yapılır. Böylece baseline karşılaştırması sonradan tekrarlanmaz. Eski Connectogram sonuçları `connectogram_v1` etiketiyle saklanır.

## 1. Ön-kayıt (herhangi bir baseline eğitilmeden önce commit'lenir)
- [x] `docs/reports/preregistration_phase9.md`: yöntem tanımları, hiperparametreler, ayar bütçesi, birincil sonlanım (P3 macro-F1), istatistik planı ve **karar kuralı (§4)**. Bu dosyanın commit hash'i Rapor'a yazılır. Sonuç görüldükten sonra yapılan her değişiklik *exploratory* diye etiketlenir.

## 2. Baseline yöntemleri
- [ ] **B1 — STFT spektrogram + ResNet18** (`src/eeg02/reps/stft.py`, `transform(x) -> uint8[224,224,3]`; mevcut arayüzle aynı). Aynı 0.5–85 Hz ön işleme. Hann penceresi 256 örnek (≈1.47 s), hop 32, log-genlik (dB), 0–85 Hz bandı, örnek başına min-max → [0,1], alan havuzlama → 224×224, 3 kanala kopya. Parametreler **a priori** sabitlenir (temsiller de a priori, eşit bütçe). STFT parametre ayarı ancak Faz 13'te, temsillerle aynı bütçeyle yapılır. Önbellek: `cache/stft/clean/`.
- [ ] **B2 — Ham sinyal 1D-ResNet** (`src/eeg02/models_1d.py`). 4096 örneklik, ön işlenmiş, örnek başına z-skorlu sinyal. ResNet18'in 1D karşılığı (4 aşama [2,2,2,2], kanal 64→512, global average pooling, dropout 0.25). Sıfırdan eğitim (ImageNet ağırlığı yok; bu fark makalede yazılır). Diğer her şey ortak: AdamW, wd 1e-4, cosine + warm-up, batch 32, ≤60 epoch, sabır 10 (val macro-F1), AMP, deterministik.
- [ ] (Ref.) Genlik-LR mevcut; tablolarda kısayol referansı olarak kalır.

## 3. Eğitim tasarımı
- [ ] **Eşit ayar bütçesi:** `todo.md` §4'teki lr ızgarası {1e-4, 3e-4, 1e-3} **altı yöntemin hepsine** uygulanır (4 temsil + B1 + B2). Seçim fold başına yalnız iç validation macro-F1 ile yapılır (eşitlikte val loss). Gerekçe: sıfırdan eğitilen 1D-ResNet'in sabit lr=1e-4 ile cezalandırılmasını önlemek ve temsillere de aynı fırsatı vermek. Raporlanan iki kol:
  - `fixed`: lr = 1e-4 (mevcut D1 protokolü; temsiller için mevcut koşular yeniden kullanılır).
  - `lr_tuned`: yöntem başına validation ile seçilen lr (birincil karşılaştırma bu kolda).
- [ ] **Seed / split ayrımı** (öneri madde 12): her split r ∈ {0,1,2} için eğitim tohumu t ∈ {0,1,2}, `seed = 42 + r + 100·t` (t=0 mevcut koşularla aynı). Koşu dizini: `runs/{P}/{method}[_lr{lr}]/rep{r}_fold{k}[_t{t}]/`. Bütçe: 6 yöntem × 2 protokol × 3 lr × 3 split × 5 fold × 3 seed ≈ 3240 koşu (~5 s/koşu temsil, 1D-ResNet ölçülecek). Önce duman testi ve süre tahmini; tahmin > 6 saat ise t ∈ {0,1} ile sınırlamak için kullanıcıya sorulur.
- [ ] Assert'ler her koşuda: train/val/test `seg_id` kesişimi boş; test hiçbir seçimde kullanılmıyor (lr seçimi `val` sütunlarından, seçim dosyası test tahmininden önce yazılır ve sha256'sı koşu kaydında).
- [ ] Resumable (`DONE` işareti), config + commit hash + tohumlar her koşuda kayıtlı.

## 4. Değerlendirme ve karar kapısı
- [ ] **D1:** altı yöntem için Accuracy, Macro-F1, Ictal Recall, balanced acc., κ, P2 AUC; seed'ler içinde ortalama, sonra 15 split-fold üzerinden ortalama ± std. Ayrıca varyans bileşenleri (split vs eğitim seed'i).
- [ ] **İstatistik:** 15 yöntem çifti; birincil test Nadeau-Bengio düzeltilmiş t-testi + Holm. Ek olarak paired bootstrap %95 CI (ortalama fark, segment birimi, B = 10 000). "Anlamlı değil" ifadesi "eşdeğer" diye yazılmaz.
- [ ] **D2 (baseline'lar):** STFT dönüşüm süresi (tek çekirdek, 10+100, medyan/IQR, mevcut `bench.py`), 1D-ResNet ve ResNet18 inference (GPU/CPU, batch=1), uçtan uca süre, parametre sayısı ve FLOPs (6 yöntem).
- [ ] **D3 (baseline'lar):** mevcut AWGN üreteciyle (aynı tohumlar, aynı 5 gerçekleşme) 30/20/10 dB; yeniden eğitim yok; clean = D1 OOF bit-bit sanity.
- [ ] **Karar kuralı (ön-kayıtlı; birincil: P3, `lr_tuned`, macro-F1):**
  - **Senaryo A — rekabetçi:** en iyi temsil ile en iyi baseline arasında Holm sonrası anlamlı fark yok **ve** fark CI'ı [−0.02, +0.02] içinde. Çerçeve: "temsiller güçlü baseline'larla rekabetçi; ek olarak maliyet/dayanıklılık profili".
  - **Senaryo B — doğrulukta geride, başka eksende önde:** baseline temizde anlamlı üstün, ama en az bir temsil 10 veya 20 dB'de ya da uçtan uca maliyette baseline'dan anlamlı/açık biçimde üstün. Çerçeve: "doğruluk–dayanıklılık–maliyet ödünleşimi". Başlık ve özet temizde baseline'ların üstün olduğunu açıkça söyler.
  - **Senaryo C — hiçbir eksende üstünlük yok:** katkı "sızıntı kontrollü karşılaştırma + negatif sonuç" düzeyine iner. Kullanıcıyla karar: (i) [redacted: internal project] ile tek makalede birleştirme, (ii) hedef dergiyi/iddiayı düşürme, (iii) Faz 12–15'teki deneylerle başka bir eksen arama (sonuç görülerek kurulan hipotez *exploratory* etiketlenir).
- [ ] Rapor'da **"Temsile neden gerek var?"** sorusuna verilen yanıt tek paragrafta, yalnız bu fazın sayılarıyla yazılır.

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
_(Faz bitince doldurulacak.)_
