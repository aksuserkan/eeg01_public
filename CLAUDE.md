# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# EEG02: Graf ve Rekürans Tabanlı EEG Görüntü Temsillerinin Güçlü Baseline'larla Karşılaştırılması

Bu dosya, bu projede çalışan Claude oturumları için kalıcı kurallardır. Ayrıntılı plan: `todo.md` (indeks + ortak kurallar), faz işleri `phases/`.

## Mevcut durum

- Kod, testler ve scriptler mevcut (`src/eeg02/`, `scripts/NN_*.py` numara sırasıyla, `tests/`). Testler: `pytest tests/`, tek test: `pytest tests/<dosya>::<test>`. Makale sayı denetimi: `python scripts/12_check_numbers.py`; makale tabloları `scripts/09_report.py` ve `scripts/24_p10_paper_tables.py` ile üretilir.
- Faz 1–15 tamamlandı (Faz 9: Senaryo C; Faz 10: başlık T1-C, makale çerçevesi yeniden yazıldı, 3 yazar maddesi Faz 16'ya devredildi; Faz 12: renkli gürültü/artefakt, ön-kayıtlı kural hiçbir türde sağlanmadı). Faz 13: eşit bütçeli (K=7) val-only ablasyon; `tuned` kol dondurulmuş sonuçlardan anlamlı farklı değil, sıralama değişmedi. Faz 14: H1 (yüksek frekans → Healthy kayması) 6/6 desteklendi, H2 desteklenmedi, H3 = REP_DIFF_PERSISTS (gürültüyle eğitim her yöntemi iyileştirdi ama yöntem farkı sürdü). Faz 15 (CHB-MIT): Bonn sıralaması korunmadı (R1 τ_b = −0.07); hiçbir temsil STFT'den anlamlı iyi değil. Faz 16 (makale) devam ediyor; revizyonda (2026-12-11, post hoc) 40 Hz kontrolü GAP_SHRINKS (fark 0.028 → 0.012, değişim anlamsız), NVG/HVG çizge öznitelikleri UNRESOLVED; makaledeki iddia "görünürlük çizgesi *görüntüleri*" ile sınırlı. İkinci omurga (EfficientNet-B0, 2026-12-14, post hoc, 450 koşu): P3 GAP_PERSISTS (0.028 → 0.018, değişim anlamsız), beş görüntü girdisinin P3 sırası aynı; makalede post hoc kontrol olarak (Ek Tablo S19). Faz görevleri `phases/phase_<N>.md` içindedir; sızıntı gerekçeleri (L1–L12), ortak hiperparametreler (§4), kontrol listesi (§9) ve kaynaklar (§10) `todo.md` içindedir.

## Proje

- Makale: *Connectogram, Visibility Graph and Recurrence Plot Images of EEG versus Spectral and Raw-Signal Baselines for Seizure Classification: A Pre-Registered, Leakage-Controlled Comparison* (Scientific Reports biçiminde 20 sözcüklük sürüm: *Connectogram, visibility graph and recurrence plot EEG images versus spectral and raw-signal baselines for seizure classification: a pre-registered, leakage-controlled comparison*; başlık T1-C, Faz 10'da 2026-12-09 kullanıcı onayıyla: dört yöntem adıyla, Connectogram ilk sırada; Senaryo C-ii çerçevesi. Önceki adaylar: T1 *Do Graph- and Recurrence-Based Image Representations of EEG Improve Seizure Classification? A Pre-Registered, Leakage-Controlled Comparison with Spectral and Raw-Signal Baselines* (2026-12-08); ilk başlık: *A Comparative Evaluation of Graph-Based EEG Representations for Epileptic Seizure Classification*).
- Temel: Aksu, Akgül, Dinç (2025) Connectogram bildirisi; Türker & Aksu (2022) Appl. Acoust.
- Karşılaştırılan temsiller: **Connectogram, NVG, HVG, RP**. Veri seti: **Bonn** (Z, O, N, F, S).
- **Bağımsız çalışma (kullanıcı kararı, 2026-12-08; izler 2026-12-11'de kaldırıldı):** eeg02 bağımsız bir çalışmadır. Yayımlanmış tek önceki çalışma ICADA 2025 bildirisidir (`aksu2025`). Yayımlanmamış iç denemelerin adı depoda, makalede, ek materyalde ve kapak mektubunda geçmez; sonuçları eeg02 bulgusu ya da kanıtı olarak kullanılmaz. Ön-kayıtlar için "hiçbir sonuç bilinmeden yazıldı" (blind) iddiası yazılmaz; Methods'taki pilot deney cümlesi (kullanıcı onayı 2026-12-11) kaldırılmaz.
- Kullanıcıyla iletişim **Türkçe**. Kod, yorumlar, figür etiketleri ve makale metni **İngilizce**.

## Çalışma kuralları

1. **Onay olmadan deney başlatma.** `todo.md` onaylanmadan eğitim, toplu önbellek üretimi veya benchmark çalıştırma. Kod yazmak ve küçük birim testleri serbest.
2. **Fazlar ayrı dosyadadır:** `phases/phase_1.md` … `phase_16.md` (indeks: `todo.md` "Faz indeksi"). Token tasarrufu için oturumda yalnızca CLAUDE.md + çalışılan faz dosyasını oku; `todo.md`'den yalnızca faz dosyasının işaret ettiği bölümleri oku. Faz bitince o dosyanın **sonundaki `## Rapor` bölümünü** doldur (yapılanlar, çıktı yolları, sayılar, sapmalar, beklenmedik bulgular), kullanıcıya özetle ve **sonraki faz için açık onay bekle**; onaysız sonraki faza geçme. Onay gelince faz dosyasının ve `todo.md` indeksinin `Durum` alanını güncelle.
3. Protokolü (bölmeler, hiperparametreler, temsil parametreleri) sessizce değiştirme. Değişiklik gerekiyorsa önce sor, sonra `todo.md`'yi ve bu dosyayı güncelle.
4. Sonuçları olduğu gibi raporla. Beklenenden düşük skorları "düzeltmek" için test verisine bakarak ayar yapma.
5. `bonn/raw/` salt okunurdur. Hiçbir dosyayı değiştirme veya silme.
6. **Her görev adımından sonra:** faz dosyasındaki ilgili görev kutusunu işaretle (`- [ ]` → `- [x]`), değişiklikleri faz dalında (`phase-N`) commit'le ve `main`'e merge et. Faz sonunda tüm kutuların işaretli, `main`'in güncel olduğunu doğrula. (Push yalnız kullanıcı isteyince.)
7. **Raporlar ve dökümanlar `docs/` altında oluşturulur** (kod deposu içinde, git ile izlenir): ilerleme raporları, `results/` tabloları, `figures/`, makale (`docs/reports/paper/`), ortam/donanım bilgisi, denetim çıktıları ve ek materyal paketi. Veri kökü `/mnt/data/datasets/eeg02/`'ye rapor/döküman yazılmaz; orada yalnız büyük veri durur (ham veri, önbellek, checkpoint'li `runs/`, eğitim logları). Kodda yol `docs_root(cfg)` ile alınır.

## Dizinler

İki ayrı kök vardır: kod + dökümanlar (git) ve büyük veri. İkisini karıştırma.

**Kod (git deposu):** `/home/serkan/git/eeg02/` — CLAUDE.md ve todo.md depo kökünde durur. Scriptler buradan çalıştırılır.

```
/home/serkan/git/eeg02/
├── CLAUDE.md  todo.md  README.md  requirements.txt
├── phases/phase_{1..8}.md     # faz görevleri + sonunda Rapor
├── configs/common.yaml        # ortak hiperparametreler, yollar
├── src/eeg02/
│   ├── reps/{connectogram,nvg,hvg,rp}.py
│   └── data.py splits.py noise.py train.py eval.py bench.py stats.py
├── scripts/                   # 01_download.py, 02_splits.py, 03_cache.py, 04_train.py, ...
├── tests/                     # birim testleri + sızıntı assert'leri
└── docs/                      # TÜM raporlar ve dökümanlar (git içinde)
    ├── results/               # *.csv, *.json, tables/*.{csv,tex}
    ├── figures/               # *.png|pdf (300 dpi)
    └── reports/               # progress_report.md, env.txt, hardware.txt, paper/, repro/, supplementary_package/
```

**Büyük veri ve modeller:** `/mnt/data/datasets/eeg02/` — yalnız büyük dosyalar; kod deposuna ham veri, önbellek veya checkpoint yazılmaz (`.gitignore`).

```
/mnt/data/datasets/eeg02/
├── bonn/raw/{Z,O,N,F,S}/   ham veri (salt okunur)   bonn/meta.csv   bonn/qc/
├── splits/{P3,P2}/         rep{r}_fold{k}.json (dondurulmuş, gruplu: --groups qc)
├── cache/{method}/{clean,snr30,snr20,snr10_s{seed}}/
├── runs/{P3,P2}/{method}/rep{r}_fold{k}/   checkpoint (.pt), log, config kopyası, oof_pred.csv
└── logs/                   eğitim logları
```

- Yollar kodda sabit yazılmaz. `configs/common.yaml` içindeki `paths.code_root`, `paths.data_root` ve `paths.docs_root` değerleri kullanılır (`config.data_root(cfg)`, `config.docs_root(cfg)`); `EEG02_DATA_ROOT` / `EEG02_DOCS_ROOT` ortam değişkenleri bunları ezebilir.
- Her çalıştırma, kod deposunun commit hash'ini `runs/.../` altına kaydeder. Commit edilmemiş değişiklikle deney çalıştırılırsa bu durum logda uyarı olarak belirtilir.

## Veri

- Bonn resmi sayfası (ukbonn.de, Lehnertz grubu Downloads): `Z.zip O.zip N.zip F.zip S.zip`. SHA-256 kaydet.
- 173.61 Hz, segment başı 4096/4097 örnek → **4096'ya kırp**.
- Ön işleme (örnek başına, tüm yöntemlerde aynı): 0.5–85 Hz bant geçiren filtre.
- Etiketler: **P3** = Z,O→0 Healthy · N,F→1 Interictal · S→2 Ictal (ana deney). **P2** = N,F→0 · S→1 (destekleyici; Z,O hariç).

## Sızıntı protokolü (ihlal edilemez)

- **Örnek birimi = 23.6 s'lik orijinal segment** (`seg_id`). Bir segmentten türeyen her şey aynı fold'da olmalı. Alt pencereleme eklenirse `StratifiedGroupKFold(groups=seg_id)` kullan.
- **Önce böl, sonra türet.** `splits/` ham veriden bir kez üretilir, dondurulur ve tüm yöntem ile deneylerde aynen kullanılır.
- **Çevrimdışı çoğaltma yok.** Gürültü/jump çoğaltması kullanılırsa yalnızca bölmeden sonra ve yalnızca eğitim kısmına uygulanır.
- **Geometrik augmentation yok** (flip, döndürme, transpoz).
- Normalizasyon örnek başına yapılır. Veri seti düzeyindeki istatistikler (RP τ, sınıf ağırlıkları vb.) **yalnızca eğitim fold'undan** hesaplanır.
- Model seçimi (early stopping, LR) yalnızca eğitim fold'undan ayrılan **iç validation** (%15, stratified) ile yapılır. **Test fold'u hiçbir karar için kullanılmaz.**
- Connectogram parametreleri bildiriden alınır ve sabittir. Testten bakarak hiçbir temsil parametresi seçilmez.
- Kodda otomatik kontroller (assert) bulunmalı: train/val/test `seg_id` kesişimi boş olmalı, gürültü yalnızca test segmentlerine eklenmeli.
- Makalede değerlendirme "segment-level, subject-dependent" olarak tanımlanır. Bonn'da hasta kimliği yoktur.

## CHB-MIT (Faz 15, ikinci veri seti; ayrıntı `docs/reports/preregistration_phase15.md`)

- Kaynak: PhysioNet CHB-MIT v1.0.0'ın yerel salt okunur kopyası (SHA-256 doğrulanır), `data_root/chbmit/raw` bağlantısı. Lisans ODC-By 1.0.
- **Birim = hasta grubu** (chb21 = chb01 → 23 grup). Önce grup split'i (5 fold, dondurulmuş), sonra pencere. İç validation grup koruyan. Assert: train/val/test grup, kayıt, nöbet ve pencere hash kesişimi boş.
- Kanal F7-T7; 256 → 173.6 Hz yeniden örnekleme; pencere 4096 örnek, hop 2048; pencere başına Bonn ön işlemesi aynen. Etiket: tam iktal = 1, ±300 s buffer dışı = 0; sınır/peri-iktal/çatışma/düz pencereler eğitim ve pencere metriklerinden hariç.
- Dengesizlik yalnız train/val'de (non-iktal alt örnekleme 5×, ağırlıklı CE). Test doğal dağılım; dengeli senaryo ayrı. Eşik ayarı yok.
- Kollar: `bonn_frozen` (c0, Bonn lr) ve `chb_tuned` (Faz 13 adayları, yalnız iç val ile seçim). Test hiçbir seçimde kullanılmaz.

## Temsiller (her biri kendi tanımıyla)

Arayüz: `transform(x: float[4096]) -> uint8[224,224,3]`

- **Connectogram:** bit-depth=4, windowSize=2, jump=[1,3,5]→RGB, neighDiffThreshold=-1, winLength=128, hopLength=64, min-max normalizasyonu.
- **NVG / HVG:** `ts2vg`, tüm segment, yönsüz ve ağırlıksız; 4096² komşuluk matrisi → alan havuzlama ile 224×224 → 3 kanala kopyala.
- **RP:** m=3, τ (eğitim fold'unda AMI ile ya da a priori τ=1), Öklid uzaklığı, sabit recurrence rate %10, ikili → alan havuzlama ile 224×224 → 3 kanal.

## Ortak hiperparametreler (`configs/common.yaml`)

ResNet18 (ImageNet ağırlıkları, tam fine-tune) · 224×224, ImageNet mean/std · AdamW lr=1e-4, wd=1e-4 · cosine + 1 epoch warm-up · batch 32 · en fazla 60 epoch, early stopping sabrı 10 (val macro-F1) · ağırlıklı CE · dropout 0.25 · augmentation yok · AMP + deterministik mod · 3 tekrar × stratified 5-fold (bölme tohumu r∈{0,1,2}, eğitim tohumu 42+r).
Tüm yöntemler aynı hiperparametreleri ve aynı ayar bütçesini kullanır.

## Deneyler

- **D1 Performans:** Accuracy, Macro-F1, Ictal Recall (+ balanced acc., κ, P2 için AUC); ortalama ± std (15 çalıştırma). İstatistik: düzeltilmiş tekrarlı k-fold t-testi (Nadeau-Bengio) + Holm, McNemar (OOF), Friedman + post-hoc.
- **D2 Maliyet:** tek çekirdek CPU, 10 ısınma + 100 ölçüm, medyan/IQR. Ölçülenler: dönüşüm süresi, ham/PNG bellek ve disk kullanımı, eğitim süresi, CNN ve uçtan uca inference. Donanım bilgisi `reports/hardware.txt` dosyasına yazılır.
- **D3 Gürültü:** yalnızca test segmentlerine, ham sinyale örnek başına SNR ile beyaz Gaussian gürültü (temiz, 30, 20, 10 dB), 5 gerçekleşme. Ardından aynı ön işleme ve temsil zinciri uygulanır. Modeller yeniden eğitilmez; D1 checkpoint'leri kullanılır.

## Kod standartları

- Python 3.11, PyTorch. Ortam ve sürümler `reports/env.txt` dosyasına yazılır.
- Her çalıştırma config'i, commit hash'ini ve tohumları `runs/.../` içine kaydeder. Bir sonuç dosyası yalnızca kod ve config ile yeniden üretilebilmeli.
- Uzun işler devam ettirilebilir (resumable) olmalı: tamamlanmış fold'ları atla.
- Tablolar `docs/results/*.csv`, figürler `docs/figures/*.pdf|png` (300 dpi) olarak kaydedilir.

## Makale yapısı

**Hedef dergi: Scientific Reports** (2026-12-11; gerekçe ve sınırlar `docs/hedef_dergi.md`; Springer Nature `sn-jnl` şablonu). Abstract (≤200 sözcük) · Introduction (Related Work dahil) · Results · Discussion (alt başlıksız, sonuç dahil) · Methods · beyanlar; başlık ≤20 sözcük, ana metin ≤4500, figür+tablo ≤8 (`scripts/12_check_numbers.py` denetler). Taslak `docs/reports/paper/` altında tutulur. Önceki bildirinin %91 sonucu (ResNet50, 3 sınıf; Faz 8 kararı — önceki %98.67 notu yanlıştı) farklı protokolle elde edildiği için doğrudan karşılaştırılmaz ve bu fark metinde açıkça belirtilir. Kaynak künyeleri eklenmeden önce doğrulanır.
