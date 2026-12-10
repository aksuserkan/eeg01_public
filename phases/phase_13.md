# Faz 13 — Validation-only duyarlılık ve ablasyon (2–4 gün)

**Durum:** TAMAMLANDI (Faz 14 onaylandı 2026-12-10; başlatma onayı 2026-12-09: "uygula") · **Önkoşul:** Faz 12 raporu onaylandı + **eğitim için açık onay** · **Okunacaklar:** CLAUDE.md (Temsiller, Sızıntı), `todo.md` §2.2 (L6, L7), §4, `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 9

**İlke:** Dondurulmuş (a priori) sonuçlar ana sonuç olarak kalır. Ayarlı sürümler ayrı etiketle (`tuned`) raporlanır. Seçim yalnız iç validation ile yapılır; dış test fold'u arama sırasında hiç okunmaz. **Her yöntem (STFT baseline dahil) eşit deneme bütçesi alır.**

## Görevler
- [x] **Ön-kayıt:** arama uzayları, bütçe (yöntem başına aynı aday sayısı), seçim kuralı (val macro-F1, eşitlikte val loss) `docs/reports/preregistration_phase13.md`'de, aramadan önce commit'lenir.
- [x] Arama uzayları (yöntem başına ≤ 9 aday):
  - **RP:** τ ∈ {1, 2, 4} × RR ∈ {%5, %10, %20}; ayrıca ikili vs sürekli (eşiksiz uzaklık) — [redacted: internal project]'de sürekli RP belirleyiciydi.
  - **NVG/HVG:** tüm segment (mevcut) vs pencereli (128/64, [redacted: internal project] tasarımı); yoğunluk ölçekleme: maksimuma bölme vs ham vs log.
  - **Connectogram:** tek ölçek (jump=1) vs çok ölçek [1,3,5]; winLength ∈ {64, 128, 256}.
  - **STFT:** pencere ∈ {128, 256, 512}.
  - **Ortak:** 0.5–85 Hz filtre var/yok (tüm yöntemlerde aynı anda).
- [x] Önbellekler fold'dan bağımsız parametreler için bir kez üretilir. Eğitim istatistiğine bağlı parametre yoksa fold başına önbellek gerekmez (gerekirse `cache/{method}_{cfg}/fold...`).
- [x] Tek değişkenli ablasyon tabloları + seçilen konfigürasyonla 3×5 dış CV (`tuned` kol). Seçim kararlılığı (fold'lar arası aynı aday seçilme oranı) raporlanır.
- [x] Yeniden-eğitim gürültüsü tabanı: aynı konfigürasyonun farklı eğitim seed'leriyle val F1 farkı (Faz 9 seed'lerinden). Bu tabanın altındaki farklar "ayırt edilemez" diye raporlanır.
- [x] Ayarlı sürümlerin dönüşüm süresi ve belleği yeniden ölçülür (D2 yöntemiyle).
- [x] Uyarı: P2'de ~35 segmentlik validation doygunlaşabilir ([redacted: internal project]). Sınırlılık olarak yazılır.

## Çıktılar
`docs/results/ablation_trials.csv`, `ablation_selected.json`, `ablation_tables.csv`, `d1_tuned_summary.csv`, `d2_tuned.csv`; `docs/figures/ablation_*`.

## Kabul / Durdurma
- Arama kayıtlarında test alanı 0. Seçim dosyası son denemeden sonra, ilk final koşusundan önce yazıldı (zaman damgası + sha256).
- Bitince **Rapor**'u doldur, **Faz 14 için onay bekle**.

---
## Rapor
**Tarih:** 2026-12-10 · **Ön-kayıt commit'i:** `633a1b1` (`docs/reports/preregistration_phase13.md`, aramadan önce) · **Seçim dosyası sha256:** `0b5877c3…52dd`

### Yapılanlar
- **Eşit bütçe: yöntem başına K = 7 aday** (6 yöntem, 1D-ResNet dahil). c0 dondurulmuş varsayılandır ve Faz 9 `fixed`-kol koşuları yeniden kullanıldı. c6 tüm yöntemlerde aynı "band-geçiren filtre yok" adayıdır. lr = 1e-4 sabit; bu fazda lr ayarlanmadı.
  - Taslaktaki RP ızgarası (τ×RR = 9) ile sürekli RP ve filtre adayları birlikte ≤ 9 sınırına sığmıyordu. RP bu yüzden varsayılan etrafında tek değişkenli tasarlandı: τ2, τ4, RR5, RR20, sürekli, filtre yok.
  - STFT'nin aday sayısını eşitlemek için dB/doğrusal ölçekleme eklendi. Bu, NVG/HVG'deki ölçekleme ekseninin karşılığıdır.
  - 1D-ResNet: stem çekirdeği {7, 15, 31} × normalizasyon {z, max-abs}.
  - Ayrıntılar ön-kayıt §3'te.
- **Önbellek:** 30 aday × 500 PNG (`cache/p13_{method}_{cid}/clean/`), 93 s. Hiçbir aday eğitim istatistiğine bağlı değil; bu yüzden fold başına önbellek yok.
- **Arama:** 1080 yeni koşu (t = 0, `train_only`; test tensörü hiç yüklenmedi). 3 işçiyle ≈ 63 dk. Çökme, NaN ya da val F1 < 0.33 yok.
- **Seçim** (val macro-F1 → val CE → aday sırası), 180 hücre için. `ablation_trials.csv` içinde test alanı 0 (assert edildi).
  - Zaman sırası: son arama koşusu 11:06:36Z < seçim dosyası 12:52:47Z < ilk final koşusu ya da test tahmini 12:52:55Z (UTC, 2026-12-09).
- **Final (`tuned`) kol:** seçilen aday her hücrede t = 1, 2 ile yeniden eğitildi (308 koşu, ≈ 18 dk).
  - 1620 test tahmini yapıldı (tuned t = 0–2 ve tüm adayların t = 0'ı); her biri seçim hash'ini `test_pred.json`'a kaydetti.
  - Ardından seçilmeyen 926 arama checkpoint'i silindi (34.3 GiB; ön-kayıt §7). Loglar, özetler ve tahminler duruyor.
- **D2:** 42 adayın dönüşüm süresi D2 yöntemiyle yeniden ölçüldü (tek çekirdek, 10 ısınma + 100 ölçüm, eğitim yokken).
- **Testler:** 115/115 geçti (`tests/test_phase13.py` dahil: c0 ile dondurulmuş dönüşüm bit-eşit, eşit bütçe, 1D stem).

### Yeniden-eğitim gürültü tabanı (Faz 9, lr = 1e-4, 3 tohum)
| | σ_seed (tek koşu val F1) | δ (15-fold ortalama farkı) | δ (tek fold) |
|---|---|---|---|
| P3 | 0.0124 | **0.0088** | 0.034 |
| P2 | 0.0108 | **0.0078** | 0.030 |

Tek fold'luk seçim farkları çoğunlukla bu tabanın (≈ 0.03) altında. Hücre başına seçim büyük ölçüde gürültüye dayanıyor.

### Seçim kararlılığı (`ablation_stability.csv`)
En sık seçilen adayın payı P3'te 0.27–0.53, P2'de 0.27–0.40. Val F1 eşitliği olan hücrelerin payı P3'te 0.13–0.93, P2'de 0.60–1.00.

| | P3 modal (pay) | P2 modal (pay) |
|---|---|---|
| Connectogram | single 256/128 (0.40) | single 64/32 (0.27) |
| NVG | frozen (0.27) | win128 raw (0.27) |
| HVG | no filter (0.27) | frozen (0.33) |
| RP | **continuous (0.53)** | τ4 (0.27) |
| STFT | 128 linear (0.33) | 256 linear (0.40) |
| 1D-ResNet | k31 max-abs (0.27) | frozen (0.27) |

### Tek değişkenli ablasyon, P3 (15-fold ortalama Δ, c0'a göre; `ablation_tables.csv`)
Δval seçimde kullanıldı. Δtest yalnız betimseldir (t = 0) ve seçimde kullanılmadı.
- **Connectogram, tek ölçek (jump=1):** Δval +0.009 ile +0.021 (> δ). Δtest yalnız −0.003 ile +0.008. Çok ölçek ve pencere değişimi ayırt edilemez.
- **RP, sürekli:** Δval +0.017 (> δ), Δtest +0.031. Bu, tutarlı en büyük etki. RR20 ve τ4'ün val farkı ayırt edilemez; test farkları +0.017 ile +0.020. RR5 val'de daha kötü (−0.011).
- **NVG:** log ölçekleme kötüleştiriyor (Δval −0.016). Pencereli ve ham ölçekleme val'de ayırt edilemez; test farkı +0.011 ile +0.016.
- **HVG:** pencereli tasarımın üç adayı da val'de belirgin biçimde kötü (−0.026 ile −0.038). Log da kötü (−0.019).
- **STFT, doğrusal büyüklük:** Δval +0.012 (> δ, ama val F1 0.994'te doygun; adayların %67–73'ünde val F1 = 1). Δtest +0.003 ile +0.010.
- **1D-ResNet:** tüm adaylar val'de ayırt edilemez. k31 max-abs testte −0.027.
- **Filtre yok (c6):** val'de hiçbir yöntemde iyileşme yok. STFT'de −0.018 (> δ). Testte Connectogram −0.024, STFT −0.025.
- **P2:** val F1 %73–93 oranında 1.0'a doygun. HVG pencereli dışında tüm farklar δ altında.

### D1 — `tuned` ve dondurulmuş karşılaştırması (test macro-F1, 15 split-fold, tohum ortalaması)
| Yöntem | P3 frozen | P3 tuned | Δ (Holm p) | P2 frozen | P2 tuned | Δ (Holm p) |
|---|---|---|---|---|---|---|
| Connectogram | 0.942 | 0.954 | +0.012 (1.0) | 0.956 | 0.960 | +0.004 (1.0) |
| NVG | 0.907 | 0.905 | −0.001 (1.0) | 0.900 | 0.908 | +0.008 (1.0) |
| HVG | 0.916 | 0.904 | −0.012 (1.0) | 0.925 | 0.928 | +0.003 (1.0) |
| RP | 0.938 | 0.957 | +0.019 (0.41) | 0.964 | 0.972 | +0.008 (1.0) |
| STFT | 0.970 | **0.980** | +0.010 (1.0) | 0.963 | 0.971 | +0.009 (1.0) |
| 1D-ResNet | 0.963 | 0.959 | −0.004 (1.0) | 0.970 | 0.973 | +0.003 (1.0) |

- Hiçbir yöntemde ayar dondurulmuş sürümden anlamlı farklı değil (Holm, 6 yöntem). Ham p de hepsinde ≥ 0.068.
- **Karar karşılaştırması, `tuned` içinde** (ikincil; Faz 9 kararı değişmez):
  - P3: en iyi temsil RP 0.957, en iyi baseline STFT 0.980. Δ = −0.023, NB p = 0.054, Holm p = 0.29.
  - P2: RP 0.972, 1D-ResNet 0.973. Δ = −0.001, p = 0.92.
  - Anlamlı ikililer (P3, Holm): STFT > NVG (−0.075) ve 1D-ResNet > NVG (−0.054).
- **Sonuç:** Eşit bütçeli ayar, dondurulmuş sonuçların sıralamasını değiştirmedi. STFT de ayardan yararlandığı için temsil–baseline farkı P3'te yaklaşık −0.03'ten −0.023'e indi, ama baseline lehine kaldı. Dondurulmuş parametreler eşit bütçeli aramaya göre belirgin bir dezavantaj yaratmıyor.

### D2 — ayarlı sürümlerin maliyeti (`d2_tuned.csv`, tek çekirdek, medyan)
- **Connectogram tek ölçek:** 0.25–0.38 ms (frozen 0.61 ms; 0.4–0.6×).
- **RP sürekli:** 71 ms (frozen 109 ms; 0.65×). Eşik kantilini hesaplama adımı yok.
- **NVG/HVG pencereli:** daha yavaş (NVG 1.4×, HVG 2.5×).
- **STFT 128 doğrusal:** 0.21 ms (0.82×).
- **1D-ResNet max-abs:** 0.01 ms.
- Sıralama değişmedi: RP en pahalı, Connectogram ve STFT en ucuz görüntü yöntemleri.

### Sapmalar / notlar
- **Bütçe** ≤ 9 yerine eşit K = 7 alındı. RP ızgarası tam çaprazlanmadı (yukarıda). STFT'ye ölçekleme ve 1D-ResNet'e stem/normalizasyon eksenleri eklendi. Hepsi ön-kayıtta, aramadan önce sabitlendi.
- **Dirty kayıtlar:** 1388 Faz 13 koşusunun 15'i `dirty` olarak kaydedildi. Arama başladıktan sonraki ilk dakikalarda commit'lenmemiş seçim/sonuç scriptleri vardı. Eğitim kodu bu sürede değişmedi.
- **D2 kapsamı:** yalnız dönüşüm ölçüldü. 1D-ResNet stem çekirdeğinin CNN çıkarım süresine etkisi ölçülmedi.
- **Sınırlılık:** P2'de 35 segmentlik validation doygunlaşıyor (val F1 = 1 olan hücreler %60–100); seçim kararsız. P3'te de STFT ve RP-sürekli val'de doyuma yakın. Tek tohumlu arama ve hücre başına seçim, σ_seed'e göre gürültülü.

### Beklenmedik bulgular
- Sürekli RP P3'te hem val'de hem testte en tutarlı iyileşme (+0.017 / +0.031). Ön-kayıtlı bir iddia değildir; *exploratory*.
- Connectogram'da tek ölçek (jump=1) val'de çok ölçekten iyi görünüyor, ama test kazancı küçük.
- HVG için pencereli tasarım açıkça zararlı. NVG'de ise testte hafif olumlu.

### Çıktılar
- `docs/results/`: `ablation_trials.csv`, `ablation_selected.json` (+ `.sha256`), `ablation_tables.csv`, `ablation_stability.csv`, `ablation_noise_floor.json`, `d1_tuned_metrics.csv`, `d1_tuned_summary.csv`, `d1_tuned_decision.json`, `stats_ttest_d1_tuned.csv`, `d2_tuned.csv`
- `docs/figures/`: `ablation_candidates(_p2)`, `ablation_selection`, `ablation_tuned_vs_frozen` (png + pdf)
- Kod: `src/eeg02/phase13.py`, `scripts/31_p13_cache.py` … `36_p13_d2.py`, `tests/test_phase13.py`
