# Faz 14 — Yapısal kararlılık ve gürültüyle eğitim (2–3 gün)

**Durum:** TAMAMLANDI (Faz 15 onayı bekleniyor; başlatma onayı 2026-12-10: "Faz 14 uygula") · **Önkoşul:** Faz 13 raporu onaylandı + **eğitim için açık onay** (bölüm B) · **Okunacaklar:** CLAUDE.md (Sızıntı: çoğaltma yalnız eğitim fold'unda), `todo.md` §2.2 (L3, L11), `phases/phase_5.md` Rapor (bulgular), `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 10, 11

Amaç: Tartışmadaki test edilmemiş hipotezleri sınamak. (H1) 10 dB'de Healthy'ye kayma yüksek frekans içeriğinden kaynaklanıyor. (H2) Alan havuzlama NVG/HVG bilgisini siliyor. (H3) Kırılganlık temsilden mi yoksa eğitim politikasından mı geliyor?

## A. Yapısal kararlılık (eğitim yok)
- [x] **Ön-kayıt** (hipotezler, metrikler, karar kuralı) analizden önce commit'lenir.
- [x] Clean ve noisy temsil çiftleri (D3 + Faz 12 tohumlarıyla yeniden üretilebilir). Metrikler:
  - ortak: SSIM, normalize Frobenius
  - NVG/HVG: **ham graf** üzerinde edge change ratio, derece dağılımı uzaklığı
  - RP: recurrence rate farkı, ikili uyum
  - Connectogram: geçiş matrisi JS ıraksaması, nicemleme sınır geçişleri
  - STFT: log-spektrum uzaklığı
- [x] **Bant taraması:** sabit SNR'de band-limited gürültü (merkez 1–80 Hz, log aralıklı). Yapı değişimi ve ΔF1, bant merkezine karşı (H1).
- [x] Havuzlama etkisi (H2): ham graf yapı değişimi vs 224² görüntü değişimi korelasyonu.
- [x] Yapı değişimi ↔ tahmin değişimi: Spearman ρ, flip AUROC, bootstrap CI. Nedensellik iddiası yok; sonuçlar "destekleyen ilişki" düzeyinde yazılır.

## B. Gürültüyle eğitim (yalnız eğitim fold'u)
- [x] **Ön-kayıt:** eğitim gürültüsü test üreteçlerinden **farklı**: band-limited Gaussian, bant 0.5–80 Hz log-uniform, SNR U(5, 35) dB, p = 0.5. Tohum = `sha256(seg_id|epoch|fold)`, yöntemler arasında aynı.
- [x] Gürültü **yalnız eğitim fold'una**, çevrimiçi (her epoch). Val ve test temiz. Assert ile doğrulanır.
- [x] Kollar: `clean_only` (mevcut) vs `noise_aug`. Altı yöntem (Faz 9 baseline'ları dahil), P3 + P2, 3×5, t=0.
- [x] Değerlendirme: temiz + D3 AWGN + Faz 12 türleri. Temiz maliyet ve gürültüde toparlanma birlikte raporlanır. Ön-kayıtlı kural: "politika açıklıyor" vs "temsil farkı sürüyor" (H3).

## Çıktılar
`docs/results/structural_*.csv`, `noise_aware_*.csv`; `docs/figures/band_sweep.*`, `stability_vs_delta_f1.*`, `noise_aware_gain.*`.

## Kabul / Durdurma
- Clean sanity bit-bit (A). Eğitim gürültüsünün test türleri/tohumlarıyla örtüşmediği assert'le doğrulandı (B).
- Ön-kayıtlı kural sağlanmazsa mekanizma iddiası hipotez düzeyinde kalır.
- Bitince **Rapor**'u doldur, **Faz 15 için onay bekle**.

---
## Rapor
**Tarih:** 2026-12-10 · **Ön-kayıt commit'i:** `4abbb65` (`docs/reports/preregistration_phase14.md`, analizden ve eğitimden önce) · Tüm hipotezler Faz 5/9/12 sonuçları görüldükten sonra kuruldu → *exploratory*; mekanizma ifadeleri "destekleyen ilişki" düzeyinde.

### Yapılanlar
- **Kod:** `src/eeg02/phase14.py` (yapısal metrikler, SSIM, eğitim gürültüsü), `noise.py`'ye bant taraması üreteci, `train.py`'ye `_noiseaug` adlandırması ve epoch başına artırma kancası (varsayılan davranış değişmedi). Scriptler `37`–`42`. Testler: **127/127** (`tests/test_phase14.py` dahil).
- **A1 bant önbelleği:** 5 görüntü yöntemi × 8 merkez (1–80 Hz, 1 oktav) × 2 gerçekleşme × 500 segment = 40 000 PNG, 10 dB.
- **A2 bant değerlendirmesi:** Faz 9 `lr_tuned` kolu, 540 checkpoint (3 tohum), yeniden eğitim yok. Temiz etiketler `oof_pred.csv` ile aynı (fark 0).
- **A3 yapısal metrikler:** 500 segment × 83 koşul × 6 yöntem = 249 000 çift. **Sanity bit-bit:** 2500 temiz ve 20 750 gürültülü görüntü yeniden üretildi, önbellekle uyuşmazlık **0** (`structural_sanity.json`).
- **B1 gürültüyle eğitim:** 180 koşu (6 yöntem × P3/P2 × 15, t = 0, lr = 1e-4).
  - Gürültü yalnız eğitim fold'una ve çevrimiçi uygulandı; epoch başına ortalama gürültülü pay 0.500.
  - Her epoch'ta assert ile doğrulandı: gürültülü id'ler ⊆ train, val ∪ test ile kesişim yok, tohumlar test üreteçlerinin tohumlarıyla örtüşmüyor (`aug_log.json`).
  - Çökme, NaN ya da val F1 < 0.33 yok.
- **B2 değerlendirme:** `noise_aug` koşuları temiz + D3 AWGN + Faz 12 türleri (× 3 SNR × 5 gerçekleşme) üzerinde değerlendirildi. `clean_only` kolu için mevcut Faz 9 `fixed` t = 0 tahminleri kullanıldı.

### H1 — 10 dB'de Healthy'ye kayma yüksek frekanstan mı? (P3) → **DESTEKLENDİ (6/6 yöntem)**
Healthy'ye kayma oranı: non-Healthy segmentlerin Healthy diye tahmin edilme payı. Tohum ve gerçekleşmeler üzerinden ortalama alındı.

| Yöntem | Düşük bant (1–3.5 Hz) | Yüksek bant (23–80 Hz) | Temiz | Holm p |
|---|---|---|---|---|
| Connectogram | 0.035 | 0.578 | 0.037 | < 1e-4 |
| NVG | 0.037 | 0.594 | 0.042 | < 1e-4 |
| HVG | 0.035 | **0.817** | 0.043 | < 1e-4 |
| RP | 0.048 | 0.329 | 0.053 | < 1e-4 |
| STFT | 0.010 | 0.141 | 0.013 | 0.004 |
| 1D-ResNet | 0.019 | 0.350 | 0.024 | 0.004 |

- Düşük bant gürültüsü kaymayı temiz düzeyin üstüne çıkarmıyor. ΔF1 de ≤ 0.06.
- Kayıp 12 Hz'de başlıyor, 23–43 Hz'de en büyük değerine ulaşıyor (ör. HVG ΔF1 0.57, Connectogram 0.39).
- STFT ve RP 80 Hz'de kısmen toparlanıyor.
- Bu ilişki gürültünün yüksek frekanslı içeriğiyle uyumlu. Nedensellik iddia edilmez.
- P2'de (betimsel) Interictal → Ictal kayması da yüksek bantlarda artıyor.

### H2 — Alan havuzlama NVG/HVG bilgisini siliyor mu? → **DESTEKLENMEDİ**
Ham grafın kenar değişim oranı ile görüntü değişimi (1 − SSIM) arasındaki Spearman ρ, 41 500 çift üzerinden:
- NVG **0.767** [0.763, 0.772], HVG **0.786** [0.782, 0.790]. Güven aralığının üst sınırı 0.5'in üstünde.
- Referans yöntemler: RP 0.911, Connectogram 0.921, STFT 0.928.

*Exploratory not:* Havuzlama graf değişiminin **sıralamasını** koruyor, ama **büyüklüğünü** iki mertebe sıkıştırıyor. Medyan kenar değişim oranı 0.17 iken medyan 1 − SSIM yalnız 0.003 (NVG) ve 0.002 (HVG). Karşılaştırma için RP 0.053, Connectogram 0.080, STFT 0.092. Görüntü değişimiyle flip AUROC'u, ham graf değişimiyle olana yakın (NVG 0.849 / 0.858).

### Yapı ↔ tahmin (A.5, destekleyen ilişki; segment-küme bootstrap %95 CI)
- **Flip AUROC (ham yapı metriği):**
  - P3: 0.73 (STFT) ile 0.87 (HVG) arası; tüm CI'lar 0.70'in üstünde.
  - P2: 0.69 ile 0.79 arası.
- **Spearman ρ (ham yapı, Δp_true):** P3'te 0.16–0.29, P2'de 0.05–0.19. Segment düzeyinde zayıf ama CI'lar sıfırın üstünde.
- **Koşul düzeyi** (23 koşul, medyan yapı değişimi ile ΔF1, P3): ρ = 0.94 (Connectogram), 0.94 (NVG), 0.95 (HVG), 0.83 (1D), 0.75 (RP), 0.65 (STFT).

### H3 — Kırılganlık politikadan mı, temsilden mi? → **REP_DIFF_PERSISTS (P3 ve P2)**
F1_10: 10 dB'de beş gürültü türünün ve gerçekleşmelerin ortalama macro-F1'i.

| Yöntem | P3 F1_10 clean_only | P3 F1_10 noise_aug | Toparlanma (Holm p) | Temiz maliyet (Holm p) |
|---|---|---|---|---|
| Connectogram | 0.745 | 0.872 | **+0.127 (0.014)** | −0.006 (1.0) |
| NVG | 0.741 | 0.805 | **+0.064 (0.022)** | −0.006 (1.0) |
| HVG | 0.643 | 0.715 | +0.072 (0.20) | −0.021 (1.0) |
| RP | 0.788 | 0.837 | +0.049 (0.11) | +0.006 (1.0) |
| STFT | 0.848 | **0.917** | +0.069 (0.067) | −0.002 (1.0) |
| 1D-ResNet | 0.806 | 0.909 | +0.103 (0.16) | −0.002 (1.0) |

- **P3 yayılımı:** 0.205'ten 0.202'ye (oran 0.98). Friedman p (noise_aug) = 1.4e-11 → **REP_DIFF_PERSISTS**.
- **P2 yayılımı:** 0.091'den 0.100'e (oran 1.09). Friedman p = 5.7e-7 → **REP_DIFF_PERSISTS**.
- Gürültüyle eğitim her yöntemde 10 dB performansını artırdı. Temiz veride anlamlı bir bedeli olmadı.
- Yöntemler arası fark kapanmadı. P3'te sıralama STFT > 1D-ResNet > Connectogram > RP > NVG > HVG; baseline'lar önde kaldı.
- P2'de noise_aug kolunda Connectogram (0.933), RP (0.932), STFT (0.928) ve 1D-ResNet (0.919) birbirine çok yakın. Bu yakınlık için ikili test ön-kayıtta yok; betimsel olarak verildi.

### Sapmalar / notlar
- **RP recurrence rate farkı:** sabit-RR kuralı gereği her zaman ≈ 0 (raporlandı). Ön-kayıtta öngörüldüğü gibi yerine Jaccard uzaklığı ve ε değişimi kullanıldı.
- **Connectogram geçiş dağılımı:** pencere başına maksimuma bölünmüş native matristen hesaplandı (pencereler üzerinden toplam). Ham sayılar kullanılmadı.
- **Eğitim gürültüsü 80 Hz sınırı:** ön-kayıtlı kural gereği f1 80 Hz'e yakınsa f2 = 80'de kırpılıyor ve oran 1.25'in altında kalabiliyor. Bu kuralın kendi davranışı; testte belgelendi.
- **Dirty kayıtlar:** 180 `noise_aug` koşusunun 8'i `dirty` kaydedildi. Eğitim sürerken analiz scriptleri yazılıp hemen commit'lendi; eğitim kodu bu sürede değişmedi.
- **Figür yeniden üretimi:** `stability_vs_delta_f1` figürünün eksen etiketleri düzeltildi ve figür kaydedilmiş `structural_condition_level.csv`'den yeniden üretildi. Sayılar değişmedi.
- **İş akışı:** Eğitim bitişi ancak kullanıcı sorunca fark edildi (≈ 45 dk boşta). Sonuçlar etkilenmedi.

### Çıktılar
- `docs/results/`: `structural_band_runs.csv`, `structural_band_summary.csv`, `structural_band_structure.csv`, `structural_band_sanity.json`, `structural_sanity.json`, `structural_h1.csv`, `structural_h2.csv`, `structural_flip.csv`, `structural_condition_level.csv`, `noise_aware_runs.csv`, `noise_aware_summary.csv`, `noise_aware_tests.csv`, `noise_aware_decision.json`
- `docs/figures/`: `band_sweep(_p2)`, `stability_vs_delta_f1`, `noise_aware_gain` (png + pdf)
- Büyük veri (git dışında): `analysis/phase14/structural_pairs.csv.gz`, `cache/*/band*_snr10_s*`, `runs/{P}/*_noiseaug/`
