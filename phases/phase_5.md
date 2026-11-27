# Faz 5 — Deney 3: gürültü dayanıklılığı (~1 gün)

**Durum:** TAMAMLANDI — Faz 6 onayı bekleniyor · **Önkoşul:** Faz 4 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Deney D3), `todo.md` §2.2 (L11)

**Modeller yeniden eğitilmez**; Faz 4 checkpoint'leri kullanılır.

## Görevler
- [x] `src/eeg02/noise.py`: örnek başına SNR ile beyaz Gaussian, `σ² = P_signal / 10^(SNR/10)`; SNR ∈ {temiz, 30, 20, 10 dB}; **5 gerçekleşme** (tohum = seg_id hash + s). Gürültü **ham sinyale**, sonra aynı ön işleme ve temsil zinciri.
- [x] **Yalnızca test segmentlerine** ekle (fold'un test listesi); dört yöntem **aynı** gürültü örneklerini görür. Assert: gürültü eklenen seg_id ⊆ test seg_id; eğitim/val'e gürültü yok.
- [x] Gürültülü önbellek: `cache/{method}/{snr30,snr20,snr10_s{seed}}/` (resumable).
- [x] Her fold checkpoint'i ile her SNR × gerçekleşme için değerlendirme; Accuracy, Macro-F1, Ictal Recall; gerçekleşmeler ortalanır → `results/d3_noise.csv`.
- [x] ΔF1 = F1(temiz) − F1(SNR); bozulma eğrisi altı alan.
- [x] Şekiller: SNR–Macro-F1 (4 yöntem, hata çubuklu, P3 ve P2 yan yana); bir ictal segmentin dört SNR × dört temsil görsel ızgarası.
- [x] ~~(Opsiyonel, ana protokolden ayrı) eğitim-zamanı gürültü çoğaltması ablasyonu — yalnız onayla.~~ → onay verilmediği için **çalıştırılmadı**.

## Kabul / Durdurma
- Temiz (SNR=∞) sonuçlar Faz 4 ile birebir tutarlı (sanity). Tutarsızsa **dur ve bildir**.
- Bitince **Rapor**'u doldur, özetle, **Faz 6 için onay bekle**.

---
## Rapor
**Tarih:** 2026-11-27 · **Sonuç:** 120 checkpoint × 16 koşul (temiz + 3 SNR × 5 gerçekleşme) değerlendirildi; model yeniden eğitilmedi. Önbellek 223 s, değerlendirme ~1 dk.

### Yapılanlar
- `src/eeg02/noise.py`: `σ² = mean(x_raw²)/10^(SNR/10)`, ham kırpılmış sinyale; tohum = `sha256(seg_id)[:4] + s` (protokoldeki gibi SNR'den bağımsız → seviyeler aynı birim-varyanslı çekilişi paylaşır; yöntemler ve fold'lar arasında ortak rastgele sayılar). Ardından aynı 0.5–85 Hz bant geçiren + temsil zinciri. `tests/test_noise.py` (ampirik SNR ±0.3 dB, determinizm, sızıntı assert'i).
- `scripts/06_noise_cache.py`: `cache/{method}/snr{30,20,10}_s{0..4}/` — 60 dizin × 500 PNG (her segment her tekrarda tam bir kez test'tedir, bu yüzden test birleşimi = 500); `cache/noise_manifest.json`.
- `scripts/07_d3_eval.py`: fold başına `assert_no_leak` + `assert_noise_only_test` (yalnız o fold'un test listesi için gürültülü görüntü yüklenir; eğitim/val'e gürültü yok). Tahminler `runs/.../d3_pred.csv` (resumable).
- Çıktılar (`results/`): `d3_noise_runs.csv` (koşu × SNR × gerçekleşme), `d3_noise.csv` (gerçekleşmeler ortalanmış + ΔF1/ΔAcc/ΔIctalRecall), `d3_noise_summary.csv` (15 koşu ort./std), `d3_noise_auc.csv`, `d3_sanity.json`. Şekiller: `figures/d3_snr_f1.{png,pdf}`, `figures/d3_noise_grid.{png,pdf}` (S001, a priori kural, gerçekleşme 0).

### Sanity (kabul kriteri)
Temiz tahminler Faz 4 ile **birebir**: 120 koşuda 0 etiket farkı, max |Δolasılık| = 3.0e-8, D1 metrik farkı ≤ 1.1e-16. Commit `450169e`, dirty=False.

### Macro-F1 (15 koşu ort. ± std; gerçekleşmeler ortalanmış)
**P3**
| Yöntem | Temiz | 30 dB | 20 dB | 10 dB | ΔF1 (10 dB) | AUC_F1 |
|---|---|---|---|---|---|---|
| Connectogram | 0.948 ± 0.018 | 0.945 ± 0.020 | 0.933 ± 0.024 | 0.581 ± 0.072 | 0.367 | 0.881 ± 0.021 |
| NVG | 0.905 ± 0.028 | 0.905 ± 0.031 | 0.885 ± 0.031 | 0.593 ± 0.057 | 0.312 | 0.846 ± 0.027 |
| HVG | 0.923 ± 0.031 | 0.910 ± 0.033 | 0.834 ± 0.048 | 0.382 ± 0.058 | 0.541 | 0.799 ± 0.029 |
| RP | 0.929 ± 0.024 | 0.930 ± 0.025 | 0.922 ± 0.027 | 0.763 ± 0.053 | 0.167 | 0.899 ± 0.027 |

**P2**
| Yöntem | Temiz | 30 dB | 20 dB | 10 dB | ΔF1 (10 dB) | AUC_F1 |
|---|---|---|---|---|---|---|
| Connectogram | 0.959 ± 0.029 | 0.958 ± 0.027 | 0.949 ± 0.030 | 0.878 ± 0.066 | 0.082 | 0.942 ± 0.032 |
| NVG | 0.885 ± 0.063 | 0.865 ± 0.056 | 0.861 ± 0.042 | 0.784 ± 0.083 | 0.101 | 0.853 ± 0.042 |
| HVG | 0.911 ± 0.040 | 0.899 ± 0.038 | 0.873 ± 0.038 | 0.758 ± 0.102 | 0.153 | 0.869 ± 0.034 |
| RP | 0.967 ± 0.021 | 0.967 ± 0.025 | 0.964 ± 0.024 | 0.901 ± 0.046 | 0.067 | 0.955 ± 0.025 |

AUC_F1: Macro-F1'in sıralı SNR eksenindeki (10, 20, 30 dB, temiz; eşit aralıklı) trapez alanı, [0,1]'e normalize. ΔF1 alanı ve göreli AUC (AUC_F1 / F1_temiz) `d3_noise_auc.csv` içinde (P3 göreli: RP 0.967, NVG 0.935, Connectogram 0.929, HVG 0.865). Accuracy ve Ictal Recall `d3_noise_summary.csv` içinde. Gerçekleşmeler arası F1 std'si küçük (P3: 30/20/10 dB'de 0.010/0.015/0.026).

### Bulgular / notlar
- 30 dB'de tüm yöntemler pratikte etkilenmiyor; 20 dB'de yalnız HVG belirgin düşüyor (P3 ΔF1 0.09). 10 dB'de P3'te ciddi çöküş: RP en dayanıklı (0.76), Connectogram ve NVG ~0.58–0.59, HVG 0.38.
- **Beklenmedik:** P3, 10 dB'de hatalar sistematik olarak **Healthy** sınıfına kayıyor (OOF birleşik satır-normalize karışıklık: Interictal→Healthy Connectogram 0.70, NVG 0.67, HVG 0.97, RP 0.50; Ictal→Healthy Connectogram 0.47, HVG 0.66, RP 0.09). Beyaz gürültü yüksek-frekans içeriğini artırarak segmentleri Z/O (yüzey, gözler açık/kapalı) kayıtlarına benzetiyor olabilir; makalede kalibrasyon/dağılım kayması olarak tartışılmalı, nedeni burada test edilmedi.
- P2'de 10 dB'de Ictal Recall artıyor (ör. NVG 0.78→0.87, HVG 0.82→0.86): gürültü tahminleri Ictal yönüne itiyor; F1 düşüşü özgüllük kaybından.
- Farkların anlamlılığı Faz 6'da test edilecek; burada iddia edilmiyor. Hiçbir ayar test verisine bakılarak yapılmadı.
- Sapmalar: yok. Opsiyonel eğitim-zamanı gürültü ablasyonu çalıştırılmadı (onay yok).

**Faz 6 için açık onay bekleniyor.**
