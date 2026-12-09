# Faz 12 — Renkli gürültü ve artefakt dayanıklılığı (D3 genişlemesi) (1–2 gün)

**Durum:** TAMAMLANDI (Faz 13 onaylandı 2026-12-09; başlatma onayı 2026-12-09: "uygula") · **Önkoşul:** Faz 11 raporu onaylandı + **açık onay** (protokol genişlemesi: yeni gürültü türleri) · **Okunacaklar:** CLAUDE.md (Deney D3, Sızıntı), `todo.md` §2.2 (L11), `phases/phase_5.md`, `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 2

**Modeller yeniden eğitilmez.** D1 checkpoint'leri ve Faz 9 baseline checkpoint'leri (6 yöntem) kullanılır. Gürültü **yalnız test segmentlerine**, **ham sinyale** eklenir; ardından aynı ön işleme ve temsil zinciri.

## Görevler
- [x] **Ön-kayıt:** tür tanımları, şiddet politikası, tohum kuralı ve analiz `docs/reports/preregistration_phase12.md`'ye yazılır ve sonuçtan önce commit'lenir.
- [x] `src/eeg02/noise.py` genişlemesi ([redacted: internal project] `src/eegbench/q1/artifacts.py` referans alınır, birebir kopyalanmaz, test edilir):
  - **pink (1/f)** gürültü
  - **50 Hz şebeke** girişimi (sinüs + rastgele faz; fs = 173.61 Hz'de temsil FFT ile doğrulanır)
  - **EMG-benzeri** (band-limited 20–80 Hz, genlik zarflı patlamalar)
  - **EOG-benzeri** (< 4 Hz, düşük frekanslı geçici dalgalar)
  
  Şiddet: örnek başına SNR ∈ {30, 20, 10 dB} (D3 ile aynı tanım). 5 gerçekleşme. Tohum = `sha256(seg_id|type)` + s. Sentetik artefaktlar makalede "-like" diye adlandırılır, gerçek fizyolojik artefakt diye sunulmaz.
- [x] Assert: gürültülü seg_id ⊆ fold test listesi. Ölçülen SNR ±0.1 dB. Clean = D1 OOF bit-bit.
- [x] Önbellek: `cache/{method}/{type}_snr{x}_s{s}/` (resumable). Disk tahmini önce raporlanır.
- [x] Metrikler: Macro-F1, Ictal Recall, ΔF1, göreli kayıp, Brier/ECE. Tür × SNR × yöntem.
- [x] İstatistik: tür × SNR başına Nadeau-Bengio + Holm ve bootstrap CI. Temsil–baseline çiftleri ayrı aile olarak raporlanır.
- [x] Figürler: tür × yöntem SNR–F1 ızgarası; bir iktal segment için tür × temsil görsel ızgarası.

## Çıktılar
`docs/results/d3c_noise*.csv`, `stats_ttest_d3c.csv`, `docs/figures/d3c_*`.

## Kabul / Durdurma
- Clean sanity bit-bit. SNR toleransı içinde. Gürültü yalnız testte.
- Faz 9 Senaryo B/C açısından yeni bir eksen bulunursa bu **ön-kayıtlı** analizden geliyorsa birincil, değilse *exploratory* olarak raporlanır.
- Bitince **Rapor**'u doldur, **Faz 13 için onay bekle**.

---
## Rapor

**Tarih:** 2026-12-09 · **Dal:** `phase-12` → `main` · **Ön-kayıt:** `docs/reports/preregistration_phase12.md`, commit `6deefee` (önbellek ve tahminlerden önce). Eğitim yapılmadı. Faz 9 ızgarasının dondurulmuş checkpoint'leri kullanıldı: 6 yöntem × 2 kol × P3/P2 × 15 split-fold × 3 tohum = 1080 koşu, 973 benzersiz dizin. Değerlendirme commit'i `d7ad900` (temiz çalışma ağacı).

### Yapılanlar
- **Kod:**
  - `src/eeg02/noise.py`: `pink`, `powerline`, `emg_like`, `eog_like`; tam SNR ölçekleme; `type_seed = sha256("seg_id|type")[:4] + s`; `type_subdir`/`parse_subdir`. [redacted: internal project] `artifacts.py` referans alındı ama kopyalanmadı. Farklar: EMG bandı 20–80 Hz; EOG < 4 Hz alçak geçirenle sınırlı; P_x = mean(x²) (D3 tanımı); tohum SNR ve fold'dan bağımsız.
  - `train.load_signal_inputs` artık türlü alt dizinleri tanıyor; AWGN yolu bit-bit değişmedi (test ediliyor).
  - Scriptler: `scripts/27_p12_noise_cache.py` (`--estimate` ile disk tahmini), `28_p12_d3c_eval.py`, `29_p12_stats.py`, `30_p12_figures.py`.
- **Testler:** `tests/test_noise.py` +23 test. Kapsananlar: tam SNR, tohum kuralı, SNR'ler arası ortak rastgele sayılar, 50 Hz FFT tepe değeri, EMG bant payı > %95, EOG < 4 Hz payı > %99, pink eğimi ≈ −1, alt dizin dönüşümü, AWGN değişmezliği. `pytest tests/` 99/99, `12_check_numbers.py` 165/165.
- **Önbellek:**
  - Disk tahmini önceden raporlandı: 4.78 GB. Gerçek kullanım ≈ 4.8 GB; 300 dizin × 500 PNG; 15 dk.
  - Assert'ler geçti: tüm noisy segmentlerde |ölçülen SNR − hedef| ≤ 3.6e-15 dB; 50 Hz tepe değeri 5 gerçekleşmede de 50.015 Hz (bin genişliği 0.042 Hz).
- **Değerlendirme:** 973 koşu × 61 koşul (temiz + 4 tür × 3 SNR × 5 gerçekleşme), 28 dk.
  - Her koşuda noisy seg_id ⊆ fold test listesi olduğu assert edildi.
  - Temiz koşul D1b ile karşılaştırıldı: etiket farkı 0, metrik farkı ≤ 2.2e-16. Olasılıklar bit-bit aynı değil (0/973); en büyük |Δp| 3.0e-8. Bu, Faz 5/9 ile aynı float32/CSV yuvarlaması. Kabul ölçütündeki "bit-bit", Faz 9'daki gibi etiket ve metrik düzeyinde karşılandı.

### Ana sonuçlar (P3, `lr_tuned`, macro-F1; 15 split-fold ortalaması)
| Tür / SNR | Connectogram | NVG | HVG | RP | STFT | 1D-ResNet |
|---|---|---|---|---|---|---|
| Temiz | 0.948 | 0.908 | 0.917 | 0.941 | **0.980** | 0.965 |
| Pink 20 / 10 | 0.944 / 0.891 | 0.895 / 0.816 | 0.892 / 0.706 | 0.939 / 0.894 | 0.937 / 0.738 | **0.964 / 0.921** |
| 50 Hz 20 / 10 | 0.913 / 0.439 | 0.842 / 0.451 | 0.729 / 0.300 | 0.924 / 0.586 | 0.760 / **0.772** | **0.934** / 0.595 |
| EMG-like 20 / 10 | 0.941 / 0.857 | 0.902 / 0.887 | 0.905 / 0.882 | 0.919 / 0.870 | **0.973 / 0.956** | 0.961 / 0.879 |
| EOG-like 20 / 10 | 0.948 / 0.930 | 0.906 / 0.887 | 0.909 / 0.894 | 0.943 / 0.934 | **0.980 / 0.979** | 0.965 / 0.962 |
| (AWGN ref.) 20 / 10 | 0.932 / 0.606 | 0.871 / 0.557 | 0.820 / 0.365 | 0.933 / **0.774** | 0.823 / 0.669 | **0.953** / 0.731 |

Tam tablolar `d3c_noise_summary.csv` dosyasında: ictal recall, ΔF1, göreli kayıp, Brier/ECE, P2 ve `fixed` kolu.

### Ön-kayıtlı karar kuralı (§7): **hiçbir türde sağlanmadı**
Kural: bir temsil, 20 veya 10 dB'de her iki baseline'ı da Family R içinde Holm p < 0.05 ve pozitif farkla geçmeli (`d3c_decision.json`). Türlere göre:
- **Pink:** 10 dB'de Connectogram − STFT = +0.153 ve RP − STFT = +0.156 (Holm p = 0.063 / 0.066; bootstrap CI [0.14, 0.17]). Ancak 1D-ResNet ikisinden de yüksek: −0.030 / −0.027.
- **50 Hz:** 20 dB'de Connectogram ve RP, STFT'yi geçiyor: +0.153 / +0.164, hücre içi Holm p = 0.046. 96 testlik düzeltmede anlamlılık kalmıyor (p = 0.31 / 0.32). 1D-ResNet'e karşı fark yok: −0.022 / −0.011. 10 dB'de tablo tersine dönüyor: STFT en iyi; tüm temsiller STFT'nin gerisinde (Connectogram, NVG, HVG için Holm anlamlı).
- **EMG-like ve EOG-like:** baseline'lar önde. Temsil − baseline farklarının hepsi negatif ve çoğu Holm ile anlamlı. EOG-like neredeyse etkisiz: en büyük göreli kayıp %2.4.

**Sonuç:** Faz 9'daki senaryo C değişmedi. Ön-kayıtlı analiz, renkli gürültü ve artefakt-benzeri bozulmalarda temsiller için bir gürültü ekseni avantajı göstermedi.

### İkincil ve tanımlayıcı gözlemler (karar kuralının dışında; hipotez üretir)
- **Baseline'ların zayıf noktaları türe bağlı.**
  - STFT, pink ve AWGN'de keskin düşüyor; 50 Hz'de 30 dB'de bile düşüyor (0.837). Spektrogramda belirgin bir çizgi oluşuyor. Bu düşüş monoton değil: 0.837 → 0.760 → 0.772.
  - 1D-ResNet 50 Hz 10 dB'de çöküyor (0.595), ama pink ve AWGN'de en dayanıklı yöntemlerden.
  - Tek bir baseline'ı geçmek mümkün; ikisini birden geçmek değil. Faz 9'daki örüntü burada da sürüyor.
- **Ictal recall (ikincil metrik, Family R):**
  - P3 `lr_tuned`: RP − 1D-ResNet = +0.58 (50 Hz, 10 dB; Holm p = 0.0002, 96 testlik düzeltmede p = 0.003).
  - Connectogram ve RP, STFT'yi 50 Hz 20 dB ve pink 10 dB'de iktal duyarlılıkta anlamlı geçiyor.
  - Bu farklar macro-F1'e yansımıyor: graf temsilleri bozulma altında tahminleri iktal sınıfı yerine Healthy'ye kaydırıyor (Faz 11).
- **`fixed` kolu (lr = 1e-4) ve P2:**
  - `fixed` P3'te pink 10 dB: Connectogram ve RP, STFT'yi +0.23 farkla geçiyor; 96 testlik düzeltmeden sonra da anlamlı.
  - P2'de iki kolda da pink 10 dB'de temsiller STFT'nin önünde.
  - Hiçbir hücrede 1D-ResNet geçilemiyor.
- **Kalibrasyon (ECE, P3 `lr_tuned`):** 50 Hz 10 dB'de graf temsillerinde ECE 0.30–0.55 (aşırı güven). STFT'de 0.150, 1D-ResNet'te 0.246. EMG-like ve EOG-like'ta tüm yöntemlerde ECE ≤ 0.10.
- **Bant geçiren filtre sonrası SNR (`d3c_snr_check.csv`):** P_x, D3 tanımı gereği DC'yi içerdiği için, bant içi bozulmalarda (50 Hz, EMG) etkin SNR hedefin ortalama ~1.2 dB altında; bazı segmentlerde 13 dB'ye kadar altında. Pink ve EOG'un düşük frekanslı kısmı 0.5 Hz yüksek geçirenle kısmen siliniyor; bu türlerde etkin SNR hedefin ~1–2 dB üstünde. Makalede SNR'nin ham sinyal üzerinden tanımlandığı açıkça yazılmalı.

### Sapmalar
1. "Clean = D1 OOF bit-bit" ölçütü olasılık düzeyinde değil, etiket ve metrik düzeyinde karşılandı (|Δp| ≤ 3e-8). Faz 5 ve Faz 9'daki gerekçe aynı.
2. Faz dosyası "D1 checkpoint'leri + Faz 9 baseline checkpoint'leri" diyor. Uygulamada D3b ile aynı küme kullanıldı: Faz 9'un 973 benzersiz dizini (iki kol). D1 checkpoint'leri bu kümenin içinde (lr = 1e-4, t = 0). Ön-kayıt §1'de böyle tanımlandı.
3. İstatistik scriptinin logu tamponlu olduğu için koşu sırasında ara ilerleme satırı vermedi. Sonuçlar bundan etkilenmez.

### Çıktılar
- `docs/results/`: `d3c_noise_runs.csv`, `d3c_noise.csv`, `d3c_noise_summary.csv`, `d3c_snr_check.csv`, `d3c_sanity.json`, `stats_ttest_d3c.csv` (1440 satır; Family R/W, hücre içi Holm + 96 testlik Holm), `stats_bootstrap_d3c.csv`, `d3c_decision.json`
- `docs/figures/`: `d3c_snr_f1_grid`, `d3c_snr_f1_grid_p2`, `d3c_rep_grid` (S001, 10 dB, s = 0); png + pdf, 300 dpi
- Veri kökü: `cache/{connectogram,nvg,hvg,rp,stft}/{type}_snr{x}_s{s}/`, `cache/d3c_manifest.json`, `runs/.../d3c_pred.csv`, `logs/p12_*.log`

### Faz 16'ya devredilenler
- Methods: dört türün tanımı ve "-like" adlandırması; SNR'nin ham sinyalde ve DC dahil tanımlandığı.
- Results: tür × SNR tablosu ve `d3c_snr_f1_grid`.
- Discussion: türe bağlı kırılganlık profilleri (STFT/pink-50 Hz, 1D-ResNet/50 Hz) ve "tek baseline'ı geçmek ≠ avantaj" ayrımı.
- Limitations: sentetik artefaktlar; intrakraniyal kayıtlarda EOG'un fizyolojik olarak anlamsız olması; notch filtresi yok.
