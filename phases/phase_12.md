# Faz 12 — Renkli gürültü ve artefakt dayanıklılığı (D3 genişlemesi) (1–2 gün)

**Durum:** DEVAM EDİYOR (kullanıcı onayı 2026-12-09: "uygula") · **Önkoşul:** Faz 11 raporu onaylandı + **açık onay** (protokol genişlemesi: yeni gürültü türleri) · **Okunacaklar:** CLAUDE.md (Deney D3, Sızıntı), `todo.md` §2.2 (L11), `phases/phase_5.md`, `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 2

**Modeller yeniden eğitilmez.** D1 checkpoint'leri ve Faz 9 baseline checkpoint'leri (6 yöntem) kullanılır. Gürültü **yalnız test segmentlerine**, **ham sinyale** eklenir; ardından aynı ön işleme ve temsil zinciri.

## Görevler
- [x] **Ön-kayıt:** tür tanımları, şiddet politikası, tohum kuralı ve analiz `docs/reports/preregistration_phase12.md`'ye yazılır ve sonuçtan önce commit'lenir.
- [x] `src/eeg02/noise.py` genişlemesi ([redacted: internal project] `src/eegbench/q1/artifacts.py` referans alınır, birebir kopyalanmaz, test edilir):
  - **pink (1/f)** gürültü
  - **50 Hz şebeke** girişimi (sinüs + rastgele faz; fs = 173.61 Hz'de temsil FFT ile doğrulanır)
  - **EMG-benzeri** (band-limited 20–80 Hz, genlik zarflı patlamalar)
  - **EOG-benzeri** (< 4 Hz, düşük frekanslı geçici dalgalar)
  
  Şiddet: örnek başına SNR ∈ {30, 20, 10 dB} (D3 ile aynı tanım). 5 gerçekleşme. Tohum = `sha256(seg_id|type)` + s. Sentetik artefaktlar makalede "-like" diye adlandırılır, gerçek fizyolojik artefakt diye sunulmaz.
- [ ] Assert: gürültülü seg_id ⊆ fold test listesi. Ölçülen SNR ±0.1 dB. Clean = D1 OOF bit-bit.
- [x] Önbellek: `cache/{method}/{type}_snr{x}_s{s}/` (resumable). Disk tahmini önce raporlanır.
- [ ] Metrikler: Macro-F1, Ictal Recall, ΔF1, göreli kayıp, Brier/ECE. Tür × SNR × yöntem.
- [ ] İstatistik: tür × SNR başına Nadeau-Bengio + Holm ve bootstrap CI. Temsil–baseline çiftleri ayrı aile olarak raporlanır.
- [ ] Figürler: tür × yöntem SNR–F1 ızgarası; bir iktal segment için tür × temsil görsel ızgarası.

## Çıktılar
`docs/results/d3c_noise*.csv`, `stats_ttest_d3c.csv`, `docs/figures/d3c_*`.

## Kabul / Durdurma
- Clean sanity bit-bit. SNR toleransı içinde. Gürültü yalnız testte.
- Faz 9 Senaryo B/C açısından yeni bir eksen bulunursa bu **ön-kayıtlı** analizden geliyorsa birincil, değilse *exploratory* olarak raporlanır.
- Bitince **Rapor**'u doldur, **Faz 13 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulacak.)_
