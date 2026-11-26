# Faz 3 — Temiz önbellek + D2 dönüşüm benchmark'ı (~0.5 gün)

**Durum:** BEKLEMEDE · **Önkoşul:** Faz 2 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Deney D2), `todo.md` §2.2 (L2)

## Görevler
- [ ] `scripts/03_cache.py`: her yöntem için tüm segmentlerin temiz temsilini `cache/{method}/clean/` altına üret (PNG/uint8; `seg_id` ile adlandır). Resumable: var olanı atla. Not: önbellek bölmeden bağımsız, örnek başı üretilir; RP τ eğitim fold'una bağlıysa τ'yu fold bazında önbellekle.
- [ ] `src/eeg02/bench.py` — **tek çekirdek CPU** (`OMP_NUM_THREADS=1`), `time.perf_counter_ns`, 10 ısınma + 100 ölçüm, medyan + IQR. Yöntem başına:
  1. sinyal → graf/matris (ms/segment)
  2. matris → 224×224 (ms/segment) ve 1+2 toplamı
  3. ham temsil bellek boyutu ve tepe RAM (`tracemalloc`)
  4. 224×224 PNG disk boyutu (ort. KB) ve veri seti toplamı (MB)
- [ ] Teorik karmaşıklık tablosu: HVG O(N), NVG O(N log N) ort./O(N²) en kötü, RP O(N²·m), Connectogram ≈ O(N·w·|jump|) (**kendi koddan teyit et**).
- [ ] Uygulama dili farkını (ts2vg C vs Python) raporla.
- [ ] Çıktılar: `results/d2_transform.csv`, log-ölçekli çubuk grafik (`figures/`).
- (Eğitim süresi ve inference ölçümleri Faz 4 sonunda yapılır.)

## Kabul / Durdurma
- Önbellek tüm 500 segment × 4 yöntem tam; boyutlar beklenen. Hata/NaN görüntü varsa **dur ve bildir**.
- Bitince **Rapor**'u doldur, özetle, **Faz 4 için onay bekle** (D = 120 eğitim, GPU harcar).

---
## Rapor
_(Faz bitince doldurulur.)_
