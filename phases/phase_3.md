# Faz 3 — Temiz önbellek + D2 dönüşüm benchmark'ı (~0.5 gün)

**Durum:** TAMAMLANDI — Faz 4 onayı bekleniyor · **Önkoşul:** Faz 2 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Deney D2), `todo.md` §2.2 (L2)

## Görevler
- [x] `scripts/03_cache.py`: her yöntem için tüm segmentlerin temiz temsilini `cache/{method}/clean/` altına üret (PNG/uint8; `seg_id` ile adlandır). Resumable: var olanı atla. Not: önbellek bölmeden bağımsız, örnek başı üretilir; RP τ eğitim fold'una bağlıysa τ'yu fold bazında önbellekle.
- [x] `src/eeg02/bench.py` — **tek çekirdek CPU** (`OMP_NUM_THREADS=1`), `time.perf_counter_ns`, 10 ısınma + 100 ölçüm, medyan + IQR. Yöntem başına:
  1. sinyal → graf/matris (ms/segment)
  2. matris → 224×224 (ms/segment) ve 1+2 toplamı
  3. ham temsil bellek boyutu ve tepe RAM (`tracemalloc`)
  4. 224×224 PNG disk boyutu (ort. KB) ve veri seti toplamı (MB)
- [x] Teorik karmaşıklık tablosu: HVG O(N), NVG O(N log N) ort./O(N²) en kötü, RP O(N²·m), Connectogram ≈ O(N·w·|jump|) (**kendi koddan teyit et**).
- [x] Uygulama dili farkını (ts2vg C vs Python) raporla.
- [x] Çıktılar: `results/d2_transform.csv`, log-ölçekli çubuk grafik (`figures/`).
- (Eğitim süresi ve inference ölçümleri Faz 4 sonunda yapılır.)

## Kabul / Durdurma
- Önbellek tüm 500 segment × 4 yöntem tam; boyutlar beklenen. Hata/NaN görüntü varsa **dur ve bildir**.
- Bitince **Rapor**'u doldur, özetle, **Faz 4 için onay bekle** (D = 120 eğitim, GPU harcar).

---
## Rapor
**Tarih:** 2026-11-26 · **Sonuç:** Faz 3 tamamlandı. Önbellek 4 yöntem × 500 segment = **2000/2000 PNG**, hata/NaN/boş görüntü yok.

### Yapılanlar
- `scripts/03_cache.py` (resumable, 6 işçi, her işçi tek iş parçacığı): `cache/{method}/clean/{seg_id}.png`, 224×224×3 uint8 RGB. RP τ=1 a priori olduğundan fold bazlı önbellek gerekmedi (önbellek bölmeden bağımsız). Script şekil/dtype/boş-görüntü/NaN kontrolü yapar, hatada çıkar.
- `src/eeg02/bench.py` + `scripts/03b_bench.py`: tek çekirdek (`sched_setaffinity` + `OMP_NUM_THREADS=1` + threadpoolctl), `perf_counter_ns`, 10 ısınma + 100 ölçüm, medyan + IQR. Ölçüm segmentleri a priori: her 5. segment (sınıf dengeli, 100 adet); ısınma: indeks 2,7,…,47. Ön işleme (bant geçiren) süreye dahil değil (yöntemden bağımsız).
- Çıktılar (`/mnt/data/datasets/eeg02/`): `results/d2_transform.csv`, `results/d2_impl_language.json`, `figures/d2_transform.{png,pdf}` (log ölçek, 300 dpi).

### D2 sonuçları (ms/segment, medyan [IQR])
| Yöntem | 1) sinyal→graf/matris | 2) matris→224² | Toplam | Ham bellek (yerel) | Ham (yoğun, 1 B/hücre) | Tepe RAM (tracemalloc) | PNG ort. | PNG toplam (500) |
|---|---|---|---|---|---|---|---|---|
| Connectogram | 0.254 [0.011] | 0.346 [0.013] | **0.600 [0.023]** | 47 KB (uint8 256×63×3) | 47 KB | 3.8 MB | 23.9 KB | 11.7 MB |
| NVG | 5.44 [2.09] | 0.439 [0.053] | **5.87 [2.14]** | 0.58 MB (seyrek CSR, 49 598 nnz) | 16.0 MB | 4.0 MB* | 6.1 KB | 3.0 MB |
| HVG | 1.46 [0.047] | 0.310 [0.014] | **1.78 [0.057]** | 0.20 MB (seyrek CSR, 16 294 nnz) | 16.0 MB | 1.5 MB* | 3.8 KB | 1.8 MB |
| RP | 91.4 [13.8] | 8.41 [0.26] | **99.9 [13.7]** | 16.0 MB (bool 4094², 1.68 M nnz) | 16.0 MB | 144 MB | 75.7 KB | 37.0 MB |

Kaynak: `results/d2_transform.csv`. Karşılaştırma için: ham yoğun temsil hepsinde 224×224×3 uint8 = 147 KB'tan büyüktür (NVG/HVG/RP ≈ 16 MB, ~110×).
\* `tracemalloc` ts2vg'nin C tarafı tahsislerini görmez; NVG/HVG tepe RAM'i yalnız Python/NumPy/SciPy tarafını kapsar (seyrek matris + havuzlama), ts2vg'nin dahili kenar listesi hariç. Bu bir ölçüm sınırıdır; makalede dipnot gerekir.

### Teorik karmaşıklık (kodla teyit edildi; N=4096, K=N−(m−1)τ)
| Yöntem | Aşama 1 | Kodda gerekçe |
|---|---|---|
| HVG | O(N) | ts2vg C yığın tabanlı tarama; ölçülen kenar ≈ 4 / düğüm (8 147 yönsüz kenar) |
| NVG | O(N log N) ort. / O(N²) en kötü | ts2vg böl-ve-yönet; 24 799 kenar |
| RP | O(K²·m) zaman, O(K²) bellek | `pdist` + `cdist` K² uzaklık, `np.quantile` O(K²), havuzlama (224×K)·(K×K)·(K×224) yoğun çarpım |
| Connectogram | O(N·ws·win/(hop·jump)) ≈ **O(N)** (pencere sayısı N/hop, her biri win/jump düğüm × ws geçiş + scale² bincount/maks) | `todo.md`'deki "≈ O(N·w·|jump|)" ifadesi gevşektir: kodda jump alt-örneklemeyi *azaltır* (win/jump), çarpmaz; tüm sabitler (win=128, ws=2, scale²=256) küçüktür. Aşama 2: 256×63 → 224², O(224·63·256) |

Ölçülen sıra karmaşıklıklarla uyumlu: RP ≫ NVG > HVG > Connectogram. (Değişken N ile ampirik ölçekleme çalıştırılmadı; `transform` N=4096'ya sabit.)

### Uygulama dili farkı
Connectogram ve RP saf Python değil: NumPy/SciPy (C/BLAS) vektörizasyonu ile; NVG/HVG ts2vg'nin **C/Cython** çekirdeğiyle. Saf-NumPy NVG referansı (O(N²), satır başına vektörize, 5 segment): **61.7 ms** vs ts2vg **4.87 ms** (≈12.7×); kenar kümeleri 5/5 segmentte birebir aynı (`results/d2_impl_language.json`). Yani NVG'nin mutlak süresi uygulamaya bağlıdır; saf-NumPy ile bile RP'den hızlı, fakat ts2vg avantajı ~1 büyüklük mertebesidir. Düz Python döngüsü (ts2vg'siz) ölçülmedi (O(N²) ~ dakikalar). Makalede süreler "optimize kütüphane uygulaması" olarak etiketlenmeli.

### Bulgular / notlar
- RP hem en yavaş (~100 ms) hem en büyük bellek (~144 MB tepe) hem de en büyük PNG (75.7 KB); Connectogram >150× daha hızlı ve 40× daha az tepe RAM, ancak PNG'si NVG/HVG'den büyük (daha dolu, 3 kanallı farklı içerik).
- NVG IQR'ı geniş (2.1 ms): kenar sayısına/sinyale bağlı (sınıfa göre değişen tepe yapısı); makul.
- Sapma yok; protokol değişmedi. `pytest tests`: değişmedi (bench için yeni test yazılmadı).
- Eğitim süresi ve inference ölçümleri Faz 4 sonunda yapılacak (plana göre).

**Faz 4 için açık onay bekleniyor** (D1: 120 eğitim, GPU harcar).
