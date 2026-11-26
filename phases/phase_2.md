# Faz 2 — Dört temsil + birim testleri (~2 gün)

**Durum:** TAMAMLANDI — Faz 3 onayı bekleniyor · **Önkoşul:** Faz 1 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Temsiller), `todo.md` §2.2 (L5, L6, L10a)

## Arayüz
`src/eeg02/reps/<method>.py` → `transform(x: float[4096]) -> uint8[224,224,3]`; ham (yeniden boyutlandırılmamış) çıktı boyutu loglanır. Yeniden boyutlandırma: alan (area) interpolasyonu.

## Görevler
- [x] **Connectogram** (Türker & Aksu 2022; bildiri Tablo 1): bit-depth=4 (16×16), windowSize=2, jump=[1,3,5]→R,G,B, neighDiffThreshold=-1, winLength=128, hopLength=64, min-max [0,1]; doğal boyut ≈ 256×63×3 → 224×224. Mevcut kodun bildiriyle aynı çıktıyı verdiği bir örnekte doğrula. Mümkünse vektörize/numba.
- [x] **NVG** (`ts2vg.NaturalVG`) ve **HVG** (`ts2vg.HorizontalVG`): tüm segment (N=4096), yönsüz, ağırlıksız; 4096² komşuluk → alan havuzlama → 3 kanala kopyala.
- [x] **RP**: m=3, τ (a priori τ=1 **veya** yalnız eğitim fold'unda AMI ilk minimum medyanı — birini seç, yaz), Öklid, sabit recurrence rate %10 (örnek başına ε), ikili → alan havuzlama → 3 kanal.
- [x] Birim testleri: çıktı şekli/dtype; determinizm; NVG/HVG afin değişmezliği (x→a·x+b); RP recurrence rate ≈ %10; Connectogram boyutu ve bilinen örnek; sabit/NaN girdi davranışı.
- [x] Sınıf başına örnek görüntü figürü, 4 yöntem × 3 sınıf (`figures/`, 300 dpi) — Şekil 2 adayı.
- [ ] (Opsiyonel, zaman kalırsa) NVG/HVG/RP "çok ölçekli RGB" ablasyonu: sinyal 1,3,5 alt örneklemeyle 3 kanal.

## Çıktılar
`src/eeg02/reps/*.py`, `tests/test_reps.py`, örnek figür, ham çıktı boyut tablosu.

## Kabul / Durdurma
- Tüm testler yeşil. Temsil parametresi **test verisine bakarak** seçilmez. Connectogram bildirideki çıktıyla uyuşmazsa **dur ve bildir**.
- Bitince **Rapor**'u doldur, özetle, **Faz 3 için onay bekle**.

---
## Rapor
**Tarih:** 2026-11-26 · **Sonuç:** Faz 2 tamamlandı (opsiyonel çok ölçekli RGB ablasyonu yapılmadı). `pytest tests`: **44 geçti**.

### Yapılanlar
- `src/eeg02/reps/{common,_visibility,connectogram,nvg,hvg,rp}.py`; `reps/__init__.py` → `METHODS`, `transform(method, x)`. Arayüz: `transform(x: float[4096]) -> uint8[224,224,3]`; her modül `raw_shape(n)` ile ham çıktı boyutunu verir. Parametreler `configs/common.yaml` altında `reps:` bölümünde (CLAUDE.md'deki değerler, yeni karar yok).
- **Yeniden boyutlandırma:** tam alan-ağırlıklı örnekleme (`area_matrix`); küçültmede `cv2.INTER_AREA` ile aynı (testle doğrulandı), büyütmede (Connectogram 63→224 sütun) yeni değer üretmeyen kutu süzgeç.
- **Connectogram:** [redacted: internal project]'deki doğrulanmış yeniden uygulama temel alındı, vektörize (63 pencere × 3 jump, ~5 ms/segment). Ham boyut **256×63×3**. min-max = matris/maks (min her sütunda 0, testle doğrulandı).
- **NVG/HVG:** `ts2vg`, tüm segment, yönsüz, ağırlıksız (`weighted=None`); seyrek komşuluk → alan havuzlama (4096→224) → 3 kanal. ~2–20 ms.
- **RP:** m=3, **τ=1 (a priori seçildi; AMI kullanılmadı, böylece `transform` fold-bağımsız ve L6'ya uygun)**, Öklid, ε = off-diagonal uzaklıkların %10 kantili (örnek başına), ikili 4094×4094 → alan havuzlama → 3 kanal. ~0.1 s.
- **Yoğunluk ölçeği (yeni, belgelenmesi gereken karar):** NVG/HVG/RP havuzlanmış yoğunluğu ham halde çok sönük olduğundan örnek başına **maksimuma bölünür** (örnek-başı, L5'e uygun, afin değişmezliği bozmaz). Protokol bu konuda sessizdi; itiraz varsa söyleyin.
- Testler (`tests/test_reps.py`): şekil/dtype, determinizm, bozuk girdi (NaN, yanlış uzunluk/rank → ValueError), sabit girdi çökmüyor, NVG/HVG tanım karşılaştırması ve afin değişmezlik (x→3x+100, görüntü bit düzeyinde aynı), RP recurrence rate ≈ %10 ve ölçek/öteleme değişmezliği, Connectogram nicemleme + elle türetilmiş sütunlar, vektörize = birebir port, yazarların `gGram` kodu ile karşılaştırma.
- Çıktılar (`/mnt/data/datasets/eeg02/`): `figures/rep_examples.{png,pdf}` (300 dpi, 4 yöntem × 3 sınıf; örnekler a priori: Z001, N001, S001), `results/rep_raw_sizes.csv`, `results/connectogram_vs_gGram.json`. Script: `scripts/03a_rep_examples.py`.

### Ham çıktı boyutları
| Yöntem | Ham şekil | Ham eleman | Son (224×224×3) |
|---|---|---|---|
| Connectogram | 256×63×3 | 48 384 | 150 528 |
| NVG | 4096×4096 | 16 777 216 | 150 528 |
| HVG | 4096×4096 | 16 777 216 | 150 528 |
| RP | 4094×4094 | 16 760 836 | 150 528 |

### Sapma — Connectogram ≠ yazarların kodu (karar gerekebilir)
Kabul koşulu "bildirideki çıktıyla uyuşmazsa dur ve bildir". Bildiride sayısal bir çıktı yok; yazarların `gGram` kodu (`/mnt/data/yedek/.../graph/graphGramSlice.py`) ile 500 segmentte karşılaştırıldı: **hiçbir segment birebir aynı değil**. Medyan ortalama |fark| = %0.60 tam ölçek (maks %1.07), pencere sütunlarının medyan %78'i değişiyor. Neden: orijinalde `prev = y[:windowSize]` bir *görünümdür* ve pencereyi yerinde bozar, katmanlar arasında sızar; ben ([redacted: internal project] D5 kararındaki gibi) kopyalıyorum. Kopya sürümü, orijinal iç döngünün birebir portuyla (alias yok) testte tam eşit. Orijinal davranışı istiyorsanız `alias` uyumluluk seçeneği eklenebilir; bu ancak sizin kararınızla olur (protokol değişikliği).

### Diğer notlar
- NVG/HVG görüntüleri tüm segmentte köşegene yığılıyor (yerel görünürlük); bu temsilin doğası, ayar yapılmadı.
- Opsiyonel çok ölçekli RGB ablasyonu yapılmadı.
