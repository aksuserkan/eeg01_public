# Faz 2 — Dört temsil + birim testleri (~2 gün)

**Durum:** BEKLEMEDE · **Önkoşul:** Faz 1 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Temsiller), `todo.md` §2.2 (L5, L6, L10a)

## Arayüz
`src/eeg02/reps/<method>.py` → `transform(x: float[4096]) -> uint8[224,224,3]`; ham (yeniden boyutlandırılmamış) çıktı boyutu loglanır. Yeniden boyutlandırma: alan (area) interpolasyonu.

## Görevler
- [ ] **Connectogram** (Türker & Aksu 2022; bildiri Tablo 1): bit-depth=4 (16×16), windowSize=2, jump=[1,3,5]→R,G,B, neighDiffThreshold=-1, winLength=128, hopLength=64, min-max [0,1]; doğal boyut ≈ 256×63×3 → 224×224. Mevcut kodun bildiriyle aynı çıktıyı verdiği bir örnekte doğrula. Mümkünse vektörize/numba.
- [ ] **NVG** (`ts2vg.NaturalVG`) ve **HVG** (`ts2vg.HorizontalVG`): tüm segment (N=4096), yönsüz, ağırlıksız; 4096² komşuluk → alan havuzlama → 3 kanala kopyala.
- [ ] **RP**: m=3, τ (a priori τ=1 **veya** yalnız eğitim fold'unda AMI ilk minimum medyanı — birini seç, yaz), Öklid, sabit recurrence rate %10 (örnek başına ε), ikili → alan havuzlama → 3 kanal.
- [ ] Birim testleri: çıktı şekli/dtype; determinizm; NVG/HVG afin değişmezliği (x→a·x+b); RP recurrence rate ≈ %10; Connectogram boyutu ve bilinen örnek; sabit/NaN girdi davranışı.
- [ ] Sınıf başına örnek görüntü figürü, 4 yöntem × 3 sınıf (`figures/`, 300 dpi) — Şekil 2 adayı.
- [ ] (Opsiyonel, zaman kalırsa) NVG/HVG/RP "çok ölçekli RGB" ablasyonu: sinyal 1,3,5 alt örneklemeyle 3 kanal.

## Çıktılar
`src/eeg02/reps/*.py`, `tests/test_reps.py`, örnek figür, ham çıktı boyut tablosu.

## Kabul / Durdurma
- Tüm testler yeşil. Temsil parametresi **test verisine bakarak** seçilmez. Connectogram bildirideki çıktıyla uyuşmazsa **dur ve bildir**.
- Bitince **Rapor**'u doldur, özetle, **Faz 3 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulur.)_
