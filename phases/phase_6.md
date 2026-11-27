# Faz 6 — İstatistik, tablolar, figürler (~1 gün)

**Durum:** DEVAM EDİYOR · **Önkoşul:** Faz 5 raporu onaylandı · **Okunacaklar:** CLAUDE.md (D1 istatistik), `results/*.csv`

## Görevler
- [x] `src/eeg02/stats.py`:
  - Ana: **düzeltilmiş tekrarlı k-fold t-testi** (Nadeau & Bengio 2003; Bouckaert & Frank 2004), Macro-F1, 6 yöntem çifti, **Holm**.
  - Destek: OOF üzerinde segment-düzeyi **McNemar**, her tekrar için.
  - Sıralama: **Friedman + Nemenyi/Holm post-hoc**, kritik fark diyagramı.
  - D3: her SNR'de yöntem çiftleri için düzeltilmiş t-testi (Holm); yöntem×SNR etkileşimi opsiyonel.
  - Not: 5 fold ile Wilcoxon p<0.05'e ulaşamaz (min. p=0.0625), bu yüzden 3×5.
- [x] Tablolar (`results/*.csv` + makale biçimi): Tablo 3 (P3: Acc, Macro-F1, Ictal Recall), Tablo 4 (P2), Tablo 5 (D2 maliyet), D3 tablosu, fold düzeyi ek tablolar.
- [x] Figürler (`figures/*.pdf|png`, 300 dpi): karışıklık matrisleri, kritik fark diyagramı, D2 log-ölçekli süre çubuğu, doğruluk–süre Pareto, SNR eğrileri (Faz 5'den yeniden üretilebilir olmalı).
- [x] Tümü kod + config ile yeniden üretilebilir tek script (`scripts/06_report.py` benzeri).

## Kabul / Durdurma
- Her tablo/figür `results/`'tan üretilir; elle sayı yazılmaz. Anlamlı/anlamsız bulguları olduğu gibi raporla (p-değerleri düzeltilmiş).
- Bitince **Rapor**'u doldur (ana bulgu özeti), **Faz 7 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulur.)_
