# Faz 11 — İstatistik genişletme: etki büyüklüğü, kalibrasyon, hata analizi (1–2 gün)

**Durum:** DEVAM EDİYOR (onay 2026-12-09) · **Önkoşul:** Faz 10 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Deneyler D1), `todo.md` §10 (istatistik kaynakları), `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 3, 13

**Eğitim yok.** Yalnız mevcut OOF olasılıklarını okur (D1, Faz 9 `d1b`, D3).

## Görevler
- [x] **Ön-kayıt:** analiz ailesi, birincil/ikincil sonlanımlar, düzeltme yöntemi `docs/reports/preregistration_phase11.md`'ye yazılır ve sonuçtan önce commit'lenir.
- [ ] **Etki büyüklüğü + CI:** tüm yöntem çiftleri (Faz 9 ile 6 yöntem) için ortalama fark, paired bootstrap %95 CI (segment birimi, yakın-duplikat grupları birlikte örneklenir, B = 10 000). Nadeau-Bengio sonuçlarıyla yan yana tablo. Metinde "anlamlı değil ≠ eşdeğer" ayrımı.
- [ ] **Eşdeğerlik (isteğe bağlı, ön-kayıtlıysa):** TOST, marj ±0.02 macro-F1. Yalnız ön-kayıtta varsa raporlanır.
- [ ] **Kalibrasyon:** Brier, ECE (15 bin), güvenilirlik diyagramı; temiz ve 10/20 dB.
- [ ] **Hata analizi:**
  - set bazında hata (Z/O/N/F/S ayrı)
  - yanlış-negatif iktal segmentler (hangi yöntemlerde ortak?)
  - yöntemler arası hata örtüşmesi (Jaccard; ensemble potansiyeli yalnız betimsel)
  - yakın-duplikat gruplarındaki 11 segmentin hata oranı vs diğerleri
  - 10 dB'de "Healthy'ye kayma"nın set bazında dökümü
- [ ] **Learning curves** figürü (`log.csv`'den; eğitim/val loss ve val F1, yöntem başına medyan ± IQR).
- [ ] `scripts/12_check_numbers.py` yeni tablolara genişletilir.

## Çıktılar
`docs/results/stats_bootstrap_*.csv`, `calibration.csv`, `error_by_set.csv`, `error_overlap.csv`; `docs/figures/reliability.*`, `learning_curves.*`, `error_by_set.*`.

## Kabul / Durdurma
- Bootstrap tohumu sabit, yeniden üretim bit-bit. Hiçbir sayı elle yazılmadı.
- Bitince **Rapor**'u doldur, **Faz 12 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulacak.)_
