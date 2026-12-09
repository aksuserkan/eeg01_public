# Faz 13 — Validation-only duyarlılık ve ablasyon (2–4 gün)

**Durum:** DEVAM EDİYOR (başlatma onayı 2026-12-09: "uygula") · **Önkoşul:** Faz 12 raporu onaylandı + **eğitim için açık onay** · **Okunacaklar:** CLAUDE.md (Temsiller, Sızıntı), `todo.md` §2.2 (L6, L7), §4, `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 9

**İlke:** Dondurulmuş (a priori) sonuçlar ana sonuç olarak kalır. Ayarlı sürümler ayrı etiketle (`tuned`) raporlanır. Seçim yalnız iç validation ile yapılır; dış test fold'u arama sırasında hiç okunmaz. **Her yöntem (STFT baseline dahil) eşit deneme bütçesi alır.**

## Görevler
- [x] **Ön-kayıt:** arama uzayları, bütçe (yöntem başına aynı aday sayısı), seçim kuralı (val macro-F1, eşitlikte val loss) `docs/reports/preregistration_phase13.md`'de, aramadan önce commit'lenir.
- [x] Arama uzayları (yöntem başına ≤ 9 aday):
  - **RP:** τ ∈ {1, 2, 4} × RR ∈ {%5, %10, %20}; ayrıca ikili vs sürekli (eşiksiz uzaklık) — [redacted: internal project]'de sürekli RP belirleyiciydi.
  - **NVG/HVG:** tüm segment (mevcut) vs pencereli (128/64, [redacted: internal project] tasarımı); yoğunluk ölçekleme: maksimuma bölme vs ham vs log.
  - **Connectogram:** tek ölçek (jump=1) vs çok ölçek [1,3,5]; winLength ∈ {64, 128, 256}.
  - **STFT:** pencere ∈ {128, 256, 512}.
  - **Ortak:** 0.5–85 Hz filtre var/yok (tüm yöntemlerde aynı anda).
- [x] Önbellekler fold'dan bağımsız parametreler için bir kez üretilir. Eğitim istatistiğine bağlı parametre yoksa fold başına önbellek gerekmez (gerekirse `cache/{method}_{cfg}/fold...`).
- [ ] Tek değişkenli ablasyon tabloları + seçilen konfigürasyonla 3×5 dış CV (`tuned` kol). Seçim kararlılığı (fold'lar arası aynı aday seçilme oranı) raporlanır.
- [ ] Yeniden-eğitim gürültüsü tabanı: aynı konfigürasyonun farklı eğitim seed'leriyle val F1 farkı (Faz 9 seed'lerinden). Bu tabanın altındaki farklar "ayırt edilemez" diye raporlanır.
- [ ] Ayarlı sürümlerin dönüşüm süresi ve belleği yeniden ölçülür (D2 yöntemiyle).
- [ ] Uyarı: P2'de ~35 segmentlik validation doygunlaşabilir ([redacted: internal project]). Sınırlılık olarak yazılır.

## Çıktılar
`docs/results/ablation_trials.csv`, `ablation_selected.json`, `ablation_tables.csv`, `d1_tuned_summary.csv`, `d2_tuned.csv`; `docs/figures/ablation_*`.

## Kabul / Durdurma
- Arama kayıtlarında test alanı 0. Seçim dosyası son denemeden sonra, ilk final koşusundan önce yazıldı (zaman damgası + sha256).
- Bitince **Rapor**'u doldur, **Faz 14 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulacak.)_
