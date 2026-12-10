# Faz 14 — Yapısal kararlılık ve gürültüyle eğitim (2–3 gün)

**Durum:** DEVAM EDİYOR (başlatma onayı 2026-12-10: "Faz 14 uygula") · **Önkoşul:** Faz 13 raporu onaylandı + **eğitim için açık onay** (bölüm B) · **Okunacaklar:** CLAUDE.md (Sızıntı: çoğaltma yalnız eğitim fold'unda), `todo.md` §2.2 (L3, L11), `phases/phase_5.md` Rapor (bulgular), `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 10, 11

Amaç: Tartışmadaki test edilmemiş hipotezleri sınamak. (H1) 10 dB'de Healthy'ye kayma yüksek frekans içeriğinden kaynaklanıyor. (H2) Alan havuzlama NVG/HVG bilgisini siliyor. (H3) Kırılganlık temsilden mi yoksa eğitim politikasından mı geliyor?

## A. Yapısal kararlılık (eğitim yok)
- [x] **Ön-kayıt** (hipotezler, metrikler, karar kuralı) analizden önce commit'lenir.
- [ ] Clean ve noisy temsil çiftleri (D3 + Faz 12 tohumlarıyla yeniden üretilebilir). Metrikler:
  - ortak: SSIM, normalize Frobenius
  - NVG/HVG: **ham graf** üzerinde edge change ratio, derece dağılımı uzaklığı
  - RP: recurrence rate farkı, ikili uyum
  - Connectogram: geçiş matrisi JS ıraksaması, nicemleme sınır geçişleri
  - STFT: log-spektrum uzaklığı
- [ ] **Bant taraması:** sabit SNR'de band-limited gürültü (merkez 1–80 Hz, log aralıklı). Yapı değişimi ve ΔF1, bant merkezine karşı (H1).
- [ ] Havuzlama etkisi (H2): ham graf yapı değişimi vs 224² görüntü değişimi korelasyonu.
- [ ] Yapı değişimi ↔ tahmin değişimi: Spearman ρ, flip AUROC, bootstrap CI. Nedensellik iddiası yok; sonuçlar "destekleyen ilişki" düzeyinde yazılır.

## B. Gürültüyle eğitim (yalnız eğitim fold'u)
- [x] **Ön-kayıt:** eğitim gürültüsü test üreteçlerinden **farklı**: band-limited Gaussian, bant 0.5–80 Hz log-uniform, SNR U(5, 35) dB, p = 0.5. Tohum = `sha256(seg_id|epoch|fold)`, yöntemler arasında aynı.
- [ ] Gürültü **yalnız eğitim fold'una**, çevrimiçi (her epoch). Val ve test temiz. Assert ile doğrulanır.
- [ ] Kollar: `clean_only` (mevcut) vs `noise_aug`. Altı yöntem (Faz 9 baseline'ları dahil), P3 + P2, 3×5, t=0.
- [ ] Değerlendirme: temiz + D3 AWGN + Faz 12 türleri. Temiz maliyet ve gürültüde toparlanma birlikte raporlanır. Ön-kayıtlı kural: "politika açıklıyor" vs "temsil farkı sürüyor" (H3).

## Çıktılar
`docs/results/structural_*.csv`, `noise_aware_*.csv`; `docs/figures/band_sweep.*`, `stability_vs_delta_f1.*`, `noise_aware_gain.*`.

## Kabul / Durdurma
- Clean sanity bit-bit (A). Eğitim gürültüsünün test türleri/tohumlarıyla örtüşmediği assert'le doğrulandı (B).
- Ön-kayıtlı kural sağlanmazsa mekanizma iddiası hipotez düzeyinde kalır.
- Bitince **Rapor**'u doldur, **Faz 15 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulacak.)_
