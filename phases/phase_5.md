# Faz 5 — Deney 3: gürültü dayanıklılığı (~1 gün)

**Durum:** BEKLEMEDE · **Önkoşul:** Faz 4 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Deney D3), `todo.md` §2.2 (L11)

**Modeller yeniden eğitilmez**; Faz 4 checkpoint'leri kullanılır.

## Görevler
- [x] `src/eeg02/noise.py`: örnek başına SNR ile beyaz Gaussian, `σ² = P_signal / 10^(SNR/10)`; SNR ∈ {temiz, 30, 20, 10 dB}; **5 gerçekleşme** (tohum = seg_id hash + s). Gürültü **ham sinyale**, sonra aynı ön işleme ve temsil zinciri.
- [x] **Yalnızca test segmentlerine** ekle (fold'un test listesi); dört yöntem **aynı** gürültü örneklerini görür. Assert: gürültü eklenen seg_id ⊆ test seg_id; eğitim/val'e gürültü yok.
- [x] Gürültülü önbellek: `cache/{method}/{snr30,snr20,snr10_s{seed}}/` (resumable).
- [ ] Her fold checkpoint'i ile her SNR × gerçekleşme için değerlendirme; Accuracy, Macro-F1, Ictal Recall; gerçekleşmeler ortalanır → `results/d3_noise.csv`.
- [ ] ΔF1 = F1(temiz) − F1(SNR); bozulma eğrisi altı alan.
- [ ] Şekiller: SNR–Macro-F1 (4 yöntem, hata çubuklu, P3 ve P2 yan yana); bir ictal segmentin dört SNR × dört temsil görsel ızgarası.
- [ ] (Opsiyonel, ana protokolden ayrı) eğitim-zamanı gürültü çoğaltması ablasyonu — yalnız onayla.

## Kabul / Durdurma
- Temiz (SNR=∞) sonuçlar Faz 4 ile birebir tutarlı (sanity). Tutarsızsa **dur ve bildir**.
- Bitince **Rapor**'u doldur, özetle, **Faz 6 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulur.)_
