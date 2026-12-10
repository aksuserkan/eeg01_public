# Faz 16 — Makale yeniden yapılandırma ve gönderime hazırlık (3–5 gün)

**Durum:** DEVAM EDİYOR — onay 2026-12-11 · **Önkoşul:** Faz 15 raporu onaylandı (veya Faz 15 kullanıcı kararıyla atlandı) · **Okunacaklar:** CLAUDE.md (Makale yapısı), Faz 9–15 Rapor bölümleri, `docs/reports/reviewer_risks.md`

**Deney yok** (P2 maddeleri hariç; onay gerekir). Mevcut sürüm `docs/reports/paper_phase8_backup/`'a kopyalanır, sonra düzenlenir.

## Görevler
> **Not (2026-12-09, Faz 10):** Yedek `docs/reports/paper_phase8_backup/` alındı. Abstract, Introduction, katkılar, Related Work, Methods (baseline'lar, tasarım, ön-kayıt), Results (birincil karşılaştırma), Discussion ve Conclusion Faz 9 sonuçlarıyla Senaryo C-ii çerçevesine göre yeniden yazıldı (`phase_10.md` Rapor). Bu fazda kalan: Faz 11–15 sonuçlarının eklenmesi, RQ yapısı, ikincil analizlerin durumu ve aşağıdaki diğer maddeler.
- [ ] **Çerçeve:** Faz 9 senaryosuna (A/B/C) ve Faz 10 başlık kararına göre Abstract, Introduction ve katkı listesi yeniden yazılır. Baseline sonuçları ana metinde, gizlenmeden ve yumuşatılmadan yer alır.
- [ ] **Araştırma soruları:**
  - RQ1: güçlü baseline'lara göre temiz performans
  - RQ2: gürültü ve artefakt dayanıklılığı (+ mekanizma ilişkisi)
  - RQ3: maliyet ödünleşimi
  - RQ4: hasta-bağımsız sıralama korunumu (Faz 15 yapıldıysa)
- [ ] **Results sırası:**
  1. doğrulanmış temsiller ve baseline'lar
  2. Bonn P3/P2 (6 yöntem, `fixed` + `lr_tuned`)
  3. CHB-MIT
  4. gürültü/artefakt + yapısal kararlılık + gürültüyle eğitim
  5. maliyet
  6. ablasyon
- [ ] **Methods:** baseline tanımları, lr bütçesi, seed/split tasarımı, yeni gürültü türleri, ablasyon arama uzayı ve ön-kayıtlar (commit hash'leriyle).
- [ ] **Discussion/Limitations:** desteklenen ilişkiler ile hipotezler ayrılır. 1D-ResNet'in ImageNet ön-eğitimsiz olduğu, Bonn segment-düzeyi değerlendirmenin iyimserliği, CHB-MIT tek kanal sınırı ve negatif bulgular yazılır.
- [ ] Önceki bildiri (%91, ResNet50; `aksu2025`) ile ilişki ve bu çalışmanın ona göre genişlemesi yazılır. [redacted: internal project]'e atıf ya da gönderme yapılmaz (Faz 10 kararı: eeg02 bağımsız çalışma; CLAUDE.md).
- [ ] `scripts/12_check_numbers.py` ve `11_repro_check.py` tüm yeni tablolara genişletilir. Tablolar ve figürler yalnız script çıktısından alınır.
- [ ] Ek materyal paketi güncellenir: tüm config'ler, fold/hasta manifestleri, ön-kayıt dosyaları, ek figürler, `env.txt`.
- [ ] Dergi şablonu (Faz 10'da seçilen), kelime/özet sınırları, beyanlar (yalnız kullanıcı girdisiyle), Zenodo arşivi ve DOI.
- [ ] Dış okuma: bir alan uzmanına eleştirel okuma yaptırılması kullanıcıya hatırlatılır.
- [ ] **P2 (isteğe bağlı, her biri ayrı onay):** EfficientNet-B0 ile omurga kontrolü; Grad-CAM (Connectogram ve STFT); NVG/HVG için graf öznitelikli veya GNN sınıflandırıcı; Siena Scalp EEG.

## Kabul / Durdurma
- Sayı denetimi %100 geçti, tanımsız atıf/referans yok, `[CHECK]` kalmadı (ya da yalnız yazar girdisi bekleyen maddeler listelendi).
- Bitince **Rapor**'u doldur, kullanıcıya gönderim kontrol listesini sun.

---
## Rapor
_(Faz bitince doldurulacak.)_
