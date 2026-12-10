# Faz 16 — Makale yeniden yapılandırma ve gönderime hazırlık (3–5 gün)

**Durum:** DEVAM EDİYOR — onay 2026-12-11 · **Önkoşul:** Faz 15 raporu onaylandı (veya Faz 15 kullanıcı kararıyla atlandı) · **Okunacaklar:** CLAUDE.md (Makale yapısı), Faz 9–15 Rapor bölümleri, `docs/reports/reviewer_risks.md`

**Deney yok** (P2 maddeleri hariç; onay gerekir). Mevcut sürüm `docs/reports/paper_phase8_backup/`'a kopyalanır, sonra düzenlenir.

## Görevler
> **Not (2026-12-09, Faz 10):** Yedek `docs/reports/paper_phase8_backup/` alındı. Abstract, Introduction, katkılar, Related Work, Methods (baseline'lar, tasarım, ön-kayıt), Results (birincil karşılaştırma), Discussion ve Conclusion Faz 9 sonuçlarıyla Senaryo C-ii çerçevesine göre yeniden yazıldı (`phase_10.md` Rapor). Bu fazda kalan: Faz 11–15 sonuçlarının eklenmesi, RQ yapısı, ikincil analizlerin durumu ve aşağıdaki diğer maddeler.
- [x] **Çerçeve:** Faz 9 senaryosuna (A/B/C) ve Faz 10 başlık kararına göre Abstract, Introduction ve katkı listesi yeniden yazılır. Baseline sonuçları ana metinde, gizlenmeden ve yumuşatılmadan yer alır.
- [x] **Araştırma soruları:**
  - RQ1: güçlü baseline'lara göre temiz performans
  - RQ2: gürültü ve artefakt dayanıklılığı (+ mekanizma ilişkisi)
  - RQ3: maliyet ödünleşimi
  - RQ4: hasta-bağımsız sıralama korunumu (Faz 15 yapıldıysa)
- [x] **Results sırası:**
  1. doğrulanmış temsiller ve baseline'lar
  2. Bonn P3/P2 (6 yöntem, `fixed` + `lr_tuned`)
  3. CHB-MIT
  4. gürültü/artefakt + yapısal kararlılık + gürültüyle eğitim
  5. maliyet
  6. ablasyon
- [x] **Methods:** baseline tanımları, lr bütçesi, seed/split tasarımı, yeni gürültü türleri, ablasyon arama uzayı ve ön-kayıtlar (commit hash'leriyle).
- [x] **Discussion/Limitations:** desteklenen ilişkiler ile hipotezler ayrılır. 1D-ResNet'in ImageNet ön-eğitimsiz olduğu, Bonn segment-düzeyi değerlendirmenin iyimserliği, CHB-MIT tek kanal sınırı ve negatif bulgular yazılır.
- [x] Önceki bildiri (%91, ResNet50; `aksu2025`) ile ilişki ve bu çalışmanın ona göre genişlemesi yazılır. [redacted: internal project]'e atıf ya da gönderme yapılmaz (Faz 10 kararı: eeg02 bağımsız çalışma; CLAUDE.md).
- [x] `scripts/12_check_numbers.py` ve `11_repro_check.py` tüm yeni tablolara genişletilir. Tablolar ve figürler yalnız script çıktısından alınır.
- [x] Ek materyal paketi güncellenir: tüm config'ler, fold/hasta manifestleri, ön-kayıt dosyaları, ek figürler, `env.txt`.
- [ ] Dergi şablonu (Faz 10'da seçilen), kelime/özet sınırları, beyanlar (yalnız kullanıcı girdisiyle), Zenodo arşivi ve DOI.
- [x] Dış okuma: bir alan uzmanına eleştirel okuma yaptırılması kullanıcıya hatırlatılır.
- [ ] **P2 (isteğe bağlı, her biri ayrı onay):** EfficientNet-B0 ile omurga kontrolü; Grad-CAM (Connectogram ve STFT); NVG/HVG için graf öznitelikli veya GNN sınıflandırıcı; Siena Scalp EEG.

## Kabul / Durdurma
- Sayı denetimi %100 geçti, tanımsız atıf/referans yok, `[CHECK]` kalmadı (ya da yalnız yazar girdisi bekleyen maddeler listelendi).
- Bitince **Rapor**'u doldur, kullanıcıya gönderim kontrol listesini sun.

---
## Rapor
**Tarih:** 2026-12-11 · **Durum:** ara rapor. Metin ve denetim görevleri tamam; yazar girdisi gerektiren gönderim maddeleri açık. Yeni deney yapılmadı.

### Yapılanlar
- **Makale:** ana metin 17 sayfa, ek materyal 11 sayfa, özet ≈ 220 kelime. Abstract, Introduction (RQ1–RQ4), Methods, Results, Discussion ve Conclusion Faz 9–15'e göre yazıldı.
- **Results sırası:** doğrulama → Bonn (RQ1) → CHB-MIT (RQ4) → gürültü (RQ2) → maliyet (RQ3) → ablasyon.
- **İkincil aşama** (dört temsil, tek tohum, eski Connectogram) ek materyal S4'e taşındı.
- **Ön-kayıt tablosu:** commit'ler ve hangi ön-kaydın sonuçlar görülmeden yazıldığı makalede.
- **Tablolar:** `scripts/50_p16_paper_tables.py` (8 tablo).
- **Sayı denetimi:** 165 → 210 kontrol, hata 0.
- **Yeniden üretim denetimi:** C1–C7 geçti (120 + 3544 koşu, 2445 seçim hash'i).
- **Ek paket:** `scripts/51_p16_supplementary_package.py` ile sıfırdan üretiliyor; artık ön-kayıtları ve CHB-MIT fold'larını da içeriyor.
- **Künye:** `guttag2010` (CHB-MIT, PhysioNet sayfasından doğrulandı).

### Sapmalar / notlar
- **Eski audit ifadesi düzeltildi:** "eğitim kodu koşulardan beri değişmedi" Faz 8'de doğruydu, kod sonra genişletildi. `11_repro_check.py` da `connectogram_v1` dizinine ve `val_loss` sütununa uyarlandı; kod farkı artık hata değil, kayıt.
- **Dirty koşular:** 3544 koşunun 1711'i `dirty`; ek materyalde açıkça yazıldı.
- **[redacted: internal project] izleri:** ek paketteki iki ön-kayıt kopyasında ve `common.yaml`'da gizlendi; ön-kayıtlarda işaretli, özgün SHA-256 listeli. **Git deposunda izler duruyor; depo herkese açılmadan önce karar gerekir.**

### Açık (yazardan)
1. Hedef dergi (şablon ve sınırlar buna bağlı; şu an IEEEtran).
2. Depo URL'si ve Zenodo DOI (metindeki iki `[CHECK]`).
3. Finansman, çıkar çatışması, CRediT.
4. Sönmez 2026 tam metni; ICADA 2025 basılı başlığı; İKÇÜ telif politikası.
5. Dış okuma: bir alan uzmanının eleştirel okuması önerilir.
6. P2 maddeleri (EfficientNet-B0, Grad-CAM, GNN, Siena): ayrı onay.
