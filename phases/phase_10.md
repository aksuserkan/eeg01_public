# Faz 10 — Literatür ve yenilik denetimi, başlık/çerçeve, künye ve yazar maddeleri (1–2 gün)

**Durum:** DEVAM EDİYOR (onay 2026-12-08) · **Önkoşul:** Faz 9 raporu onaylandı (senaryo A/B/C belli) · **Okunacaklar:** CLAUDE.md (Makale yapısı), `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §4, §5 madde 4, 5, 7, `phases/phase_9.md` Rapor

Deney yok. Çerçeve Faz 9 senaryosuna göre kurulur.

## Görevler
- [ ] **Kayıtlı literatür taraması:** `[redacted: internal project]/docs/q1/literature/{search_log.md, evidence_matrix.csv, novelty_positioning.md}` başlangıç alınır, güncellenip eeg02'ye taşınır → `docs/reports/literature/{search_log.md, evidence_matrix.csv}`. Her sorgu için tarih, veri tabanı, sorgu metni ve sonuç sayısı kaydedilir. PubMed + Google Scholar/Crossref erişimle yapılır; Scopus, WoS ve IEEE Xplore erişimi yoksa açık madde olarak bırakılır. PRISMA şartları karşılanmadan "systematic review" denmez.
- [ ] **En yakın rakip:** Sönmez 2026 (Comput. Biol. Med.; Bonn, sızıntı kontrollü, 7 görüntü kodlaması × 10 omurga, Holm) künyesi doğrulanır, tam metin okunur (kapalı erişimse kullanıcıdan istenir). GroupKFold grubu, gürültü/maliyet raporu olup olmadığı ve VG/RP içerip içermediği matrise yazılır. `refs.bib`'e eklenir, Related Work'te fark açıklanır.
- [ ] 2025–2026 VG/RP/görüntü dönüşümü + EEG nöbet çalışmaları ve STFT/1D-CNN Bonn sonuçları taranır. Faz 9 baseline'ları için literatür bağlamı (tipik Bonn spektrogram/1D-CNN skorları, protokol farkıyla) yazılır.
- [ ] **Yenilik iddiaları:** "first", "novel" vb. ifadeler taramaya göre sınırlanır. En fazla 3 test edilebilir boşluk. Katkı listesi Faz 9 senaryosuna göre yeniden yazılır.
- [ ] **Başlık ve çerçeve:** RP bir graf değildir. Başlık adayları (senaryoya göre):
  - A: *Graph-Based and Recurrence-Based Image Representations of EEG for Seizure Classification: A Leakage-Controlled Comparison with Spectral and Raw-Signal Baselines*
  - B: *Accuracy, Robustness and Cost of Graph- and Recurrence-Based EEG Image Representations for Seizure Classification*
  - C: kullanıcıyla birlikte belirlenir.

  Seçilen başlık CLAUDE.md "Proje" satırına ve `todo.md` başlığına işlenir (kullanıcı onayıyla).
- [ ] **[redacted: internal project] ile ilişki (yayın etiği):** iki projenin aynı soruyu farklı tasarımla yanıtlaması kullanıcıyla konuşulur. Karar kaydedilir: birleştirme / ayrı konumlama / birini geri çekme. Ayrı konumlanırsa fark (tam-segment VG, tekrarlı gruplu CV, Nadeau-Bengio, baseline'lar) Introduction'da açıkça yazılır.
- [ ] **Künye:** `aksu2025` → *5th International Artificial Intelligence and Data Science Congress (ICADA 2025): Full Papers and Abstracts*, ed. Alaybeyoğlu & Çakır, İzmir Kâtip Çelebi University Press, s. 287–298, E-ISBN 978-625-95496-4-4 ([redacted: internal project] `plan/faz-07-son-kontrol.md` Ek 3). Basılı başlık kullanıcıyla teyit edilir.
- [ ] **Açık yazar maddeleri** (yalnız kullanıcıdan alınır, uydurulmaz): hedef dergi + Clarivate MJL'de gönderim tarihindeki çeyrek (aday listesi: [redacted: internal project] `docs/q1/manuscript/journal_fit_matrix.csv`), İKÇÜ telif politikası, Zenodo DOI ve repo URL, finansman, çıkar çatışması, yazar katkıları (CRediT), Andrzejak 2001 N/F konumları.
- [ ] `docs/reports/reviewer_risks.md`: [redacted: internal project] R1–R11 biçiminde hakem eleştirisi → çalışmanın yanıtı → kalan risk tablosu (öneri madde 18).

## Çıktılar
`docs/reports/literature/`, `docs/reports/reviewer_risks.md`, güncel `refs.bib`, kararlar Rapor'da.

## Kabul / Durdurma
- Her yeni künye Crossref/yayıncı kaydıyla doğrulandı. Okunamayan tam metin "not read in full" diye işaretli.
- Bitince **Rapor**'u doldur, **Faz 11 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulacak.)_
