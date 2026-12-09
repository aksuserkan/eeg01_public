# Faz 10 — Literatür ve yenilik denetimi, başlık/çerçeve, künye ve yazar maddeleri (1–2 gün)

**Durum:** DEVAM EDİYOR (onay 2026-12-08) · **Önkoşul:** Faz 9 raporu onaylandı (senaryo A/B/C belli) · **Okunacaklar:** CLAUDE.md (Makale yapısı), `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §4, §5 madde 4, 5, 7, `phases/phase_9.md` Rapor

Deney yok. Çerçeve Faz 9 senaryosuna göre kurulur.

## Görevler
- [x] **Kayıtlı literatür taraması:** `[redacted: internal project]/docs/q1/literature/{search_log.md, evidence_matrix.csv, novelty_positioning.md}` başlangıç alınır, güncellenip eeg02'ye taşınır → `docs/reports/literature/{search_log.md, evidence_matrix.csv}`. Her sorgu için tarih, veri tabanı, sorgu metni ve sonuç sayısı kaydedilir. PubMed + Google Scholar/Crossref erişimle yapılır; Scopus, WoS ve IEEE Xplore erişimi yoksa açık madde olarak bırakılır. PRISMA şartları karşılanmadan "systematic review" denmez.
- [ ] **En yakın rakip:** Sönmez 2026 (Comput. Biol. Med.; Bonn, sızıntı kontrollü, 7 görüntü kodlaması × 10 omurga, Holm) künyesi doğrulanır, tam metin okunur (kapalı erişimse kullanıcıdan istenir). GroupKFold grubu, gürültü/maliyet raporu olup olmadığı ve VG/RP içerip içermediği matrise yazılır. `refs.bib`'e eklenir, Related Work'te fark açıklanır.
- [x] 2025–2026 VG/RP/görüntü dönüşümü + EEG nöbet çalışmaları ve STFT/1D-CNN Bonn sonuçları taranır. Faz 9 baseline'ları için literatür bağlamı (tipik Bonn spektrogram/1D-CNN skorları, protokol farkıyla) yazılır.
- [x] **Yenilik iddiaları:** "first", "novel" vb. ifadeler taramaya göre sınırlanır. En fazla 3 test edilebilir boşluk. Katkı listesi Faz 9 senaryosuna göre yeniden yazılır.
- [x] **Başlık ve çerçeve:** RP bir graf değildir. Başlık adayları (senaryoya göre):
  - A: *Graph-Based and Recurrence-Based Image Representations of EEG for Seizure Classification: A Leakage-Controlled Comparison with Spectral and Raw-Signal Baselines*
  - B: *Accuracy, Robustness and Cost of Graph- and Recurrence-Based EEG Image Representations for Seizure Classification*
  - C: kullanıcıyla birlikte belirlenir.

  Seçilen başlık CLAUDE.md "Proje" satırına ve `todo.md` başlığına işlenir (kullanıcı onayıyla).
- [x] **[redacted: internal project] ile ilişki (yayın etiği):** iki projenin aynı soruyu farklı tasarımla yanıtlaması kullanıcıyla konuşulur. Karar kaydedilir: birleştirme / ayrı konumlama / birini geri çekme. Ayrı konumlanırsa fark (tam-segment VG, tekrarlı gruplu CV, Nadeau-Bengio, baseline'lar) Introduction'da açıkça yazılır.
- [ ] **Künye:** `aksu2025` → *5th International Artificial Intelligence and Data Science Congress (ICADA 2025): Full Papers and Abstracts*, ed. Alaybeyoğlu & Çakır, İzmir Kâtip Çelebi University Press, s. 287–298, E-ISBN 978-625-95496-4-4 ([redacted: internal project] `plan/faz-07-son-kontrol.md` Ek 3). Basılı başlık kullanıcıyla teyit edilir.
- [ ] **Açık yazar maddeleri** (yalnız kullanıcıdan alınır, uydurulmaz): hedef dergi + Clarivate MJL'de gönderim tarihindeki çeyrek (aday listesi: [redacted: internal project] `docs/q1/manuscript/journal_fit_matrix.csv`), İKÇÜ telif politikası, Zenodo DOI ve repo URL, finansman, çıkar çatışması, yazar katkıları (CRediT), Andrzejak 2001 N/F konumları.
- [x] `docs/reports/reviewer_risks.md`: [redacted: internal project] R1–R11 biçiminde hakem eleştirisi → çalışmanın yanıtı → kalan risk tablosu (öneri madde 18).

## Çıktılar
`docs/reports/literature/`, `docs/reports/reviewer_risks.md`, güncel `refs.bib`, kararlar Rapor'da.

## Kabul / Durdurma
- Her yeni künye Crossref/yayıncı kaydıyla doğrulandı. Okunamayan tam metin "not read in full" diye işaretli.
- Bitince **Rapor**'u doldur, **Faz 11 için onay bekle**.

---
## Rapor
**Durum:** ara rapor (2026-12-08). Yazar kararı gerektiren 5 madde açık; faz bunlar gelince kapanır.

### Yapılanlar
- **Literatür taraması:** 2026-12-07 güncelleme koşusu commit'lendi (`scripts/23_p10_literature_search.py`, `configs/literature.yaml`, `docs/reports/literature/{search_log.md, evidence_matrix.csv, search_runs/20261207/}`).
  - Taranan veri tabanları: PubMed, Europe PMC, OpenAlex, arXiv. Q1–Q9 sorguları, hiçbiri hata vermedi.
  - 1301 tekil kayıt; bunların 484'ü [redacted: internal project]'in taramasında yoktu. Bu yenilerden E31–E36 matrise eklendi.
  - "Systematic review" denmiyor. Scopus, WoS ve IEEE Xplore taranmadı (açık madde).
- **Bağlam, yenilik denetimi, boşluklar, katkılar, başlık adayları:** `docs/reports/literature/novelty_positioning.md`.
  - Taslakta "first/novel/SOTA/outperform" ifadesi yok. Tek yanlış ifade başlıktaki "Graph-Based" (RP bir graf değil).
  - En fazla 3 boşluk: G1 Faz 9 ile yanıtlandı, sonuç negatif. G2 Faz 12–14'te ve exploratory. G3 Faz 15'e bağlı.
  - Senaryo C (ii)'ye göre 3 katkı yazıldı.
- **Künyeler (`refs.bib`):**
  - `aksu2025` tamamlandı: editörler, İKÇÜ Yayınevi, s. 287–298, E-ISBN. Önceki dosyadaki fazladan `}` satırı da kaldırıldı.
  - Crossref ile doğrulanıp eklendi: `sonmez2026` (CBM 214:111896), `yan2026` (EIJ 34:100986), `ashraf2026` (preprint), `kashefiamiri2025` (Sci Rep 15:32820). BibTeX hatasız.
- **`docs/reports/reviewer_risks.md`:** R1–R15. Yeni maddeler: R4 baseline'lar/negatif sonuç, R5 ayar adaleti, R11 post-hoc gürültü hikâyesi, R13 Sönmez örtüşmesi, R14 [redacted: internal project] örtüşmesi.

### Açık (yalnız yazardan)
1. ~~Başlık~~ → **karar verildi** (aşağıda).
2. ~~[redacted: internal project] ilişkisi~~ → **karar verildi** (aşağıda).
3. **Sönmez 2026 tam metni** (kapalı erişim; okunmadı).
4. **ICADA 2025 basılı başlığı.**
5. **Diğer yazar maddeleri:** hedef dergi + MJL çeyreği, İKÇÜ telif politikası, Zenodo DOI/repo URL, finansman, çıkar çatışması, CRediT, Andrzejak 2001 N/F konumları.

### Kullanıcı kararları (2026-12-08)
- **Başlık = T1:** *Do Graph- and Recurrence-Based Image Representations of EEG Improve Seizure Classification? A Pre-Registered, Leakage-Controlled Comparison with Spectral and Raw-Signal Baselines*.
  - İşlendiği yerler: CLAUDE.md, `todo.md`, `main.tex` (başlık + kısa başlık), `supplementary.tex`. PDF'ler yeniden derlendi.
  - **Güncelleme 2026-12-09 — Başlık = T1-C** (kullanıcı kararı): *Connectogram, Visibility Graph and Recurrence Plot Images of EEG versus Spectral and Raw-Signal Baselines for Seizure Classification: A Pre-Registered, Leakage-Controlled Comparison*. Gerekçe: Connectogram (ICADA 2025'te önerilen yöntem) başlıkta görünür, ama dört yöntem eşit adlandırıldığı için "önerilen yöntem kazandı" izlenimi verilmez; "Graph-based" aile adı kalktığından RP sorunu da çözülür. Kısa başlık: *Connectogram, VG and RP EEG Images vs. Strong Baselines*. Metinde Connectogram'ın ICADA 2025'te önerildiği açıkça yazılır; bu makalede yeni yöntem olarak sunulmaz.
  - Özet ve metin henüz eski çerçevede. Çerçeve Faz 16'da yeniden yazılacak.
- **[redacted: internal project]:** yayımlanmamış, deneme olarak yapılmış ve sonlandırılmış bir çalışma. **eeg02 bağımsız bir çalışma.**
  - [redacted: internal project]'e atıf ya da gönderme yapılmaz; [redacted: internal project] sonuçları kanıt olarak kullanılmaz. Kural CLAUDE.md'ye eklendi.
  - Bölünmüş yayın riski yok; `reviewer_risks.md` R14 "Low" olarak güncellendi.
  - Makale metninde zaten [redacted: internal project] göndermesi yoktu (grep ile kontrol edildi).

### Sapmalar
Yok. Tarama Faz 10 onayından önceki oturumda (2026-12-07) çalıştırılmış ve commit'lenmemişti. Sonuçları değiştirmeden commit'lendi.

