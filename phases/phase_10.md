# Faz 10 — Literatür ve yenilik denetimi, başlık/çerçeve, künye ve yazar maddeleri (1–2 gün)

**Durum:** TAMAMLANDI (2026-12-09; yalnız yazar girdisi gerektiren 3 madde açık, Faz 16'ya devredildi) · **Önkoşul:** Faz 9 raporu onaylandı (senaryo A/B/C belli) · **Okunacaklar:** CLAUDE.md (Makale yapısı), `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §4, §5 madde 4, 5, 7, `phases/phase_9.md` Rapor

Deney yok. Çerçeve Faz 9 senaryosuna göre kurulur.

## Görevler
- [x] **Kayıtlı literatür taraması:** `[redacted: internal project]/docs/q1/literature/{search_log.md, evidence_matrix.csv, novelty_positioning.md}` başlangıç alınır, güncellenip eeg02'ye taşınır → `docs/reports/literature/{search_log.md, evidence_matrix.csv}`. Her sorgu için tarih, veri tabanı, sorgu metni ve sonuç sayısı kaydedilir. PubMed + Google Scholar/Crossref erişimle yapılır; Scopus, WoS ve IEEE Xplore erişimi yoksa açık madde olarak bırakılır. PRISMA şartları karşılanmadan "systematic review" denmez.
- [ ] **En yakın rakip** *(kısmen: künye doğrulandı, `refs.bib`'e eklendi, Related Work'te özete dayalı fark yazıldı; tam metin okunmadı — kapalı erişim, yazardan istenir → Faz 16)*: Sönmez 2026 (Comput. Biol. Med.; Bonn, sızıntı kontrollü, 7 görüntü kodlaması × 10 omurga, Holm) künyesi doğrulanır, tam metin okunur (kapalı erişimse kullanıcıdan istenir). GroupKFold grubu, gürültü/maliyet raporu olup olmadığı ve VG/RP içerip içermediği matrise yazılır. `refs.bib`'e eklenir, Related Work'te fark açıklanır.
- [x] 2025–2026 VG/RP/görüntü dönüşümü + EEG nöbet çalışmaları ve STFT/1D-CNN Bonn sonuçları taranır. Faz 9 baseline'ları için literatür bağlamı (tipik Bonn spektrogram/1D-CNN skorları, protokol farkıyla) yazılır.
- [x] **Yenilik iddiaları:** "first", "novel" vb. ifadeler taramaya göre sınırlanır. En fazla 3 test edilebilir boşluk. Katkı listesi Faz 9 senaryosuna göre yeniden yazılır.
- [x] **Başlık ve çerçeve:** RP bir graf değildir. Başlık adayları (senaryoya göre):
  - A: *Graph-Based and Recurrence-Based Image Representations of EEG for Seizure Classification: A Leakage-Controlled Comparison with Spectral and Raw-Signal Baselines*
  - B: *Accuracy, Robustness and Cost of Graph- and Recurrence-Based EEG Image Representations for Seizure Classification*
  - C: kullanıcıyla birlikte belirlenir.

  Seçilen başlık CLAUDE.md "Proje" satırına ve `todo.md` başlığına işlenir (kullanıcı onayıyla).
- [x] **[redacted: internal project] ile ilişki (yayın etiği):** iki projenin aynı soruyu farklı tasarımla yanıtlaması kullanıcıyla konuşulur. Karar kaydedilir: birleştirme / ayrı konumlama / birini geri çekme. Ayrı konumlanırsa fark (tam-segment VG, tekrarlı gruplu CV, Nadeau-Bengio, baseline'lar) Introduction'da açıkça yazılır.
- [ ] **Künye** *(kısmen: künye tamamlandı; basılı başlığın teyidi yazardan → Faz 16)*: `aksu2025` → *5th International Artificial Intelligence and Data Science Congress (ICADA 2025): Full Papers and Abstracts*, ed. Alaybeyoğlu & Çakır, İzmir Kâtip Çelebi University Press, s. 287–298, E-ISBN 978-625-95496-4-4 ([redacted: internal project] `plan/faz-07-son-kontrol.md` Ek 3). Basılı başlık kullanıcıyla teyit edilir.
- [ ] **Açık yazar maddeleri** *(yazar girdisi bekleniyor → Faz 16)* (yalnız kullanıcıdan alınır, uydurulmaz): hedef dergi + Clarivate MJL'de gönderim tarihindeki çeyrek (aday listesi: [redacted: internal project] `docs/q1/manuscript/journal_fit_matrix.csv`), İKÇÜ telif politikası, Zenodo DOI ve repo URL, finansman, çıkar çatışması, yazar katkıları (CRediT), ~~Andrzejak 2001 N/F konumları~~ (çözüldü 2026-12-09, metin özete indirildi).
- [x] `docs/reports/reviewer_risks.md`: [redacted: internal project] R1–R11 biçiminde hakem eleştirisi → çalışmanın yanıtı → kalan risk tablosu (öneri madde 18).

## Çıktılar
`docs/reports/literature/`, `docs/reports/reviewer_risks.md`, güncel `refs.bib`, kararlar Rapor'da.

## Kabul / Durdurma
- Her yeni künye Crossref/yayıncı kaydıyla doğrulandı. Okunamayan tam metin "not read in full" diye işaretli.
- Bitince **Rapor**'u doldur, **Faz 11 için onay bekle**.

---
## Rapor
**Durum:** son rapor (2026-12-09). Ara rapor 2026-12-08. Başlık ve [redacted: internal project] kararları verildi; makale çerçevesi yeni başlığa göre yeniden yazıldı. Yalnız yazar girdisi gerektiren 3 madde açık ve Faz 16'ya devredildi (aşağıda).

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
5. **Diğer yazar maddeleri:** hedef dergi + MJL çeyreği, İKÇÜ telif politikası, Zenodo DOI/repo URL, finansman, çıkar çatışması, CRediT. ~~Andrzejak 2001 N/F konumları~~ → çözüldü 2026-12-09 (aşağıda).

### Kullanıcı kararları (2026-12-08)
- **Başlık = T1:** *Do Graph- and Recurrence-Based Image Representations of EEG Improve Seizure Classification? A Pre-Registered, Leakage-Controlled Comparison with Spectral and Raw-Signal Baselines*.
  - İşlendiği yerler: CLAUDE.md, `todo.md`, `main.tex` (başlık + kısa başlık), `supplementary.tex`. PDF'ler yeniden derlendi.
  - **Güncelleme 2026-12-09 — Başlık = T1-C** (kullanıcı kararı): *Connectogram, Visibility Graph and Recurrence Plot Images of EEG versus Spectral and Raw-Signal Baselines for Seizure Classification: A Pre-Registered, Leakage-Controlled Comparison*. Gerekçe: Connectogram (ICADA 2025'te önerilen yöntem) başlıkta görünür, ama dört yöntem eşit adlandırıldığı için "önerilen yöntem kazandı" izlenimi verilmez; "Graph-based" aile adı kalktığından RP sorunu da çözülür. Kısa başlık: *Connectogram, VG and RP EEG Images vs. Strong Baselines*. Metinde Connectogram'ın ICADA 2025'te önerildiği açıkça yazılır; bu makalede yeni yöntem olarak sunulmaz.
  - Özet ve metin henüz eski çerçevede. Çerçeve Faz 16'da yeniden yazılacak.
- **[redacted: internal project]:** yayımlanmamış, deneme olarak yapılmış ve sonlandırılmış bir çalışma. **eeg02 bağımsız bir çalışma.**
  - [redacted: internal project]'e atıf ya da gönderme yapılmaz; [redacted: internal project] sonuçları kanıt olarak kullanılmaz. Kural CLAUDE.md'ye eklendi.
  - Bölünmüş yayın riski yok; `reviewer_risks.md` R14 "Low" olarak güncellendi.
  - Makale metninde zaten [redacted: internal project] göndermesi yoktu (grep ile kontrol edildi).

### Makale çerçevesinin yeniden yazılması (2026-12-09, kullanıcı isteğiyle)
Kullanıcı, Faz 16'ya bırakılan iki açık maddenin şimdi uygulanmasını istedi: (1) özet ve metnin yeni çerçeveye (Senaryo C-ii, başlık T1-C) göre yeniden yazılması, (2) Connectogram'ın ICADA 2025'te önerildiğinin Introduction ve Methods'ta açıkça yazılması.
- **Yedek:** değişiklikten önceki sürüm `docs/reports/paper_phase8_backup/` altına kopyalandı (Faz 16 planındaki yedek adımı).
- **Abstract:** soru biçiminde. Ön-kayıtlı altı yöntemli karşılaştırma ve Faz 9 sayıları: STFT 0.980, 1D-ResNet 0.965, Connectogram 0.948, RP 0.941, HVG 0.917, NVG 0.908. Δ = −0.032, CI 0.024–0.042, Holm p = 0.060, sonuç "inconclusive". Gürültü ve maliyet ölçütleri sağlanmadı. Anahtar sözcüklere "negative result" ve "pre-registration" eklendi.
- **Introduction:** Connectogram'ın ICADA 2025'te (`aksu2025`) önerildiği ve bu makalede yeni yöntem olarak sunulmadığı yazıldı. Baseline eksikliği "üçüncü sorun" olarak eklendi, araştırma sorusu yazıldı, katkılar `novelty_positioning.md` §5'e göre 3 madde.
- **Related Work:** yeni alt bölüm: spektral/ham sinyal referansları ve çok-kodlamalı benchmark'lar (`kashefiamiri2025`, `ashraf2026`, `sonmez2026`, `yan2026`). Sönmez için yalnız özette yazanlar kullanıldı. "To our knowledge" yerine, hangi veri tabanlarının taranıp hangilerinin taranmadığını belirten "we did not find" ifadesi.
- **Methods:**
  - Connectogram paragrafı: ICADA 2025 cümlesi. İki uygulama açıkça ayrıldı: birincilde v2 (gGram ile 500/500 bit-eşit), ikincilde v1.
  - Yeni alt bölümler: §Baselines (STFT, 1D-ResNet) ve §Study design and pre-registration (lr ızgarası, seçim kuralı, hash, 3 tohum, 1620 koşu, birincil/ikincil aşamalar).
  - İstatistik: 15 çift + Holm, paired bootstrap, karar kuralı, gürültü/maliyet eksenleri.
  - Tablo 2'ye lr ve tohum satırları eklendi.
- **Results:**
  - Yeni §Primary comparison: clean ve §Primary comparison: noise and cost.
  - Yeni tablolar: `table9_d1b`, `table10_d3b_d2b`, üreten script `scripts/24_p10_paper_tables.py`. Figürler: `d1b_macro_f1_ci`, `d3b_snr_f1`.
  - Faz 4–8 alt bölümleri "Secondary: …" olarak yeniden adlandırıldı; sayıları değişmedi.
- **Discussion:**
  - Yeni §Main finding. STFT'nin 20 dB'deki düşüşü ve P2/RP gözlemleri *exploratory* etiketli.
  - Maliyet bölümüne baseline karşılaştırması eklendi.
  - İstatistik bölümü birincil sonuçla güncellendi.
  - Önceki bildiri bölümü birincil Connectogram doğruluğunu (0.948 ± 0.018) veriyor.
  - Limitations'a eklenenler: 1D-ResNet'in ön-eğitimsiz olması, STFT parametrelerinin a priori olması, iki aşama (v1/v2, tek tohum), post hoc gözlemler.
- **Conclusion:** yeni çerçeveyle yeniden yazıldı.
- **Sayı denetimi:** `scripts/12_check_numbers.py` Faz 9 sayılarına genişletildi. 152/152 kontrol geçti; eski özetteki tek kontrol kaldırıldı. PDF'ler hatasız derlendi (main 18 sayfa).
- **Faz 16'ya kalan çerçeve işleri:** Faz 11–15 sonuçlarının eklenmesi, RQ yapısı, ikincil (v1, tek tohum) analizlerin Faz 9 verisiyle yeniden üretilip üretilmeyeceği kararı, dergi şablonu ve sınırları (özet şu an ~280 kelime).

### Faz 16'ya devredilen yazar maddeleri
1. Sönmez 2026 tam metni (kapalı erişim).
2. ICADA 2025 basılı başlığının teyidi.
3. Hedef dergi + MJL çeyreği, İKÇÜ telif politikası, Zenodo DOI/repo URL, finansman, çıkar çatışması, CRediT. ~~Andrzejak 2001 N/F konumları~~ → çözüldü 2026-12-09 (aşağıda).

### Andrzejak 2001 set konumları (2026-12-09)
- Methods'taki `[CHECK: set locations …]` işareti kaldırıldı.
- Tam metin okunamadı: APS sayfası giriş istiyor, yazar sitesindeki kopya 403 verdi. Bonn indirme sayfasında set konumları yazmıyor.
- Bu yüzden cümle yalnız açık erişimli özetin söylediklerine indirildi: yüzey/kafa içi ayrımı; interiktal setlerin nöbet odağının içinden ve dışından kaydedildiği; S'nin nöbet kayıtları olduğu.
- N ile F'den hangisinin odak içinden kaydedildiği yazılmıyor. İkisi de aynı interiktal sınıfta olduğu için analiz bu eşlemeye bağlı değil.
- Çıkarılan doğrulanmamış ayrıntılar: "five" volunteers/patients, "hippocampal formation of the opposite hemisphere", "all recording sites". P2 maddesi ve Discussion'da "electrode location between N, F and S" yerine "recording location between the interictal and ictal sets" yazıldı.

### Sapmalar
- Çerçeve yeniden yazımı planda Faz 16'daydı. Kullanıcı isteğiyle Faz 10'da yapıldı. Protokol, sonuç ve parametre değişmedi; yalnız metin değişti.
- Tarama Faz 10 onayından önceki oturumda (2026-12-07) çalıştırılmış ve commit'lenmemişti. Sonuçları değiştirmeden commit'lendi.

