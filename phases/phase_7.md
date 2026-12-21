# Faz 7 — Makale taslağı (4–5 gün)

**Durum:** TAMAMLANDI (Faz 8 onayı bekleniyor) · **Önkoşul:** Faz 6 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Makale yapısı), `todo.md` §2.2 (L12), §10, `results/`, `figures/`

Metin **İngilizce**, taslak `reports/paper/` altında. Başlık: *A Comparative Evaluation of Graph-Based EEG Representations for Epileptic Seizure Classification*.

## Bölümler
- [x] **Abstract** (~250 kelime): problem, 4 temsil, ortak protokol (ResNet18, 3×5-fold), 3 deney, ana sayısal bulgular, sızıntı farkındalığı.
- [x] **1 Introduction:** epilepsi ve otomatik tespit; zaman serisi→graf/görüntü; adil karşılaştırma eksikliği ve EEG'de sızıntı; katkılar: (i) dört temsilin aynı protokolde karşılaştırması, (ii) hesaplama maliyeti, (iii) gürültü dayanıklılığı, (iv) sızıntıya karşı kontrollü protokol + modalite karıştırıcısını azaltan 2 sınıflı deney.
- [x] **2 Related Work:** görünürlük grafları ve EEG (Lacasa 2008, Luque 2009, Zhu 2014, Supriya 2016, Wang 2017); RP+CNN (Eckmann 1987, Marwan 2007, Hatami 2018); Connectogram (Türker & Aksu 2022, bildiri) ve çok katmanlı ağlar (Zou 2019); Bonn çalışmaları ve sızıntı (Brookshire 2024, Saeb 2017, Kapoor & Narayanan 2023).
- [x] **3 Materials and Methods:** Bonn ve sınırlamalar; ön işleme; temsiller (tanım+denklem+parametre tablosu); ortak görüntü boyutu; CNN ve eğitim (hiperparametre tablosu); değerlendirme protokolü ve sızıntı önlemleri (şema figürü); D1–D3 tasarımı; istatistik.
- [x] **4 Experimental Results:** P3, P2, hesaplama maliyeti, gürültü, (varsa) ablasyonlar.
- [x] **5 Discussion:** temsil özellikleri ve sonuçlar (zaman bilgisi, çok ölçek, kuantizasyon–gürültü); doğruluk–maliyet; P3 vs P2 ve modalite karıştırıcısı; **önceki bildirinin %98.67'si farklı protokol, doğrudan karşılaştırılmaz — açıkça yaz**; sınırlamalar (tek veri seti, hasta kimliği yok, tek kanal, beyaz gürültü); gelecek (CHB-MIT/Siena).
- [x] **6 Conclusion.** Ek materyal: fold tabloları, kod/veri erişimi, tekrar üretilebilirlik listesi.

## Kurallar
- "Segment-level, subject-dependent evaluation" ifadesi açık; sonuçlar hasta-bağımsız genelleme olarak sunulmaz. Metindeki her sayı `results/`'tan gelir.
- **Kaynak künyeleri (cilt/sayfa/yıl) eklenmeden önce tek tek doğrulanır**; doğrulanamayanı işaretle, uydurma.
- Bölüm bölüm yaz; her bölüm bitince kısa özet ver.

## Kabul
- Tüm bölümler + figür/tablo referansları tamam; doğrulanmamış künye listesi Rapor'da. **Rapor**'u doldur, **Faz 8 için onay bekle**.

---
## Rapor
**Tarih:** 2026-11-27 · **Sonuç:** Tüm bölümler (Abstract–6 Conclusion + Ek materyal) İngilizce LaTeX taslağı olarak yazıldı; `pdflatex` + `bibtex` hatasız derleniyor (23 sayfa, tanımsız atıf/referans yok, ~7 800 kelime). Protokol, deney veya sonuç değişmedi; yeni eğitim/değerlendirme çalıştırılmadı.

### Çıktılar (`/mnt/data/datasets/eeg01/reports/paper/`)
- `main.tex` (genel `article` sınıfı; dergi şablonu Faz 8'de), `sections/00_abstract … 07_supplementary.tex`, `refs.bib` (37 künye, her birinin üstünde doğrulama notu), `numbers.md` (metindeki her sayının `results/` kaynağı), `main.pdf`.
- Tablolar `\input{../../results/tables/*.tex}` ile doğrudan otomatik üretilen dosyalardan alınıyor (Tablo 3–7, 5, 6, S1–S2); elle sayı yazılmadı. Figürler `figures/*.pdf`. Yeni figür: protokol şeması (TikZ, Fig. 2). Elle yazılan tablolar yalnız parametreler: temsil parametreleri (Tablo 1) ve hiperparametreler (Tablo 2).
- Not: taslak CLAUDE.md dizin düzenine uygun olarak veri kökünde, **git dışında**. Sürüm takibi isterseniz depoya (ör. `paper/`) taşınabilir.

### Kod değişiklikleri (depo, `phase-7` → `main`)
- `scripts/10_paper_numbers.py` (yeni, yalnız mevcut tahminleri okur): `results/d3_confusion.csv` (Faz 5 raporundaki "Healthy'ye kayma" oranları artık dosyada; değerler rapordakiyle aynı), `results/tables/tableS1_fold_f1_{P3,P2}.tex`.
- `scripts/09_report.py`: üretilen LaTeX başlıklarında `_` kaçışı (`AUC_F1`, `p_holm` pdflatex'i kırıyordu). Yeniden çalıştırıldı: **tüm CSV'ler bit düzeyinde aynı** (md5); yalnız `stats_summary.json` commit hash'i güncellendi (`c324813`, dirty=False).

### Metindeki ana sayılar (hepsi `results/`'tan)
P3 macro-F1: Connectogram 0.948 ± 0.018, RP 0.929, HVG 0.923, NVG 0.905; P2: RP 0.967, Connectogram 0.959, HVG 0.911, NVG 0.885; genlik LR P3 0.648 / P2 0.936. Düzeltilmiş t-testinde Holm sonrası anlamlı çift yok; Friedman/Nemenyi/McNemar tutarlı sıralama. Dönüşüm 0.60 / 1.78 / 5.87 / 99.94 ms (Connectogram ≈3/10/170× hızlı). 10 dB P3 F1: RP 0.763, NVG 0.593, Connectogram 0.581, HVG 0.382.

### ⚠ Karar gerektiren tutarsızlık — %98.67
CLAUDE.md ve faz dosyası önceki bildirinin sonucunu **%98.67** olarak veriyor; ancak yereldeki bildiri kaynakları (`/mnt/data/yedek/.../ICADA2025/eeg_connectogram.{tex,pdf}`) **%91.00** (ResNet50, 3 sınıf) diyor. Metinde %98.67 yazıldı ve kırmızı `[CHECK]` ile işaretlendi. Hangi sürümün (yayımlanan bildiri?) ve hangi sayının atıf yapılacağını onaylayın. Bildiride görülen protokol farkları metne yazıldı: bölmeden önce sinyal düzeyinde Gauss gürültüsüyle ×2 ve üç jump setiyle ×3 çevrimdışı çoğaltma (3000 görüntü), geometrik augmentation, tek train/test bölmesi.

### Künye doğrulaması
- **Doğrulandı (35 tam, 1 kısmi — Hatami):** Crossref DOI kaydı veya yayıncının kendi kaydıyla (JMLR BibTeX: Cawley 2010, Demšar 2006; arXiv: Loshchilov ICLR 2019; PyPI: ts2vg 1.2.5) cilt/sayı/sayfa/yıl/yazarlar teyit edildi. todo.md §10'daki tüm künyeler doğru çıktı.
- **Doğrulanamayanlar (işaretli):**
  1. `aksu2025` — bildiri kitabı adı, sayfa, yayıncı, DOI bilinmiyor (yalnız yazar el yazmasıyla karşılaştırıldı). Konferans adı "ICADA 2025" tahmini → `[CHECK]`.
  2. `holm1979` — Scand. J. Stat. 6(2):65–70; Crossref'te kaydı yok, JSTOR'dan kontrol edilmeli.
  3. `hatami2018` — SPIE makale numarası 106960Y Crossref'te "p23" görünüyor; Faz 8'de teyit.
- **Tam metinden teyit edilmesi gereken içerik iddiaları (`[CHECK]` ile işaretli):** Fiest 2017 prevalans (7.6/1000); Andrzejak 2001'deki C/D/E elektrot konumları (L12; Bonn sayfasında yok, sayfa yalnız 173.61 Hz ve 0.5–85 Hz'i teyit ediyor); Zhu 2014 / Supriya 2016 / Wang 2017 yöntem özetleri. Brookshire 2024'teki "%27" ve "~14 puan" todo.md'den alındı, tam metinden ayrıca bakılmadı.
- Diğer `[CHECK]`: yazar listesi/sıra/kurumlar, kod deposu URL/DOI.

### Sapmalar / notlar
- Ablasyon yapılmadığı için Bölüm 4.6 bunu belirtiyor (opsiyonel ablasyonlar Faz 2/5'te onaylanmamıştı).
- Tartışmadaki mekanizma açıklamaları (havuzlamanın NVG/HVG bilgisini silmesi, 10 dB'de Healthy'ye kaymanın yüksek frekans/modalite benzerliği) açıkça **hipotez** olarak yazıldı; test edilmedi.
- Figür/tablolar taslakta belge sonuna yığılıyor ve 5 overfull hbox var (geniş tablolar); yerleşim Faz 8'in işi.

**Faz 8 için açık onay bekleniyor.**
