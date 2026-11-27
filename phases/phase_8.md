# Faz 8 — İç gözden geçirme ve dergi formatı (~2 gün)

**Durum:** TAMAMLANDI · **Önkoşul:** Faz 7 raporu onaylandı · **Okunacaklar:** `reports/paper/`, `todo.md` §9 (kontrol listesi)

## Görevler
- [x] Tekrar üretilebilirlik kontrol listesi (`todo.md` §9): fold dosyaları + tohumlar + config + commit hash `reports/`'ta; test fold'u karar için kullanılmadı (loglardan doğrula); segment türevleri tek fold (assert); gürültü yalnız test (assert); yöntemler arası aynı fold/hiperparametre/ayar bütçesi.
- [x] Sayı tutarlılığı: metin ↔ tablolar ↔ `results/*.csv`.
- [x] Atıf ve künye doğrulaması tamamlanır (Faz 7'de işaretlenenler).
- [x] Dil düzeltme (İngilizce), kısaltma/terim tutarlılığı, figür etiketleri ve alt yazıları.
- [x] Dergi formatı (hedef dergi şablonu, kullanıcıdan alınır), kod/veri erişilebilirlik ifadesi, ek materyal paketi.

## Kabul
- Kontrol listesi tam; açık madde kalmadı veya Rapor'da listelendi. **Rapor**'u doldur ve kullanıcıya teslim et.

---
## Rapor
**Tarih:** 2026-11-27 · **Sonuç:** Beş görev tamamlandı. Kontrol listesi 5/5 geçti, metindeki 109 sayı kontrolünün hepsi geçti. Makale IEEEtran (journal) formatında: 13 sayfa, ek materyal 2 sayfa; hata, tanımsız atıf/referans veya overfull yok. Yeni eğitim/değerlendirme çalıştırılmadı; protokol ve sonuçlar değişmedi (sonuç CSV'leri 34/34 dosya md5-aynı).

**Kullanıcı kararları (bu fazda):** Hedef format **IEEE (IEEEtran journal)**. Önceki bildiri sonucu **%91** (yerel bildiri metni; CLAUDE.md ve todo.md'deki %98.67 notu düzeltildi).

### 1. Tekrar üretilebilirlik denetimi — `scripts/11_repro_check.py` (salt okunur)
- Çıktı: `reports/repro/`: `splits/` (30 fold dosyasının kopyası), `splits_sha256.csv`, `common.yaml`, `run_manifest.csv` (120 run: tohumlar, commit, epoch, durma nedeni), `checklist.json`.
- C1 arşiv ✔ · C2 test hiçbir kararda kullanılmadı ✔ (log yalnız train/val sütunları; 120/120 best_epoch = ilk val argmax; 120/120 durma = sabır 10; OOF seg_id = test listesi) · C3 tek fold ✔ (30 split, gruplu sızıntı yok, her tekrarda test fold'ları 500/300 segmenti tam bölüyor, 64 önbellek dizininde tek görüntü/segment) · C4 gürültü yalnız test ✔ (1920 koşul) · C5 aynı fold/tohum/ayar ✔ (tek train config, tek common.yaml hash'i).
- Not: 102 run `dirty=True` (Faz 4 raporunda açıklanan izlenmeyen eval scriptleri). Denetim, eğitimle ilgili tüm dosyaların (`train/data/reps/splits/config`, `configs/`, `03/04` scriptleri) `f639bee` ile HEAD arasında **değişmediğini** git ile doğruluyor.
- Küçük gözlem: `train.py` sınıf sayısını hesaplarken test etiketlerinin maksimumunu da kullanıyor. Bu yalnız yapısal (sınıf sayısı); denetim değerin eğitim etiketlerinden aynen çıktığını doğruluyor. Karar etkisi yok.

### 2. Sayı tutarlılığı — `scripts/12_check_numbers.py` (109 kontrol, `reports/repro/number_check.csv`)
- Metindeki her sayı `results/`'tan yeniden hesaplanıp metinde aranıyor; "p ≤ x" türü sınırlar gerçek değerlere karşı test ediliyor. Tablolar: 09/10 scriptleri yeniden çalıştırıldı, 34 dosya bit düzeyinde aynı.
- **Düzeltilen hatalar:** (a) 4 Holm sınırı yuvarlama nedeniyle katı olarak yanlıştı (≤0.014 → gerçek 0.0142; ≤0.022 → 0.0224; ≤0.012 → 0.0125). Hepsi `p<` + üst sınır biçimine çevrildi (`<0.015`, `<0.023`, `<0.026`, `<0.013`). (b) "P2'de RP her metrikte en yüksek" ifadesi ictal precision için yanlıştı (Connectogram 0.967 > RP 0.961) → "every metric in Table 4". (c) "40 kat daha az bellek" → gerçek 37.7× → "about 38 times".

### 3. Atıf/künye doğrulaması
- Doğrulandı: Holm 1979 (JSTOR 4615733, DOI 10.2307/4615733 eklendi); Hatami 2018 (SPIE 10696, 106960Y); Fiest 2017 (7.60/1000) → `[CHECK]` kaldırıldı; Brookshire 2024 tam metinden: 17/63 = %27.0, nöbette 79.1→65.1 (14.0 puan), Alzheimer 99.8→53.0; Supriya 2016 özeti doğru.
- Düzeltildi: Zhu 2014 → "mean degree and mean strength"; Wang 2017 → VG/HVG/DVG özellikleri, 29 zihinsel engelli hastanın uzun süreli kayıtları; Hatami için doğrulanamayan "unthresholded" ifadesi kaldırıldı.
- `aksu2025`: sertifikalardan **5th International Artificial Intelligence and Data Science Congress (ICADA), 24–25 Nisan 2025, Zonguldak Bülent Ecevit Üniversitesi** bilgisi alındı. Sunulan başlık "Connectogram: A Novel Time-Aware Graph Representation for EEG-Based Epileptic Seizure Detection" ve bib'e bu yazıldı. El yazmasındaki başlık bundan farklı.
- %91 paragrafı yerel bildiri metnine göre yeniden yazıldı: ResNet50; çevrimdışı gürültü ×2 ve jump setleri [1,3,5]/[3,5,7]/[5,7,11] ile ×3 çoğaltma; geometrik augmentation; tek bölme.

### 4. Dil ve terim
- Amerikan yazımına geçildi (IEEE): normalized, labeled, realization, color, artifact, optimizer vb. `aspell en_US` taramasında yalnız teknik terimler kaldı.
- Kısaltmalar ilk kullanımda açıldı (özette EEG/CNN/SNR; ROC-AUC; CV kısaltması kaldırıldı).
- Figür etiketleri "mean ± s.d." ve "repetitions" olarak metinle eşitlendi (`08_d3_figures.py`, `09_report.py` yeniden çalıştırıldı, CSV'ler aynı).
- Methods (kontrol 7) ve Ek S3'e denetim cümlesi eklendi. "No number entered by hand" ifadesi doğru hâliyle değiştirildi (metin sayıları script ile doğrulanıyor).

### 5. IEEE formatı ve paket
- `main.tex` → `IEEEtran[journal]`, `cite` + `IEEEtran.bst`, `\IEEEPARstart`, `IEEEkeywords`, yazarların `\thanks` ile kurum bilgisi (Bartın Üniversitesi; el yazmasından). Özet 234 kelime (≤250). Geniş tablo/figürler `table*`/`figure*`, `subfig`.
- Yeni `sections/08_availability.tex` (Data and Code Availability). Ek materyal ayrı belge `supplementary.tex` (`xr-hyper` ile ana metne referans) → `supplementary.pdf`.
- Paket: `reports/supplementary_package/` + `.zip` (73 dosya: supplementary.pdf, tüm results CSV/JSON, fold dosyaları, config, run manifest, denetim çıktıları, env/hardware, README).
- Faz 7 sürümü yedeklendi: `reports/paper_phase7_backup/`.

### Açık maddeler (kullanıcı girdisi gerekiyor; metinde kırmızı `[CHECK]`)
1. **Yazar sırası ve kurumlar** (ICADA el yazmasından alındı; e-posta: aksu@bartin.edu.tr).
2. **Kod deposu URL/DOI** (Data Availability + Ek S2).
3. **Andrzejak 2001 set konumları** (N = karşı hemisfer hipokampus, F = epileptojenik bölge). İkincil kaynakların çoğu bu eşleştirmeyi veriyor, birkaçı tersini. Birincil tam metin ücretli erişimde olduğu için okunamadı; makale Sec. II'den teyit edilmeli.
4. **aksu2025** bildiri kitabı başlığı, sayfa ve DOI hâlâ yok; yayımlanan başlığın sertifikadaki mi el yazmasındaki mi olduğu teyit edilmeli.
5. **Hedef IEEE dergisi:** `\markboth` genel ("Manuscript submitted to an IEEE journal"). Dergi belli olunca başlık satırı ve özet sınırı (ör. JBHI 200–250) kontrol edilmeli.

### Notlar
- Maliyet tablosu (Tablo VI, 20+ sütun) iki sütunlu düzende çok küçük ölçekleniyor. Okunurluk için iki tabloya bölünmesi önerilir; sayılar otomatik üretildiğinden `09_report.py`'de yapılmalı (bu fazda dokunulmadı).
- `reports/paper/` git dışında (CLAUDE.md dizin kuralı); değişiklikler yalnız veri kökünde. Sürüm takibi istenirse depoya taşınabilir.
- Kalan derleme uyarıları: iki sütunlu float'lardan kaynaklanan zararsız `Underfull \vbox` ve `T1/ptm/m/scit` font uyarısı.
