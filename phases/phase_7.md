# Faz 7 — Makale taslağı (4–5 gün)

**Durum:** DEVAM EDİYOR · **Önkoşul:** Faz 6 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Makale yapısı), `todo.md` §2.2 (L12), §10, `results/`, `figures/`

Metin **İngilizce**, taslak `reports/paper/` altında. Başlık: *A Comparative Evaluation of Graph-Based EEG Representations for Epileptic Seizure Classification*.

## Bölümler
- [x] **Abstract** (~250 kelime): problem, 4 temsil, ortak protokol (ResNet18, 3×5-fold), 3 deney, ana sayısal bulgular, sızıntı farkındalığı.
- [x] **1 Introduction:** epilepsi ve otomatik tespit; zaman serisi→graf/görüntü; adil karşılaştırma eksikliği ve EEG'de sızıntı; katkılar: (i) dört temsilin aynı protokolde karşılaştırması, (ii) hesaplama maliyeti, (iii) gürültü dayanıklılığı, (iv) sızıntıya karşı kontrollü protokol + modalite karıştırıcısını azaltan 2 sınıflı deney.
- [x] **2 Related Work:** görünürlük grafları ve EEG (Lacasa 2008, Luque 2009, Zhu 2014, Supriya 2016, Wang 2017); RP+CNN (Eckmann 1987, Marwan 2007, Hatami 2018); Connectogram (Türker & Aksu 2022, bildiri) ve çok katmanlı ağlar (Zou 2019); Bonn çalışmaları ve sızıntı (Brookshire 2024, Saeb 2017, Kapoor & Narayanan 2023).
- [x] **3 Materials and Methods:** Bonn ve sınırlamalar; ön işleme; temsiller (tanım+denklem+parametre tablosu); ortak görüntü boyutu; CNN ve eğitim (hiperparametre tablosu); değerlendirme protokolü ve sızıntı önlemleri (şema figürü); D1–D3 tasarımı; istatistik.
- [ ] **4 Experimental Results:** P3, P2, hesaplama maliyeti, gürültü, (varsa) ablasyonlar.
- [ ] **5 Discussion:** temsil özellikleri ve sonuçlar (zaman bilgisi, çok ölçek, kuantizasyon–gürültü); doğruluk–maliyet; P3 vs P2 ve modalite karıştırıcısı; **önceki bildirinin %98.67'si farklı protokol, doğrudan karşılaştırılmaz — açıkça yaz**; sınırlamalar (tek veri seti, hasta kimliği yok, tek kanal, beyaz gürültü); gelecek (CHB-MIT/Siena).
- [ ] **6 Conclusion.** Ek materyal: fold tabloları, kod/veri erişimi, tekrar üretilebilirlik listesi.

## Kurallar
- "Segment-level, subject-dependent evaluation" ifadesi açık; sonuçlar hasta-bağımsız genelleme olarak sunulmaz. Metindeki her sayı `results/`'tan gelir.
- **Kaynak künyeleri (cilt/sayfa/yıl) eklenmeden önce tek tek doğrulanır**; doğrulanamayanı işaretle, uydurma.
- Bölüm bölüm yaz; her bölüm bitince kısa özet ver.

## Kabul
- Tüm bölümler + figür/tablo referansları tamam; doğrulanmamış künye listesi Rapor'da. **Rapor**'u doldur, **Faz 8 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulur.)_
