# Hedef dergi seçimi

**Karar (2026-12-11):** **Scientific Reports** (Springer Nature). **Yedek:** PLOS ONE.
Seçim ölçütünü kullanıcı belirledi: *yayınlanma ihtimali en yüksek dergi*. Seçim Claude'a bırakıldı.

Güven işaretleri: **[R]** derginin/yayıncının resmi sayfası · **[İ]** ikincil kaynak · **[?]** doğrulanmadı · **[D]** kaynaksız değerlendirme.

## 1. Makalenin dergi seçimini belirleyen özellikleri

| Özellik | Dergi seçimine etkisi |
|---|---|
| Sonuç **negatif**: hiçbir temsil baseline'lara üstünlük göstermedi | Yenilik veya performans artışı arayan dergilerde editör reddi riski yüksek |
| Güçlü yön yöntem: ön-kayıt, sızıntı kontrolü, eşit ayar bütçesi, açık kod | Değerlendirmesi bilimsel geçerliliğe dayanan dergiler avantajlı |
| Yeni bir yöntem önerilmiyor | "Novelty" ölçütü olan dergiler elenir |
| Bonn küçük ve hasta kimliği yok; CHB-MIT tek kanal, düşük performans | Klinik fayda bekleyen dergiler uygun değil |
| Kapsam disiplinlerarası (EEG + derin öğrenme + istatistik) | Geniş kapsamlı dergi uygun |

## 2. Ölçütler (önem sırasıyla)

1. **Negatif sonucu açıkça kabul etme** (eleyici).
2. **Yalnız bilimsel geçerliliğe göre değerlendirme**; önem/yenilik aranmaması (eleyici).
3. **Kabul oranı.**
4. **SCI indeksi** (proje koşulu).
5. **Kapsam uyumu**: benzer EEG çalışmalarının yayımlanmış olması.
6. **Biçim sınırlarına uyum maliyeti.**
7. **Ücret (APC).** Tek başına eleyici sayılmadı.

## 3. Adayların karşılaştırması

| Dergi | Negatif sonuç | Yalnız geçerlilik | Kabul oranı | Etki faktörü | APC | Sonuç |
|---|---|---|---|---|---|---|
| **Scientific Reports** | Evet, açıkça [R1] | Evet [R1] | ≈ %50 (2022 tarihli bilgi) [İ1] | 4.9 (2025) [R2] | ≈ 2700–2850 USD [?] | **Seçildi** |
| PLOS ONE | Evet, açıkça [R3] | Evet [R4] | ≈ %26 (2025) [İ2] | ≈ 2.8 [İ] | ≈ 2477 USD [İ] | Yedek |
| IEEE Access | Belirtilmiyor | Teknik doğruluk; yenilik tek ölçüt değil [R5] | %27 [R5] | 3.6 (2024) [R5] | 2075 USD [R5] | Elendi: oran düşük, karar ikili (kabul/ret) |
| PeerJ Computer Science | [?] | [?] | [?] | [?] | 1395–1995 USD, çelişkili [İ] | Elendi: ölçütler doğrulanamadı |
| CBM, BSPC, CMPB, JBHI, J. Neural Eng. | [?] | Yenilik/uygulama katkısı bekleniyor [D] | araştırılmadı | araştırılmadı | araştırılmadı | Elendi [D]: negatif sonuç riski; CBM'de ayrıca Sönmez 2026 ile örtüşme |

## 4. Neden Scientific Reports?

1. **İki eleyici ölçütü de resmi metinle karşılıyor.** Hakem rehberi, makalelerin önem veya etkiye göre değerlendirilmediğini ve "report negative results" olan çalışmaların yayımlandığını yazıyor [R1].
2. **Kabul oranı adaylar içinde en yüksek görünen.** Yine de ≈ %50 rakamı eski ve ikincil kaynaktan; kesin kabul edilmemeli.
3. **Kapsam uyuyor.** Bonn üzerinde derin öğrenmeyle nöbet sınıflandırması yapan ve makalede atıf verdiğimiz Kashefi Amiri ve ark. (2025) bu dergide yayımlandı.
4. **İndeks ve görünürlük.** Web of Science'ta dizinleniyor [R6].
5. **Biçim uygun.** Methods için sözcük sınırı yok; ayrıntılı protokolümüz ana metin sınırını zorlamıyor [R7].

**Neden PLOS ONE yedek?** Ölçüt 1 ve 2'de eşdeğer, hatta negatif sonuç politikası daha açık. Geride kalmasının nedeni kabul oranı ve etki faktörü. Ret gelirse metin büyük ölçüde aynı kalarak oraya gönderilebilir.

## 5. Riskler

- **Ret gerekçesi adayları:** tek CNN mimarisi, Bonn'un küçüklüğü, CHB-MIT'te tek kanal, birincil testin "inconclusive" çıkması.
- **Pilot çalışma beyanı:** Methods'ta her iki veri setinde önceden yayımlanmamış pilot deney yapıldığı yazılı. Hakem ön-kaydın değerini sorgulayabilir; beyan etmemek daha büyük bir risk olurdu.
- **Ücret:** Springer Nature'ın TÜBİTAK anlaşmasında 2026 kotası dolmuş [İ3]. Muafiyet ve 2027 koşulları gönderimden önce sorulmalı.

## 6. Derginin sınırları ve makalenin durumu

Sayım `scripts/12_check_numbers.py` içinde otomatik yapılır. Kaynak: [R7].

| Koşul | Sınır | Makale |
|---|---|---|
| Başlık | ≤ 20 sözcük | 20 |
| Özet | ≤ 200 sözcük, yapılandırılmamış, kaynaksız | 200 (2026-12-21; sınırda) |
| Ana metin (Methods hariç) | ≤ 4500 sözcük | 4454 (2026-12-21) |
| Figür + tablo | ≤ 8 | 8 (4 figür + 4 tablo) |
| Anahtar sözcük | ≤ 6 | 6 |
| Kaynak | ≤ 60 (esnek) | 42 |
| Discussion | alt başlıksız (öneri) | uygun |
| Bölüm sırası | Introduction, Results, Discussion, Methods | uygun |
| Uzunluk | ideal olarak ≤ 11 dizgili sayfa | dizgi sonrası belli olur |

## 7. Gönderimden önce yapılacaklar (yazarlardan)

- [ ] Clarivate Master Journal List'te SCIE durumu ve JCR çeyreği (gönderim günü)
- [ ] Güncel APC ve kurum/TÜBİTAK desteği
- [x] Sorumlu yazar ve e-posta
- [x] Finansman, çıkar çatışması, yazar katkıları; teşekkür başlığı silindi
- [x] Etik beyanı (iki açık veri seti için)
- [x] **Büyük dil modeli kullanım beyanı:** dergi, kullanımın Methods'ta belirtilmesini istiyor [R7]
- [x] Depo URL'si: https://github.com/aksuserkan/eeg01_public (Code availability ve S2, 2026-12-21)
- [ ] Zenodo DOI (isteğe bağlı; `docs/zenodo.md`)
- [ ] Kapak mektubu: taslak hazır (`docs/reports/submission/cover_letter.md`); hakem önerileri ve teyitler yazarlardan

## 8. Kaynaklar (erişim: 2026-12-11)

- [R1] Hakem rehberi: https://www.nature.com/srep/guide-to-referees
- [R2] Etki ölçütleri: https://www.nature.com/srep/journal-impact
- [R3] PLOS ONE yayın ölçütleri: https://journals.plos.org/plosone/s/criteria-for-publication
- [R4] PLOS ONE dergi bilgisi: https://journals.plos.org/plosone/s/journal-information
- [R5] IEEE Access: https://ieeeaccess.ieee.org/about/ ve hakem bilgi formu (2025)
- [R6] Dergi hakkında: https://www.nature.com/srep/about
- [R7] Yazım kuralları: https://www.nature.com/srep/author-instructions/submission-guidelines
- [İ1] https://manusights.com/blog/scientific-reports-acceptance-rate
- [İ2] https://manusights.com/blog/plos-one-acceptance-rate
- [İ3] https://kutuphane.atauni.edu.tr/wp-content/uploads/2026/06/OKU-YAYIMLA-ANLASMASI-YENI-26.06.2026.pdf
