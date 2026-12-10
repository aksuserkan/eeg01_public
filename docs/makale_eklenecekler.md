# Makaleye eklenecekler

Scientific Reports gönderiminden önce yazarların tamamlaması gerekenler (2026-12-11). Makalede bu yerler kırmızı `[CHECK]` ile işaretli.

`docs/reports/submission/` içindeki `manuscript.tex` otomatik üretilir; **orayı değil**, aşağıda adı geçen dosyaları düzenleyin. Tek istisna, elle yazılan `cover_letter.md`.

## 1. Makale beyanları

Dosya: `docs/reports/paper/sections/05_statements.tex`

- [x] **Funding:** "This research received no external funding." (2026-12-11, yazar beyanı)
- [x] **Competing interests:** "The authors declare no competing interests." (diğer yazarlar da teyit etmeli)
- [ ] **Author contributions:** S. Aksu'nun katkısı taslak olarak yazıldı; **G. Kutluana ve B. Akgül'ün katkıları** `[CHECK]` ile işaretli.
  - Metin:
- [ ] **Acknowledgements** (isteğe bağlı): boş kalacaksa başlık silinir.
  - Metin:

## 2. Depo adresi / DOI

- [ ] GitHub adresi ve Zenodo DOI:
  - `docs/reports/paper/sections/05_statements.tex` (Code availability)
  - `docs/reports/paper/sections/06_supplementary.tex` (S2)
- [ ] Depo şu an özel; yayın için erişime açılması gerekir. Açmadan önce git geçmişindeki eski iç deneme kayıtları için karar verilmeli.

## 3. Kapak mektubu

Dosya: `docs/reports/submission/cover_letter.md`

- [ ] Tarih
- [ ] Önerilen hakemler (ad ve iletişim) ve varsa istenmeyen hakemler
- [ ] Teyit: makale yayımlanmadı ve başka yerde değerlendirilmiyor
- [ ] Teyit: tüm yazarlar gönderimi onayladı
- [ ] Teyit: dergi editörüyle önceden görüşülmedi

## 4. Yazarların doğrulaması gereken, metinde yazılı ifadeler

Dosya: `docs/reports/paper/sections/04_methods.tex`

- [ ] **Dil modeli beyanı:** "yazarlar tasarıma karar verdi, makaleyi inceledi, sorumluluğu üstleniyor" ifadesi üç yazar için de doğru mu?
- [ ] **Etik beyanı:** "ek etik onay gerekmedi" ifadesi kurum kurallarına uyuyor mu? Bonn ve CHB-MIT özgün kayıtlarının onam/etik kurul bilgisi bulunamadı; dergi sorabilir.
- [ ] **Pilot deney cümlesi:** diğer yazarlar gördü mü?

## 5. Kaynak kontrolleri

- [ ] Sönmez 2026 tam metni: makaledeki ifade yalnız özete dayanıyor
- [ ] ICADA 2025 bildirisinin basılı başlığı (`aksu2025`)
- [ ] İKÇÜ (bildiri kitabı) telif hakkı politikası

## 6. Gönderim günü

- [ ] Clarivate Master Journal List'te SCIE durumu ve JCR çeyreği
- [ ] Güncel yayın ücreti ve kurum/TÜBİTAK desteği
- [ ] Alan uzmanına dış okuma (önerilir)

## Ekledikten sonra

Önce `docs/reports/paper/` içinde, sırayla `main` ve `supplementary` için `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`. Sonra depo kökünde:

```
python scripts/52_p16_submission.py
python scripts/51_p16_supplementary_package.py
python scripts/12_check_numbers.py
```
