# Makaleye eklenecekler

Scientific Reports gönderiminden önce yazarların tamamlaması gerekenler (2026-12-11). Makalede bu yerler kırmızı `[CHECK]` ile işaretli.

`docs/reports/submission/` içindeki `manuscript.tex` otomatik üretilir; **orayı değil**, aşağıda adı geçen dosyaları düzenleyin. Tek istisna, elle yazılan `cover_letter.md`.

## 1. Makale beyanları

Dosya: `docs/reports/paper/sections/05_statements.tex`

- [x] **Funding:** "This research received no external funding." (2026-12-11, yazar beyanı)
- [x] **Competing interests:** "The authors declare no competing interests." (diğer yazarlar da teyit etmeli)
- [x] **Author contributions:** eklendi (2026-12-11, kullanıcı onayı)
- [x] **Acknowledgements:** başlık silindi (2026-12-11, kullanıcı kararı)

## 2. Depo adresi / DOI

- [x] GitHub adresi: https://github.com/aksuserkan/eeg01_public (2026-12-21; Zenodo DOI isteğe bağlı, `docs/zenodo.md`)
  - `docs/reports/paper/sections/05_statements.tex` (Code availability)
  - `docs/reports/paper/sections/06_supplementary.tex` (S2)
- [x] Depo açık: eeg01_public, yeniden yazılmış geçmişle (2026-12-21). Ek Tablo S14'teki hash'ler bu depoda bulunuyor.

## 3. Kapak mektubu

Dosya: `docs/reports/submission/cover_letter.md`

- [ ] Tarih: gönderim günü yazılır (mektupta `[CHECK]`)
- [ ] Önerilen hakemler (ad ve iletişim) ve varsa istenmeyen hakemler
- [x] Teyit: makale yayımlanmadı ve başka yerde değerlendirilmiyor
- [x] Teyit: tüm yazarlar gönderimi onayladı
- [x] Teyit: dergi editörüyle önceden görüşülmedi

## 4. Yazarların doğrulaması gereken, metinde yazılı ifadeler

Dosya: `docs/reports/paper/sections/04_methods.tex`

- [x] **Dil modeli beyanı:** "yazarlar tasarıma karar verdi, makaleyi inceledi, sorumluluğu üstleniyor" ifadesi üç yazar için de doğru (2026-12-11, kullanıcı teyidi; metin "All authors" yapıldı)
- [x] **Etik beyanı:** "ek etik onay gerekmedi" ifadesi kurum kurallarına uyuyor (2026-12-11, kullanıcı teyidi; metne eklendi). Not: Bonn ve CHB-MIT özgün kayıtlarının onam/etik kurul bilgisi bulunamadı; dergi sorabilir.
- [x] **Pilot deney cümlesi:** diğer yazarlar gördü (2026-12-11, kullanıcı teyidi)

## 5. Kaynak kontrolleri

- [x] Sönmez 2026 tam metni okundu (2026-12-11): ifade doğru; "özete göre" kaydı kaldırıldı, CHB-MIT deneyi eklendi
- [x] ICADA 2025 bildirisinin basılı başlığı (`aksu2025`): *Connectogram: A Novel Time-Aware Graph Representation for EEG-Based Epileptic Seizure Detection* (2026-12-11, kullanıcı teyidi; `refs.bib` ile aynı)
- [x] İKÇÜ (bildiri kitabı) telif hakkı politikası: kamuya açık web sayfasında bağımsız bir politika metni yayımlanmamış (2026-12-11, kullanıcı bilgisi). Not: bu, yeniden kullanım izni anlamına gelmez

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
