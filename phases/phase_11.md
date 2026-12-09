# Faz 11 — İstatistik genişletme: etki büyüklüğü, kalibrasyon, hata analizi (1–2 gün)

**Durum:** TAMAMLANDI (2026-12-09; Faz 12 onayı bekleniyor) · **Önkoşul:** Faz 10 raporu onaylandı · **Okunacaklar:** CLAUDE.md (Deneyler D1), `todo.md` §10 (istatistik kaynakları), `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 3, 13

**Eğitim yok.** Yalnız mevcut OOF olasılıklarını okur (D1, Faz 9 `d1b`, D3).

## Görevler
- [x] **Ön-kayıt:** analiz ailesi, birincil/ikincil sonlanımlar, düzeltme yöntemi `docs/reports/preregistration_phase11.md`'ye yazılır ve sonuçtan önce commit'lenir.
- [x] **Etki büyüklüğü + CI:** tüm yöntem çiftleri (Faz 9 ile 6 yöntem) için ortalama fark, paired bootstrap %95 CI (segment birimi, yakın-duplikat grupları birlikte örneklenir, B = 10 000). Nadeau-Bengio sonuçlarıyla yan yana tablo. Metinde "anlamlı değil ≠ eşdeğer" ayrımı. *(Tabloda `verdict` sütunu; makale metnine aktarım Faz 16.)*
- [x] **Eşdeğerlik (isteğe bağlı, ön-kayıtlıysa):** TOST, marj ±0.02 macro-F1. Yalnız ön-kayıtta varsa raporlanır.
- [x] **Kalibrasyon:** Brier, ECE (15 bin), güvenilirlik diyagramı; temiz ve 10/20 dB.
- [x] **Hata analizi:**
  - set bazında hata (Z/O/N/F/S ayrı)
  - yanlış-negatif iktal segmentler (hangi yöntemlerde ortak?)
  - yöntemler arası hata örtüşmesi (Jaccard; ensemble potansiyeli yalnız betimsel)
  - yakın-duplikat gruplarındaki 11 segmentin hata oranı vs diğerleri
  - 10 dB'de "Healthy'ye kayma"nın set bazında dökümü
- [x] **Learning curves** figürü (`log.csv`'den; eğitim/val loss ve val F1, yöntem başına medyan ± IQR).
- [x] `scripts/12_check_numbers.py` yeni tablolara genişletilir.

## Çıktılar
`docs/results/stats_bootstrap_*.csv`, `calibration.csv`, `error_by_set.csv`, `error_overlap.csv`; `docs/figures/reliability.*`, `learning_curves.*`, `error_by_set.*`.

## Kabul / Durdurma
- Bootstrap tohumu sabit, yeniden üretim bit-bit. Hiçbir sayı elle yazılmadı.
- Bitince **Rapor**'u doldur, **Faz 12 için onay bekle**.

---
## Rapor

**Tarih:** 2026-12-09 · **Dal:** `phase-11` → `main` · **Ön-kayıt:** `docs/reports/preregistration_phase11.md`, commit `4c72f8b` (analizden önce). Eğitim yapılmadı; 1080 Faz 9 koşusunun (6 yöntem × 2 kol × 2 protokol × 15 split-fold × 3 tohum) `oof_pred.csv`, `d3b_pred.csv` ve `log.csv` dosyaları okundu.

### Yapılanlar ve çıktılar
- Kod: `src/eeg02/phase11.py` (ağırlıklı karışıklık matrisinden metrikler, ağırlıklı AUC, kümeli bootstrap, NB CI ve TOST, Brier/ECE), `tests/test_phase11.py` (6 test; birim ağırlıkta sklearn ile birebir, tamsayı ağırlık = segment çoğaltma), `scripts/25_p11_stats.py`, `scripts/26_p11_figures.py`, `scripts/12_check_numbers.py` (+13 kontrol).
- Sonuçlar (`docs/results/`): `stats_bootstrap_d1c.csv`, `stats_effects_d1c.csv`, `stats_tost_d1c.csv`, `calibration.csv`, `calibration_reliability.csv`, `error_by_set.csv`, `error_missed_ictal.csv`, `error_overlap.csv`, `error_neardup.csv`, `error_shift_10db.csv`, `learning_curves.csv`.
- Figürler (`docs/figures/`, png + pdf, 300 dpi): `reliability`, `learning_curves`, `learning_curves_p2`, `error_by_set`.
- Denetimler: tüm assert'ler geçti (nokta tahminleri = `d1b_summary`, NB p = `stats_ttest_d1b`, `d3b_pred` temiz satırları = OOF, yakın-duplikat grubu fold sınırını geçmiyor). İki ardışık çalıştırmada 11 CSV bit-bit aynı. `pytest tests/` 76/76, `12_check_numbers.py` 165/165.

### Ana sayılar (birincil hücre: P3, `lr_tuned`, macro-F1)
- **Etki büyüklüğü:** Connectogram − STFT = −0.032; gruplu bootstrap %95 CI [−0.042, −0.024] (Faz 9 grupsuz CI [−0.042, −0.024] ile aynı; 11 segmentlik gruplama etkisiz); NB %95 CI [−0.054, −0.011]; Holm p = 0.060. Anlamlı 5 çift Faz 9 ile aynı (NVG/HVG < STFT ve 1D-ResNet; RP < STFT).
- **Bootstrap ve NB aralıkları farklı şeyleri ölçüyor:** NB CI genişliği bootstrap CI'nın medyan 2.5 katı. Birincil hücrede 8 çiftte bootstrap CI sıfırı dışlıyor ama NB-Holm anlamlı değil. Segment bootstrap'ı yalnız test örneklemesini yansıtıyor, eğitim/bölme değişkenliğini değil. Makalede bootstrap CI anlamlılık kanıtı gibi yazılmamalı (Faz 16).
- **TOST (±0.02):** birincil hücrede **hiçbir çift eşdeğer değil** (en küçük ham p_TOST 0.144; Holm sonrası tümü 1.0). En yakın çift Connectogram − RP (Δ = 0.007): bootstrap %90 CI marj içinde ama NB-TOST p = 0.144 → "eşdeğer" denemez, yalnız "anlamlı fark yok".
- **Kalibrasyon (ECE, temiz → 20 dB → 10 dB):** STFT 0.020 → 0.099 → 0.170; 1D-ResNet 0.034 → 0.043 → 0.163; Connectogram 0.047 → 0.058 → 0.337; RP 0.051 → 0.059 → 0.196; HVG 0.064 → 0.122 → 0.512; NVG 0.065 → 0.088 → 0.359. Temizde sıralama doğruluk sıralamasıyla aynı. 10 dB'de graf görüntüleri (özellikle HVG) yüksek güvenle yanlış tahmin ediyor. P2'de 10 dB'de en düşük ECE RP (0.054), STFT en yüksek (0.223).
- **Set bazında hata (temiz, P3):** NVG/HVG'nin iktal hatası 0.19/0.17, diğerleri ≤ 0.06. Dört temsilde Z hatası 0.06–0.09, STFT 0.01.
- **10 dB'de Healthy'ye kayma (P3, N setinde Healthy payı):** HVG 0.98, NVG 0.78, Connectogram 0.76, RP 0.51, 1D-ResNet 0.21, STFT 0.10. Baseline'lar interiktali korurken iktali kaybediyor (S hatası STFT 0.76, 1D 0.56; RP 0.15).
- **Kaçırılan iktal segmentler (P3, hata ≥ 0.5):** S043 altı yöntemin beşinde; S016, S035, S090 dördünde. STFT'nin tutarlı hatalı segment sayısı 5, NVG 34.
- **Hata örtüşmesi:** koşu bazında Jaccard 0.07–0.32 (en yüksek NVG–HVG 0.32, en düşük RP–STFT 0.07). Çift "oracle" doğruluğu 0.964–0.995 (RP+STFT 0.995). Yalnız betimsel; ensemble eğitilmedi, iddia yok.
- **Yakın-duplikat 11 segment (P3):** hata NVG 0.21 vs 0.10, RP 0.17 vs 0.06; diğer yöntemlerde fark küçük ya da ters. n = 11, betimsel.
- **Öğrenme eğrileri:** tüm yöntemlerde eğitim kaybı ~10⁻³'e iniyor (eğitim verisi neredeyse ezberleniyor). STFT en hızlı yakınsıyor ve en erken duruyor (tüm koşular ≤ 26. epoch); val-kaybı STFT ~0.03, NVG/HVG ~0.4.

### Sapmalar
1. **Eksik val_loss:** Faz 9'da yeniden kullanılan Faz 4 koşularının (lr = 1e-4, t = 0) `log.csv` dosyalarında val_loss sütunu yok: P3'te 11, P2'de 16 koşu (yalnız NVG/HVG/RP). Val-kaybı eğrileri bu sütunu olan koşular üzerinden hesaplandı; `learning_curves.csv` her sütun için `_n` sayısını veriyor.
2. **Figür eşiği (ön-kayıtta yok, yalnız görsel):** öğrenme eğrileri, en az 5 koşunun sürdüğü epoch'larda çiziliyor; CSV tüm epoch'ları içeriyor. Güvenilirlik diyagramında ön-kayıttaki "< 10 tahminli bin çizilmez" kuralı uygulandı.
3. **AUC için TOST:** ±0.02 marjı macro-F1 için tanımlı; ön-kayıt diğer hücreleri ikincil olarak aynı kuralla raporluyor. P2 AUC'de 5 çift (`lr_tuned`) "eşdeğer" çıkıyor, ancak AUC ~0.99 tavanında olduğu için bu bilgi değeri düşük; makalede bu şekilde belirtilmeli.

### Beklenmedik bulgular
- Bootstrap–NB aralık farkı (yukarıda) Faz 9 karar kuralının da bir özelliği: COMPETITIVE ölçütü bootstrap CI'ya dayanıyor ve bu aralık dar. Karar değişmez (Senaryo C kesin), ama Faz 16'da Methods/Discussion'da açıkça yazılmalı.
- Gürültü altında graf görüntülerinin aşırı güveni, Faz 12 (renkli gürültü) ve Faz 14 (yapısal kararlılık) için doğrudan bir soru oluşturuyor; bu Faz 11 bulgusu keşifsel.

### Faz 16'ya devredilenler
Makale metnine aktarım: etki/TOST tablosu (ek materyal), kalibrasyon ve set bazında hata figürleri, "anlamlı değil ≠ eşdeğer" ile bootstrap–NB farkı paragrafı, öğrenme eğrileri (ek materyal).
