# Faz 16 — Makale yeniden yapılandırma ve gönderime hazırlık (3–5 gün)

**Durum:** DEVAM EDİYOR — onay 2026-12-11 · **Önkoşul:** Faz 15 raporu onaylandı (veya Faz 15 kullanıcı kararıyla atlandı) · **Okunacaklar:** CLAUDE.md (Makale yapısı), Faz 9–15 Rapor bölümleri, `docs/reports/reviewer_risks.md`

**Deney yok** (P2 maddeleri hariç; onay gerekir). Mevcut sürüm `docs/reports/paper_phase8_backup/`'a kopyalanır, sonra düzenlenir.

## Görevler
> **Not (2026-12-09, Faz 10):** Yedek `docs/reports/paper_phase8_backup/` alındı. Abstract, Introduction, katkılar, Related Work, Methods (baseline'lar, tasarım, ön-kayıt), Results (birincil karşılaştırma), Discussion ve Conclusion Faz 9 sonuçlarıyla Senaryo C-ii çerçevesine göre yeniden yazıldı (`phase_10.md` Rapor). Bu fazda kalan: Faz 11–15 sonuçlarının eklenmesi, RQ yapısı, ikincil analizlerin durumu ve aşağıdaki diğer maddeler.
- [x] **Çerçeve:** Faz 9 senaryosuna (A/B/C) ve Faz 10 başlık kararına göre Abstract, Introduction ve katkı listesi yeniden yazılır. Baseline sonuçları ana metinde, gizlenmeden ve yumuşatılmadan yer alır.
- [x] **Araştırma soruları:**
  - RQ1: güçlü baseline'lara göre temiz performans
  - RQ2: gürültü ve artefakt dayanıklılığı (+ mekanizma ilişkisi)
  - RQ3: maliyet ödünleşimi
  - RQ4: hasta-bağımsız sıralama korunumu (Faz 15 yapıldıysa)
- [x] **Results sırası:**
  1. doğrulanmış temsiller ve baseline'lar
  2. Bonn P3/P2 (6 yöntem, `fixed` + `lr_tuned`)
  3. CHB-MIT
  4. gürültü/artefakt + yapısal kararlılık + gürültüyle eğitim
  5. maliyet
  6. ablasyon
- [x] **Methods:** baseline tanımları, lr bütçesi, seed/split tasarımı, yeni gürültü türleri, ablasyon arama uzayı ve ön-kayıtlar (commit hash'leriyle).
- [x] **Discussion/Limitations:** desteklenen ilişkiler ile hipotezler ayrılır. 1D-ResNet'in ImageNet ön-eğitimsiz olduğu, Bonn segment-düzeyi değerlendirmenin iyimserliği, CHB-MIT tek kanal sınırı ve negatif bulgular yazılır.
- [x] Önceki bildiri (%91, ResNet50; `aksu2025`) ile ilişki ve bu çalışmanın ona göre genişlemesi yazılır. Yayımlanmamış iç denemeye atıf ya da gönderme yapılmaz (Faz 10 kararı: eeg02 bağımsız çalışma; CLAUDE.md).
- [x] `scripts/12_check_numbers.py` ve `11_repro_check.py` tüm yeni tablolara genişletilir. Tablolar ve figürler yalnız script çıktısından alınır.
- [x] Ek materyal paketi güncellenir: tüm config'ler, fold/hasta manifestleri, ön-kayıt dosyaları, ek figürler, `env.txt`.
- [ ] *(şablon ve sınırlar tamam; beyanlar, arşiv ve DOI yazardan bekleniyor)* Dergi şablonu (Faz 10'da seçilen), kelime/özet sınırları, beyanlar (yalnız kullanıcı girdisiyle), Zenodo arşivi ve DOI.
- [x] Dış okuma: bir alan uzmanına eleştirel okuma yaptırılması kullanıcıya hatırlatılır.
- [ ] **P2 (isteğe bağlı, her biri ayrı onay):** EfficientNet-B0 ile omurga kontrolü; Grad-CAM (Connectogram ve STFT); NVG/HVG için graf öznitelikli veya GNN sınıflandırıcı; Siena Scalp EEG.

### Revizyon (2026-12-11; `docs/revise.md`, kullanıcı onayı: A maddeleri + 40 Hz deneyi; başlık kalıyor)
- [x] R1: 40 Hz kontrolü ön-kaydı ve kodu (`preregistration_lp40.md`, `scripts/53_lp40_run.py`)
- [x] R2: 40 Hz eğitimi (540 koşu) ve analizi
- [x] R3: yeniden üretilebilir tanı analizleri (bant gücü LR, kümelenmiş bootstrap, CHB-MIT olay şans düzeyi)
- [x] R4: makale düzeltmeleri (A1–A6), tablolar, sayı denetimi
- [x] R6: NVG/HVG çizge öznitelikleri (kullanıcı onayı 2026-12-11; `preregistration_graph_features.md`, `scripts/56_graph_features.py`)
- [x] R5: depo hazırlığı (A7'nin yazar kararı gerektirmeyen kısmı), paketler
- [x] R7: ikinci omurga (EfficientNet-B0, `docs/revise.md` C3) ön-kaydı ve kodu (2026-12-14; `preregistration_effb0.md`, `scripts/57_effb0_run.py`, `scripts/58_effb0_analysis.py`; kuru analiz geçti)
- [x] R8: EfficientNet-B0 eğitimi (450 koşu), gecikme ölçümü ve analizi (kullanıcı onayı 2026-12-14)

## Kabul / Durdurma
- Sayı denetimi %100 geçti, tanımsız atıf/referans yok, `[CHECK]` kalmadı (ya da yalnız yazar girdisi bekleyen maddeler listelendi).
- Bitince **Rapor**'u doldur, kullanıcıya gönderim kontrol listesini sun.

---
## Rapor
**Tarih:** 2026-12-11 · **Durum:** ara rapor. Metin ve denetim görevleri tamam; yazar girdisi gerektiren gönderim maddeleri açık. Yeni deney yapılmadı.

### Yapılanlar
- **Makale:** ana metin 17 sayfa, ek materyal 11 sayfa, özet ≈ 220 kelime. Abstract, Introduction (RQ1–RQ4), Methods, Results, Discussion ve Conclusion Faz 9–15'e göre yazıldı.
- **Results sırası:** doğrulama → Bonn (RQ1) → CHB-MIT (RQ4) → gürültü (RQ2) → maliyet (RQ3) → ablasyon.
- **İkincil aşama** (dört temsil, tek tohum, eski Connectogram) ek materyal S4'e taşındı.
- **Ön-kayıt tablosu:** commit'ler ve hangi ön-kaydın sonuçlar görülmeden yazıldığı makalede.
- **Tablolar:** `scripts/50_p16_paper_tables.py` (8 tablo).
- **Sayı denetimi:** 165 → 210 kontrol, hata 0.
- **Yeniden üretim denetimi:** C1–C7 geçti (120 + 3544 koşu, 2445 seçim hash'i).
- **Ek paket:** `scripts/51_p16_supplementary_package.py` ile sıfırdan üretiliyor; artık ön-kayıtları ve CHB-MIT fold'larını da içeriyor.
- **Künye:** `guttag2010` (CHB-MIT, PhysioNet sayfasından doğrulandı).

### Scientific Reports dönüşümü (2026-12-11)
- **Şablon:** `sn-jnl` + `sn-nature` (Aralık 2024). IEEEtran sürümü git'te (`3b3b146`).
- **Yapı:** Related Work → Introduction; Conclusion → Discussion (alt başlıksız); Methods sonda.
- **Sayım:** başlık 20, özet 185, ana metin ≈ 3300 sözcük, 4 figür + 4 tablo. Ana PDF 18, ek materyal 15 sayfa.
- **Ek materyale taşınan (S7):** 3 figür, 5 tablo.
- **Başlık:** T1-C'nin 20 sözcüğe indirilmiş hali ("Images of EEG" → "EEG images").
- **Düzeltilen ifade:** Discussion'da P2 için "clearly outperformed" → "had higher means"; anlamlı fark yoktu.
- **Sayı denetimi:** 228 kontrol; dergi sınırları ve ek materyal numaraları da denetleniyor (PDF'ler önce derlenmeli).

### Gönderim paketi (2026-12-11)
- `scripts/52_p16_submission.py` → `docs/reports/submission/`: tek dosyalık `manuscript.tex` ve PDF'i, `Figure1–4.pdf`, `Supplementary_Information.pdf`, şablon dosyaları.
- `cover_letter.md`: elle yazılan taslak; hakem önerileri ve yazar teyitleri `[CHECK]`.
- Figür 3 lejantı metindeki adlarla eşitlendi (Frozen/Tuned arm).

### Sapmalar / notlar
- **Eski audit ifadesi düzeltildi:** "eğitim kodu koşulardan beri değişmedi" Faz 8'de doğruydu, kod sonra genişletildi. `11_repro_check.py` da `connectogram_v1` dizinine ve `val_loss` sütununa uyarlandı; kod farkı artık hata değil, kayıt.
- **Dirty koşular:** 3544 koşunun 1711'i `dirty`; ek materyalde açıkça yazıldı.
- **İç deneme izleri:** 2026-12-11'de çalışma ağacından kaldırıldı; git geçmişi yeniden yazılmadı (makaledeki ön-kayıt commit hash'leri geçerli kalsın diye).

### Açık (yazardan)
1. ~~Hedef dergi~~ → **Scientific Reports** (2026-12-11; seçimi kullanıcı Claude'a bıraktı). Yedek: PLOS ONE.
   - Gerekçe: dergi yalnız bilimsel geçerliliğe bakıyor ve negatif sonuçları açıkça kabul ediyor ("report negative results"). Kabul oranı adaylar içinde en yüksek görünen (≈ %50; 2022 tarihli bilgi, güncelliği doğrulanmadı). PLOS ONE ≈ %26 (ikincil kaynak), IEEE Access %27.
   - Ayrıntı: `docs/hedef_dergi.md`.
   - Açık: APC (≈ 2700–2850 USD, doğrulanmadı), gönderim günü Clarivate MJL'de SCIE durumu.
2. Depo URL'si ve Zenodo DOI (Code availability ve ek materyal S2).
3. Finansman, çıkar çatışması, CRediT: eklendi (2026-12-11); teşekkür başlığı silindi. Sorumlu yazar (S. Aksu), etik ve büyük dil modeli beyanları eklendi (2026-12-11); özgün kayıtların onam/kurul bilgisi kaynaklarda doğrulanamadı, metinde iddia edilmedi.
4. (Sönmez 2026 tam metni, ICADA 2025 basılı başlığı ve İKÇÜ telif politikası: 2026-12-11'de tamamlandı.)
5. Dış okuma: bir alan uzmanının eleştirel okuması önerilir.
6. P2 maddeleri (EfficientNet-B0, Grad-CAM, GNN, Siena): ayrı onay.
7. ~~Ön-kayıt beyanı~~ → kullanıcı onayıyla Methods'a eklendi (2026-12-11): "The authors had run unpublished pilot experiments on both datasets before registration."

### Revizyon (2026-12-11; `docs/revise.md`)
- **40 Hz kontrolü** (ön-kayıt `90ef44a`; 540 koşu, hepsi temiz commit'te, ≈ 33 dk): hüküm **GAP_SHRINKS**. P3'te STFT − Connectogram farkı 0.028 → 0.012 [−0.010, 0.034]; değişim −0.016 [−0.043, 0.012], p = 0.25, yani anlamlı değil. İki baseline P3'te yine dört görüntünün üstünde (1D-ResNet 0.960, STFT 0.948, en iyi görüntü 0.936).
- **Çizge öznitelikleri** (ön-kayıt `2654480`): NVG 0.941, HVG 0.939 (görüntü: 0.908, 0.917); Holm p = 0.18 ve 0.31, hüküm **UNRESOLVED**. Ortalama 8/8 hücrede görüntüden yüksek, STFT'den düşük.
- **Post hoc analizler** (`scripts/54_revision_analysis.py`): bant gücü LR (P3 0.946, P2 0.969), kümelenmiş bootstrap [−0.046, −0.021], CHB-MIT olay şans düzeyi (0.22–0.47), etkin SNR.
- **Makale:** A1–A6 uygulandı; özet 200, ana metin ≈ 4150 sözcük, 8 figür + tablo; ek materyalde yeni S8 (Tablo S17, S18). Başlık değişmedi (kullanıcı kararı).
- **Denetim:** sayı 259/259, test 145/145, yeniden üretim C1–C7 geçti (4084 koşu).
- **Depo:** README, `requirements.txt` (sürümlü), `CITATION.cff`; eski makale yedekleri çalışma ağacından kaldırıldı (git geçmişinde).
- **Yapılmayan:** ön-kayıtların özgün hallerinin ek pakete konması (kaldırılan iç deneme adını geri getirirdi; yerine `preregistrations/NOTE.txt` eklendi); `LICENSE` (seçim yazarların).

### İkinci omurga: EfficientNet-B0 (2026-12-14; post hoc, `preregistration_effb0.md`)
- **Koşular:** 450/450, tümü commit `6800cfe` (temiz ağaç), 2 worker, yaklaşık 56 dk. Çıktılar: `docs/results/effb0_{metrics,change,pairs,decision,latency}.*`, `tables/tableS8_effb0.tex`.
- **Birincil (P3): GAP_PERSISTS.** STFT − Connectogram farkı: ResNet18'de 0.028, B0'da 0.018. B0'daki farkın %95 GA'sı [−0.011, 0.048]; sıfırı içeriyor. Farktaki değişim −0.009 [−0.040, 0.022], p = 0.54. Kategori sınırda (eşik 0.5 × 0.028 = 0.014).
- **S1 (yöntem değişimi, Holm):** hiçbiri anlamlı değil. Connectogram +0.007, RP +0.004, STFT −0.002; NVG −0.033 ve HVG −0.036 (P2'de −0.024 ve −0.047), en küçük p_Holm 0.165.
- **S2 (sıralama):** P3'te beş girdinin sırası birebir aynı (τ_b = 1, bootstrap [0.6, 1]). P2'de τ_b = 0.6 [0.2, 1]: ResNet18'de RP birinci, B0'da STFT > Connectogram > RP; P2'deki ortalamalar 0.01 içinde.
- **S4:** hiçbir görüntünün ortalaması iki baseline'dan da yüksek değil (P3 ve P2).
- **Gecikme (keşifsel, CNN, batch 1):** CPU tek çekirdek ResNet18 28.7 ms, B0 13.8 ms; GPU 1.1 ms ve 2.4 ms. B0 de 5.5 ms'lik kayıtlı RQ3 sınırının üstünde kalıyor.
- **Beklenmedik:** B0, görünürlük çizgesi görüntülerinde (NVG/HVG) ortalamada düşük; anlamlı değil, lr 1e-4 sınırı ön-kayıtta yazılıydı.
- **Makaleye işlendi (kullanıcı onayı 2026-12-14):** Results "Post hoc checks" paragrafı, Methods cümlesi, Discussion maliyet cümlesi (B0 13.8 ms), Ek Tablo S19 (`tableS9_effb0.tex`), ön-kayıt tablosunda `bf68d98`, künye `tan2019` (PMLR sayfasından doğrulandı). Ana metin 4454/4500 sözcük; sayı denetimi 273/273.

### Yayın hazırlığı, A7 (2026-12-14)
- Lisans: kod MIT (`LICENSE`), belgeler CC BY 4.0 (`LICENSE-docs`); `CITATION.cff` lisanslı; README güncel.
- Git geçmişi (kullanıcı kararı: temizle, hash'leri güncelle): `git filter-repo` ile yayımlanmamış iç proje adı ve yerel yollar `[redacted: …]` ile değiştirildi, bir iç karşılaştırma notu silindi; 160 → 158 commit (yalnız o notu içeren iki commit düştü). Son hâl orijinalle birebir aynı ağaç. Ön-kayıtların kayıtlı metinleri yalnız karartma kadar farklı (Faz 9 ve 15'te birer satır).
- Tablo S14 yeni hash'lerle; Methods'a yeniden yazım açıklaması; `docs/reports/repro/commit_map.csv` eski → yeni; `11_repro_check.py` eşlemeyi kullanıyor (C1–C7 geçti, 4534 koşu). `EEG02_CODE_ROOT` ortam değişkeni eklendi.
- Özel depo ve eski yerel kopya değiştirilmedi. Açık: GitHub'da yeni açık depo, Zenodo DOI, `[CHECK]` adresi, hakem önerileri, yazar katkısı uyumu.

