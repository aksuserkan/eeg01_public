# İyileştirme raporu

**Tarih:** 2026-12-11 · **İncelenen sürüm:** `1c91ffe` · **Kapsam:** makale, ek materyal, ön-kayıtlar, sonuç dosyaları, istatistik ve CHB-MIT kodu

> **Durum (2026-12-11):** A1–A6, C1 ve A7'nin teknik kısmı uygulandı; sonuçlar `phases/phase_16.md` sonundaki "Revizyon" bölümünde. Aşağıdaki metin, düzeltmelerden **önceki** sürümün incelemesidir.
>
> **Açık kalanlar:** depo adresi/DOI ve git geçmişi kararı, `LICENSE`, hakem önerileri, yazar katkısı ifadeleri, B3 (literatür), B4 (okunabilirlik), dış okuma. A5'teki özgün ön-kayıtları pakete koyma önerisi, kaldırılan iç deneme adını geri getireceği için uygulanmadı; yerine açıklama notu eklendi.

## Özet

Çalışmanın altyapısı sağlam: 140 test ve 228 sayı denetiminin tümü geçiyor, derginin biçim sınırları sağlanıyor, negatif sonuç gizlenmemiş. **Yine de bu haliyle gönderilmesini önermiyorum.** Hakemin kolayca bulabileceği beş sorun var:

1. Basit bir spektral baseline eksik. Hızlı denemede dört görüntüyle aynı düzeyde veya üstünde çıktı (A1).
2. Özetteki güven aralığı olduğundan dar (A2).
3. CHB-MIT'te sıralama testi (RQ4), Bonn'da zaten belirsiz olan bir sıralamaya dayanıyor (A3).
4. Maliyet ölçütünü (RQ3) hiçbir görüntü yönteminin sağlaması mümkün değildi (A4).
5. Başlıktaki "pre-registered" ifadesi, dışarıdan doğrulanamayan bir kayda dayanıyor (A5).

Ana sonuç ("görüntülerin üstünlüğü gösterilemedi") bunların hiçbiriyle tersine dönmüyor; A1 onu güçlendiriyor. A1 dışındaki dört sorun eğitim gerektirmiyor, A1'in de yalnız bir parçası gerektiriyor.

> **[T]** işaretli sayılar bu inceleme için kayıtlı verilerden hesaplandı. Keşifseldir, ön-kayıtlı değildir ve depoda betiği yoktur. Makaleye girmeden önce `scripts/` altında yeniden üretilmelidir. Hesap tanımları sondaki ekte.

## İş listesi

| No | İş | Yeni eğitim | Tahmini süre | Öncelik |
|---|---|---|---|---|
| A1 | Bant gücü baseline'ı; 40 Hz alçak geçiren kontrol | Kısmen (540 koşu) | 1 gün | **Zorunlu** |
| A2 | Güven aralığını düzeltmek | Hayır | 2 saat | **Zorunlu** |
| A3 | CHB-MIT sonucunu yeniden çerçevelemek | Hayır | 1 gün | **Zorunlu** |
| A4 | RQ3'ün ifadesini düzeltmek | Hayır | 1 saat | **Zorunlu** |
| A5 | Ön-kayıt iddiasını netleştirmek | Hayır | 2 saat | **Zorunlu** |
| A6 | Hatalı veya eksik ifadeleri düzeltmek | Hayır | 2 saat | **Zorunlu** |
| A7 | Depoyu yayına hazırlamak, DOI almak | Hayır | Yarım gün | **Zorunlu** |
| B1–B4 | Ek analizler ve sunum | Hayır | 1–2 gün | Önerilir |
| C1–C3 | Yeni deneyler | Evet | Günler | İsteğe bağlı |

## A. Gönderimden önce zorunlu

### A1. Basit spektral baseline eksik

**Sorun.** Makaledeki tek basit referans, genlik istatistikleri (P3 makro-F1 0.648). Yedi frekans bandının *göreli* gücüyle kurulan bir lojistik regresyon çok daha iyi [T]:

| Yöntem | P3 | P2 |
|---|---|---|
| Bant gücü LR, 0.5–85 Hz (7 özellik) | **0.946** | **0.969** |
| Bant gücü LR, yalnız 0.5–40 Hz (5 özellik) | 0.865 | 0.888 |
| En iyi görüntü (makaleden) | 0.948 (Connectogram) | 0.968 (RP) |
| STFT + ResNet18 (makaleden) | 0.980 | 0.975 |

- Yedi sayı, dört görüntü + ResNet18 ile aynı düzeyde veya daha iyi.
- Başarının önemli bölümü 40 Hz üzerinden geliyor. Oysa bu bölge, set medyanlarına göre gücün yalnız %0.05–0.4'ü. Bu, kayıt zincirinden gelen bir kısayol olabilir. P2'de de görüldüğü için tek açıklama yüzey/intrakraniyal farkı değil.
- STFT 85 Hz'e kadar gördüğü için P3'teki üstünlüğünün bir kısmı aynı kaynaktan gelebilir. Makale bunu sınamıyor.

**Yapılacak**
- [x] Bant gücü LR'yi referans olarak Tablo 1'e ekle; "post hoc" diye etiketle.
- [x] Altı yöntemi 0.5–40 Hz filtreyle yeniden eğit (6 × 2 protokol × 15 × 3 tohum = 540 koşu; önceki hızla yaklaşık 30 dk + önbellek). Önce ön-kayıt yaz. **Kullanıcı onayı gerekir.**
- [x] Tartışma'ya 40 Hz üzeri kısayol olasılığını yaz.

### A2. Özetteki güven aralığı fazla dar

**Sorun.** Özet "0.032 (95% CI 0.024–0.042)" diyor. Bu aralık iki nedenle dar:
- Bootstrap her fold'da bağımsız örnekliyor ([phase9.py:67](../src/eeg02/phase9.py#L67)). Her segment üç tekrarda da test edildiğinden 500 segment 1500 bağımsız gözlem gibi sayılıyor.
- Eğitim kümesi değişimi hesaba katılmıyor.

| Aralık | Connectogram − STFT, P3 |
|---|---|
| Makaledeki bootstrap | [−0.042, −0.024] |
| Segment düzeyinde kümelenmiş bootstrap [T] | [−0.046, −0.021] |
| Düzeltilmiş *t* (makalede var, özette yok) | [−0.054, −0.011] |

Okur özette dar bir aralıkla *p* = 0.060'ı yan yana görünce çelişki sanır. Ayrıca Tartışma'daki "excludes differences smaller than 0.024" ve "lies outside the ±0.02 margin" ifadeleri düzeltilmiş *t* aralığıyla **doğru değil**.

**Yapılacak**
- [x] Özet ve Tartışma'da düzeltilmiş *t* aralığını kullan. Kayıtlı bootstrap'i Results'ta bırak ve neyi kapsamadığını yaz.
- [x] Kümelenmiş bootstrap'i duyarlılık analizi olarak ekle. Kayıtlı hüküm (*inconclusive*) değişmiyor.

### A3. CHB-MIT: sıralama testi bilgi vermiyor

**Sorun**
1. **Referans sıralama belirsiz.** R1, Bonn P2 sırasını esas alıyor; ama P2'de hiçbir yöntem çifti anlamlı farklı değil. Bonn'un belirsizliği τ_b aralığına da katılmıyor.
2. **Birincil ölçüt fold'lar arası kalibrasyona duyarlı.** STFT'nin AUPRC'si havuzlanınca 0.024, fold içinde 0.171. Sıralama (τ_b −0.07 veya 0.47) bu seçime bağlı.
3. **Özetteki "−0.07, CI −0.07 to 0.73" hata gibi görünüyor**: nokta tahmini aralığın alt ucunda.
4. **Olay duyarlılığının şans düzeyi verilmiyor.** Nöbet zamanları rastgele kaydırıldığında bile yüksek duyarlılık çıkıyor [T]:

| Yöntem (frozen) | Gözlenen | Şans | Fark | Alarm altındaki süre |
|---|---|---|---|---|
| STFT | 0.68 | 0.22 | **0.46** | %21 |
| NVG | 0.69 | 0.30 | 0.39 | %23 |
| RP | 0.70 | 0.33 | 0.37 | %24 |
| 1D-ResNet | 0.61 | 0.30 | 0.31 | %31 |
| HVG | **0.75** | 0.47 | 0.28 | %38 |
| Connectogram | 0.69 | 0.41 | 0.28 | %31 |

   Tabloda en yüksek duyarlılığı gösteren HVG, şansa göre en düşük kazancı verenlerden. Dört saate varan birleşik alarmlar tek yanlış alarm sayıldığı için FA/saat de olduğundan iyi görünüyor.

**Yapılacak**
- [x] Özette τ_b yerine asıl bulguyu yaz: hiçbir görüntü STFT'yi geçmedi ve başarım düşüktü. τ_b Results'ta kalsın.
- [x] RQ4'ün yanıtını "korunmadı" yerine "bu tasarımla belirlenemedi" diye yaz; nedenini (madde 1) söyle. Kayıtlı kategori adı yine belirtilsin.
- [x] Fold içi AUPRC'yi Tablo 2'ye sütun olarak ekle ("post hoc").
- [x] Olay tablosuna şans düzeyini ve alarm altındaki süreyi ekle.

### A4. RQ3: maliyet ölçütü baştan sağlanamazdı

**Sorun.** Ölçüt, uçtan uca sürenin her iki baseline'ın en çok yarısı olması. 1D-ResNet CPU'da 11.0 ms olduğundan sınır 5.5 ms; ResNet18 tek başına yaklaşık 27 ms. GPU'da sınır 0.44 ms, CNN yaklaşık 1.1 ms. Yani dönüşüm sıfır sürse bile hiçbir görüntü geçemezdi. RQ3'ün olumsuz yanıtı görüntülerin değil, ağın özelliği.

**Yapılacak**
- [x] Bunu Results ve Tartışma'da açıkça yaz.
- [x] Bilgi veren karşılaştırmayı öne al: aynı ağla *dönüşüm* süreleri (STFT 0.25, Connectogram 0.61, HVG 1.77, NVG 5.77, RP 101.8 ms).
- [x] RP'nin yoğun NumPy koduyla, NVG/HVG'nin derlenmiş kütüphaneyle ölçüldüğünü yanında belirt.

### A5. "Pre-registered" iddiası

**Sorun**
- Kayıtlar yalnız özel bir git deposunda; tarihleri bağımsız olarak doğrulanamıyor.
- Birincil ön-kayıt yazıldığında dört görüntünün **aynı test fold'larındaki** 120 koşuluk sonucu biliniyordu; 90'ı yeniden kullanıldı. Methods bunu "earlier stage" diye geçiyor, açıkça söylemiyor.
- Ek paketteki Faz 15 ön-kaydı CHB-MIT sinyalini hiçbir modelin görmediğini yazıyor; Methods'taki pilot deney cümlesiyle çelişiyor gibi okunuyor.
- Ek paketteki bazı ön-kayıtlarda "sonradan düzenlendi" notu var.

**Yapılacak**
- [x] Methods'a ekle: temsillerin aynı fold'lardaki ilk sonuçları kayıttan önce biliniyordu; kayıtlı olan, baseline karşılaştırmasıdır.
- [x] Kaydın özel depoda tutulduğunu ve üçüncü taraf zaman damgası olmadığını yaz.
- [x] Ek pakete ön-kayıtların ilgili commit'teki özgün hallerini koy; pilot cümlesine gönderme yapan bir not ekle. *(Uygulanan: açıklama notu. Özgün haller konmadı; kaldırılan iç deneme adını geri getirirdi.)*
- [x] **Karar (yazarlar):** başlık kalsın mı? Önerim: kalsın, ama ancak yukarıdaki üç açıklama eklenirse. *(Karar, 2026-12-11: kalıyor.)*

### A6. Metindeki hatalı veya eksik ifadeler

- [x] **Genlik değişmezliği** (Tartışma): "All four images are amplitude-invariant" doğru ama eksik. STFT (min–max) ve 1D-ResNet (z-skor) de genlikten bağımsız. Bu haliyle görüntüler özel olarak dezavantajlıymış gibi okunuyor.
- [x] **SNR tanımı:** gürültü gücü, DC kayması çıkarılmadan hesaplanıyor ([noise.py:31](../src/eeg02/noise.py#L31)). Filtre sonrası etkin SNR medyanda 0–0.9 dB, uçta 13 dB daha düşük; sapma S setinde çok az [T]. Yani gürültü **sınıfa göre değişiyor**. Metinde yalnız gürültü türleri arasındaki fark anlatılıyor. En az sınırlılık olarak yaz; tercihen DC çıkarılmış kontrol yap. *(Sınırlılık yazıldı; DC çıkarılmış kontrol yapılmadı.)*
- [x] **lr seçimi:** "lr-tuned" birincil kol, ama iç validation çok küçük. P2 hücrelerinin %86'sında, P3'ün %35'inde val F1 eşitliği var [T]; seçimi çoğu kez val kaybı belirliyor. Connectogram P2'de ayarla kötüleşti (0.956 → 0.945). Sınırlılıklara ekle.
- [x] **Connectogram sürümü:** birincil kolda dizi görünümü yan etkisi olan referans kod kullanılmış. Hakem "neden hatalı sürüm?" diye sorar; gerekçeyi ve iki sürümün yakın sonucunu (0.942 ve 0.948) yaz. Tasarımlar tam aynı değil (üç tohum, tek tohum).
- [x] **50 Hz'de STFT** monoton değil (20 dB 0.760, 10 dB 0.772). Bir cümleyle açıkla veya açıklanamadığını yaz.
- [x] **Friedman *p* = 1.4 × 10⁻¹¹:** bağımlı fold'lar yüzünden liberal. Methods bunu söylüyor, sonucun yanında uyarı yok.
- [x] **CHB-MIT'te *p* = 0.004:** B = 2000 bootstrap'in ulaşabildiği alt sınır (8 × 0.0005). "*p* ≤ 0.004" yaz.

### A7. Depo ve gönderim paketi

- [ ] Depo adresi / Zenodo DOI *(2026-12-14: geçmiş yeniden yazıldı (iç proje adı, yerel yollar ve bir iç not; 160 → 158 commit), Tablo S14 yeni hash'lerde, eşleme `docs/reports/repro/commit_map.csv`; denetimler C1–C7 ve 273 sayı geçti. GitHub deposu ve DOI kullanıcı onayı bekliyor.)* (metinde hâlâ `[CHECK]`: `05_statements.tex`, `06_supplementary.tex`). Açmadan önce git geçmişi kararı verilmeli ([makale_eklenecekler.md](makale_eklenecekler.md) §2).
- [x] `LICENSE` ve `CITATION.cff` yok; ekle. *(2026-12-14: kod MIT `LICENSE`, belgeler CC BY 4.0 `LICENSE-docs`; CITATION'a lisans.)*
- [x] `README.md` eski: yalnız dört yöntemi ve Bonn'u anlatıyor, var olmayan `tests/test_splits.py` dosyasını gösteriyor.
- [x] `requirements.txt` sürümsüz; `env.txt`'ten sabitle.
- [x] `paper_phase7_backup/` ve `paper_phase8_backup/` yayımlanacak sürümden çıkarılsın (git geçmişinde duruyor). *(phase8 silindi; phase7 git'te izlenmiyor, yayına girmez.)*
- [x] Data availability'ye Bonn indirme adresini ekle.
- [ ] Kapak mektubu: hakem önerileri ve üstteki "Draft" yorumu.
- [ ] **Yazarlar konuşmalı:** ilk yazarın katkısı "methodology, interpretation, revision" diye, tasarım–yazılım–deney–yazım ise S.A. için yazılı. Editör sırayı sorgulayabilir. Ayrıca dil modeli beyanı "All authors decided on the study design", katkı beyanı "S.A. designed the study" diyor; uyumlu hale getirin. *(2026-12-14: yazar sırası Serkan Aksu, Bayram Akgül, Gökhan Kutluana yapıldı; ilk yazar artık tasarım, yazılım, deney ve yazımı üstlenen S.A. Dil modeli beyanı ile katkı beyanı arasındaki ifade farkı hâlâ yazar kararı bekliyor.)*

## B. Önerilir (yeni eğitim yok)

- [ ] **B1. Görüntülerin bilgi içeriği:** NVG ve HVG görüntülerinin %97–98'i sıfır piksel [T]. Düşük başarı, çizge fikrinden çok 4096 → 224 küçültmeden kaynaklanıyor olabilir. "Visibility graph" yerine "area-pooled visibility-graph image" iddiası daha güvenli. Ablasyondaki pencereli ve log ölçekli adayların da farkı kapatmadığını yanında belirt.
- [ ] **B2. Hata analizi:** farkın yerini ana metne ekle. Connectogram'da hatanın çoğu sağlıklı ↔ interiktal (her iki yönde yaklaşık %4; STFT'de %0.7 ve %1.9) ve kaçan iktal segmentler [T].
- [ ] **B3. Literatür:** nöbet tespiti için standart olay puanlaması (ör. SzCORE) ve CHB-MIT'te hasta-bağımsız çalışmalar eksik. Künyeler eklenmeden doğrulanmalı. Scopus, WoS ve IEEE Xplore taranırsa yenilik iddiası güçlenir.
- [ ] **B4. Okunabilirlik:** Results yoğun; çok sayıda *p* değeri paragraf içinde. Ana metinde yaklaşık 1100 sözcük yer var: her RQ alt bölümünü tek cümlelik yanıtla başlat. Tablo 2–4 dizgide çok küçük; Tablo 2'nin aralıkları ek materyale alınabilir.

## C. İsteğe bağlı (yeni deney, ayrı onay)

| No | Deney | Ne kazandırır | Görüş |
|---|---|---|---|
| C1 | NVG/HVG için çizge öznitelikleri + basit sınıflandırıcı | B1'deki "fikir mi, küçültme mi?" sorusunu yanıtlar | **En değerlisi** |
| C2 | CHB-MIT'te çok kanal ve daha sık iktal pencere | Taban etkisini azaltır, RQ4'ü anlamlı kılar | Değerli ama pahalı |
| C3 | İkinci omurga (EfficientNet-B0) | "Tek CNN" eleştirisini karşılar | **Yapıldı** (2026-12-14): P3 GAP_PERSISTS (0.028 → 0.018, değişim anlamsız), P3 sıralaması aynı; makaleye işlendi (Ek Tablo S19) |

Grad-CAM ve Siena'yı bu gönderim için önermiyorum: ilki sonucu değiştirmez, ikincisi ayrı bir çalışma büyüklüğünde.

## Önerilen sıra

1. **Yalnız metin ve mevcut veri:** A2, A4, A5, A6 (1 gün).
2. **Analiz:** A3 ve A1'in bant gücü kısmı, betikleriyle (1 gün).
3. **Onayla deney:** A1'in 40 Hz kontrolü; istenirse C1.
4. **Sunum:** B1–B4, ardından dış okuma.
5. **Yayın:** A7 ve gönderim.

**Sizden beklenen kararlar:** (1) 40 Hz deneyi yapılsın mı? (2) C1 yapılsın mı? (3) Başlıkta "pre-registered" kalsın mı?

## Ek: [T] hesaplarının tanımı

- **Bant gücü LR:** ön işlenmiş segment, Hann pencereli FFT; bantlar 0.5–4, 4–8, 8–13, 13–30, 30–40, 40–60, 60–85 Hz; log göreli güç; standardizasyon + dengeli lojistik regresyon. Dondurulmuş 15 bölme, yalnız iç eğitim kısmıyla. Penceresiz FFT ve eğitim + val ile P3 0.957, P2 0.976. 0.5–40 Hz satırında göreli güç 5 bant içinde yeniden hesaplandı.
- **Kümelenmiş bootstrap:** 500 segment bir kez örneklenir, aynı ağırlıklar üç tekrara da uygulanır (B = 2000).
- **Olay şansı:** nöbet içeren kayıtlarda nöbet zamanları dairesel kaydırıldı (100 kez × 3 tohum, frozen kol). Alarm süresi de yalnız bu kayıtlar içindir; gerçek nöbetlerdeki alarmlar şans düzeyini biraz yükseltir.
- **Etkin SNR kaybı:** ham segmentin ortalama karesinin filtrelenmiş segmentinkine oranı (dB).
- **Boş piksel:** her beşinci segment (100 görüntü), değeri 0 olan piksel payı.
