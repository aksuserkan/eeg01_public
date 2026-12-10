# Faz 15 — CHB-MIT hasta-bağımsız değerlendirme (4–7 gün)

**Durum:** RAPOR DOLDURULDU (2026-12-11), Faz 16 onayı bekleniyor — onay 2026-12-10 (kanal F7-T7, pencere 4096 örnek / 23.6 s, tam kapsam, gürültü kolu yok; ön-kayıt `docs/reports/preregistration_phase15.md`) · **Önkoşul:** Faz 14 raporu onaylandı + **açık onay** (yeni veri seti, yeni sızıntı protokolü, CLAUDE.md ve `todo.md` güncellemesi) · **Okunacaklar:** CLAUDE.md (Sızıntı), `todo.md` §2, `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 8; gerektiğinde [redacted: internal project] `plan/q1/faz-04-chbmit-veri.md`, `faz-05-capraz-hasta.md` kapanış notları

**Amaç:** Bonn'a yönelik "küçük, eski, hasta kimliği yok" eleştirisine yanıt vermek. CHB-MIT bir **performans doğrulaması** olarak değil, **yöntem sıralamasının (4 temsil + 2 baseline) hasta-bağımsız koşulda korunup korunmadığının testi** olarak sunulur. [redacted: internal project] beklentisi: düşük performans (BA 0.56–0.64), RP en iyi, NVG en zayıf.

## Görevler
- [x] **Ön-kayıt** (kanal, pencere, etiketleme, embargo, split, metrikler, karar kuralı) eğitimden önce commit'lenir. Kural: performans düşükse sonuç gizlenmez, test verisine bakarak ayar yapılmaz, genelleme iddiası daraltılır.
- [x] **Veri:** [redacted: internal project]'deki CHB-MIT kopyası (856 dosya, SHA-256 doğrulanmış) **salt okunur** kaynak olarak kullanılır veya PhysioNet'ten `data_root/chbmit/raw/`'a indirilir. SHA-256 [redacted: internal project] manifestiyle karşılaştırılır. Lisans: PhysioNet ODC-By.
- [x] **Hasta grupları:** aynı kişiye ait vakalar (chb01/chb21) tek `patient_group_id` altında. 23 grup.
- [x] **Kanal ve pencere:** tek bipolar kanal ([redacted: internal project]: FP1-F7; seçim gerekçesi ve alternatif kullanıcıya sorulur). Bonn ile uyum için 23.6 s / 4096 örnek pencere (256 Hz → 173.61 Hz yeniden örnekleme) veya validation ile seçilen kısa pencere. Ön işleme Bonn ile aynı.
- [x] **Sızıntı:** önce grup split'i (StratifiedGroupKFold, 5 fold veya LOPO), sonra pencere üretimi. Nöbet başlangıcı/bitişi etrafında buffer/embargo. İç validation grup koruyan. Assert: hasta grubu kesişimi boş.
- [x] **Dengesizlik:** eğitimde alt örnekleme/ağırlık yalnız train'de. Testte doğal dağılım; ayrıca önceden tanımlı dengeli senaryo ayrı rapor.
- [x] **Eğitim:** altı yöntem, Bonn protokolündeki hiperparametreler (Faz 9 `lr_tuned` kuralı). İki kol: Bonn'da seçilen konfigürasyon (donmuş) vs CHB-MIT iç validation ile ayarlı.
- [x] **Metrikler:**
  - pencere düzeyi: Macro-F1, sensitivity, specificity, BA, AUROC, **AUPRC**
  - olay düzeyi: ön-kayıtlı birleştirme ve cooldown kuralıyla olay duyarlılığı ve yanlış alarm/saat
  - hasta-grup bootstrap CI
- [x] Hasta bazlı hata dağılımı ve heterojenlik. Kısa nöbetler (< 20 s) ayrıca.
- [ ] (İsteğe bağlı, P2) Gürültü: Faz 12 türleri CHB-MIT test pencerelerine, yeniden eğitim yok.

## Çıktılar
`data_root/chbmit/{meta.csv, splits/, cache/}`, `runs/CHB/...`; `docs/results/chb_*.csv`; `docs/figures/chb_*`.

## Kabul / Durdurma
- Hasta grubu sızıntı assert'i her koşuda geçti. Test hiçbir seçimde kullanılmadı.
- Disk/GPU bütçesi başlamadan raporlanır; tahmin > 1 gün GPU ise kapsam kullanıcıyla daraltılır.
- Bitince **Rapor**'u doldur, **Faz 16 için onay bekle**.

---
## Rapor
**Tarih:** 2026-12-11 · **Ön-kayıt commit'i:** `804fd83` (`docs/reports/preregistration_phase15.md`; sonradan değişmedi)

**Sonuç:** Bonn'daki yöntem sıralaması CHB-MIT'te **korunmadı** (R1, birincil kol: τ_b = −0.07 [−0.07, 0.73]). Birincil kolda hiçbir temsil, AUPRC'de bir baseline'dan anlamlı farklı değil. Balanced accuracy'de STFT dört temsilin hepsinden anlamlı iyi. Mutlak başarım düşük ve hastalar arasında çok değişken. Bu yüzden genelleme iddiası daraltılmalıdır.

### Yapılanlar
- **Veri:** 673 kayıt, 23 hasta grubu, 970.6 saat, 185 nöbet. 295 361 pencere; metriklere giren 285 921 pencerenin **596'sı iktal (%0.21)**. Sızıntı denetimi temiz (`12a8c38`).
- **Eğitim:** 326 koşu = 90 `bonn_frozen` + 180 arama + 56 final. Final en fazla 60 koşuydu; iki hücrede c0 seçildiği için 4 koşu yeniden kullanıldı. Koşu başına ortalama 108 s.
- **Seçim:** `chb_selected.json` bir kez yazıldı (SHA-256 `bab20055…`). Test tahminleri bundan sonra üretildi ve analiz SHA'yı doğruladı. Seçilmeyen adayların test tahmini yok.
- **Tahmin ve analiz:** 36 tahmin seti (2 kol × 6 yöntem × 3 tohum). Testler: **140/140**.

### Pencere düzeyi (doğal dağılım; 3 tohum ortalaması, hasta-grup bootstrap %95 CI)
Rastgele sınıflandırıcının AUPRC'si ≈ 0.0021 (yaygınlık).

| Kol | Yöntem | AUPRC (birincil) | AUROC | BA | Macro-F1 | Sens. | Spes. |
|---|---|---|---|---|---|---|---|
| bonn_frozen | Connectogram | 0.007 [0.005, 0.024] | 0.617 | 0.606 | 0.471 | 0.339 | 0.873 |
| | NVG | 0.013 [0.005, 0.040] | 0.680 | 0.631 | 0.481 | 0.364 | 0.898 |
| | HVG | 0.009 [0.005, 0.021] | 0.659 | 0.602 | 0.452 | 0.393 | 0.812 |
| | RP | **0.028** [0.015, 0.049] | 0.685 | 0.651 | 0.478 | 0.414 | 0.887 |
| | STFT | 0.024 [0.011, 0.141] | **0.759** | **0.696** | **0.486** | **0.484** | **0.908** |
| | 1D-ResNet | 0.007 [0.004, 0.029] | 0.649 | 0.603 | 0.457 | 0.380 | 0.827 |
| chb_tuned | Connectogram | 0.007 [0.004, 0.021] | 0.621 | 0.604 | 0.463 | 0.364 | 0.845 |
| | NVG | 0.016 [0.007, 0.050] | 0.696 | 0.620 | 0.479 | 0.345 | 0.895 |
| | HVG | 0.018 [0.006, 0.038] | 0.668 | 0.620 | 0.469 | 0.375 | 0.864 |
| | RP | 0.026 [0.014, 0.047] | 0.715 | 0.671 | 0.467 | 0.487 | 0.855 |
| | STFT | **0.067** [0.029, 0.193] | **0.800** | **0.714** | **0.491** | **0.512** | **0.915** |
| | 1D-ResNet | 0.008 [0.005, 0.026] | 0.643 | 0.609 | 0.471 | 0.346 | 0.873 |

- **Tohum değişkenliği yüksek:** `chb_tuned` STFT'nin üç tohumdaki AUPRC'si 0.055, 0.014 ve 0.132. CI'lar tohum ortalaması üzerinden hesaplandığı için bu belirsizliği içermez.
- **Dengeli senaryo** (1192 pencere, ayrı): BA 0.612–0.719 (frozen) ve 0.625–0.730 (tuned). İki kolda da en yüksek STFT, ikinci RP.

### R1 — Sıralama korunuyor mu? → **KORUNMADI**
| Kol | Bonn referansı | τ_b [%95 CI] | Hüküm |
|---|---|---|---|
| **bonn_frozen (birincil)** | P2 | **−0.07** [−0.07, 0.73] | korunmadı |
| bonn_frozen | P3 | −0.20 [−0.20, 0.60] | korunmadı |
| chb_tuned | P2 | 0.33 [−0.07, 0.60] | korunmadı |
| chb_tuned | P3 | 0.20 [−0.20, 0.47] | korunmadı |

- Bonn P2: STFT > 1D-ResNet > RP > Connectogram > HVG > NVG.
- CHB frozen: RP > STFT > NVG > HVG > Connectogram > 1D-ResNet.
- CI'lar geniş: altı yöntem ve küçük AUPRC farkları sıralamayı kesin belirlemiyor. Bulgu "sıralama ters döndü" değil, "korunduğu gösterilemedi" diye okunmalıdır.

### R2 — Temsiller ve baseline'lar (Holm, kol ve metrik başına 8 karşılaştırma)
- **AUPRC, bonn_frozen (birincil):** anlamlı fark **yok** (en küçük Holm p = 0.44). RP'nin STFT'den nokta olarak yüksek olması (+0.004 [−0.112, 0.028]) üstünlük sayılmaz.
- **AUPRC, chb_tuned:** STFT; Connectogram, NVG ve HVG'den yüksek (Holm p = 0.004). RP − STFT anlamlı değil (p = 0.22).
- **BA:** frozen kolda STFT dört temsilin hepsinden yüksek (Holm p ≤ 0.012); tuned kolda RP dışındaki üçünden (p ≤ 0.006).
- **Macro-F1:** frozen kolda HVG < STFT ve NVG > 1D-ResNet (ikisi de p = 0.004). Tuned kolda HVG < STFT (0.007) ve RP < STFT (0.004).
- **Hiçbir temsil, hiçbir metrikte STFT'den anlamlı iyi değil.**

### R3 — Ayarlı ve donmuş kol
- **AUPRC:** hiçbir yöntemde anlamlı değişim yok (Holm p ≥ 0.86).
- **Macro-F1:** HVG arttı (+0.017, p = 0.003), RP azaldı (−0.010, p = 0.035); diğerleri anlamsız.
- **Seçim kararsız:** en sık seçilen adayın payı 0.2–0.6; STFT'de beş fold beş ayrı aday seçti. İç validation yalnız 3 grup (40–133 iktal pencere) içeriyor (fold 0'da P05, P08, P12).

### Olay düzeyi (185 nöbet; 30'u < 20 s)
| Yöntem | Duyarlılık frozen / tuned | < 20 s frozen / tuned | Yanlış alarm/saat frozen / tuned |
|---|---|---|---|
| Connectogram | 0.690 / 0.654 | 0.467 / 0.478 | 7.86 / 7.59 |
| NVG | 0.690 / 0.663 | 0.478 / 0.467 | 5.62 / 6.18 |
| HVG | 0.750 / 0.679 | 0.600 / 0.544 | 8.01 / 7.48 |
| RP | 0.695 / **0.805** | 0.511 / 0.556 | 7.57 / 8.55 |
| STFT | 0.676 / 0.701 | 0.578 / 0.533 | **4.32 / 3.90** |
| 1D-ResNet | 0.613 / 0.586 | 0.456 / 0.478 | 6.37 / 4.63 |

- Saatte 4–9 yanlış alarm çok yüksek; klinik kullanılabilirlik iddia edilemez.
- Duyarlılıklar farklı yanlış alarm düzeylerinde ölçüldü, bu yüzden doğrudan karşılaştırılamaz. En yüksek duyarlılıklar (RP tuned, HVG frozen) en yüksek yanlış alarmla birlikte geliyor. Sık alarm, nöbetle rastlantısal çakışmayı da artırır.
- 65 nöbetin tam iktal penceresi yok (30 kısa nöbet dahil). Pencere metrikleri bunları görmez, yalnız olay metrikleri görür.

### Hasta heterojenliği
- Duyarlılık aralığı bayrağı (> 0.5) **12/12 kol-yöntemde** kalktı: ≥ 10 iktal pencereli 18 grupta aralık 0.78–0.97. BA CI'ı hiçbirinde 0.5'i içermiyor.
- STFT (frozen) örneği: duyarlılık P09 ve P22'de 1.00, P18'de 0.13. P10'da duyarlılık 0.98 ama özgüllük yalnız 0.39.
- P15 tek başına iktal pencerelerin %22'si (129/596). P06 ve P16'da (10'ar nöbet) hiç iktal pencere yok.
- 60 Hz şebeke payı düşük (grup medyanları ≤ %0.12).

### Sağlamlık kontrolü (post-hoc, ön-kayıtta yok; `scripts/49_p15_exact_bootstrap.py`)
1. **Kutulu AUPRC bootstrap'i.** `48`, CI ve p için skorları 4096 kutuya böldü (nokta tahminleri tam hesaplı). %0.2 yaygınlıkta bu AUPRC'yi düşük hesaplıyor; ör. RP frozen t = 1 için tam 0.041, kutulu 0.028. Aynı örneklemlerle tam hesapta:
   - **R1, R2 ve R3 hükümlerinin hiçbiri değişmedi.** Birincil τ_b CI'ı [−0.20, 0.60] oldu.
   - En belirgin kayma tuned RP − STFT'de: Holm p 0.22 → 0.050 (sınırda; anlamlı sayılmadı). Frozen RP CI'ı [0.018, 0.061] oldu.
   - Yukarıdaki tablolar kayıtlı analizin çıktısıdır, değiştirilmedi.
2. **Fold modellerinin skorlarını havuzlamak.** Birincil AUPRC beş ayrı modelin skorlarını tek sıraya koyuyor; kalibrasyonları farklı olabilir. Fold içi AUPRC ortalaması (frozen): **STFT 0.171**, RP 0.050, HVG 0.034, 1D-ResNet 0.031, NVG 0.028, Connectogram 0.014. Bu ölçüde STFT açık ara birinci ve τ_b (P2) = 0.47; R1'in 0.6 eşiği yine sağlanmıyor. Yani RP'nin birincil metrikteki ilk sırası havuzlamaya duyarlı ve **makalede öne çıkarılmamalı**.

### Sapmalar / notlar
- **Elektrik kesintisi (2026-12-10):** 5 koşu `runs/CHB_crash_20261210/`'a ayrılıp yeniden eğitildi, sıfır uzunlukta PNG'ler oluştu. Düzeltme (`03f3c4b`) yalnız diske yazma güvenliğiyle ilgili.
- **Dirty kayıtlar:** 56 final koşusu `dirty` işaretli. Hepsi `03f3c4b` üzerinde; olası neden, o anda commit'lenmemiş seçim dosyası. Çalışma ağacında değişmiş izlenen dosya kalmamıştı.
- **Bonn ile karşılaştırma:** R1, Bonn'da macro-F1 sırasını CHB'de AUPRC sırasıyla karşılaştırır (ön-kayıtlı); iki metriğin farkı sıralama farkına katkı yapmış olabilir.
- İç validation macro-F1'i (ort. 0.72) 5:1 örneklemdendir, test macro-F1'i ile karşılaştırılamaz.
- Tek kanal (F7-T7): odağı bu kanaldan uzak nöbetler görünmeyebilir. LOPO yapılmadı (kapsam dışı).
- Gürültü kolu kullanıcı kararıyla çalıştırılmadı (isteğe bağlı kutu bu yüzden boş).
- **Disk:** önbellek 80 GB (ön-kayıt tahmini 20–40 GB), koşular 13 GB. Süre 1 günlük sınırın altında.

### Çıktılar
- `docs/results/`: `chb_metrics(_seed)`, `chb_contrasts`, `chb_rank.json`, `chb_balanced`, `chb_events(_seed, _seizures)`, `chb_group_metrics(_seed)`, `chb_heterogeneity`, `chb_selected.{json,sha256}`, `chb_selection_stability`, `chb_mains_share`; post-hoc: `chb_auprc_exact*`
- `docs/figures/`: `chb_window_metrics`, `chb_rank`, `chb_events`, `chb_group_recall` (png + pdf)
- Büyük veri (git dışında): `chbmit/`, `cache/chb/`, `runs/CHB/`
