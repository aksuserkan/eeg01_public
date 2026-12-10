# Faz 15 — CHB-MIT hasta-bağımsız değerlendirme (4–7 gün)

**Durum:** DEVAM EDİYOR — onay 2026-12-10 (kanal F7-T7, pencere 4096 örnek / 23.6 s, tam kapsam, gürültü kolu yok; ön-kayıt `docs/reports/preregistration_phase15.md`) · **Önkoşul:** Faz 14 raporu onaylandı + **açık onay** (yeni veri seti, yeni sızıntı protokolü, CLAUDE.md ve `todo.md` güncellemesi) · **Okunacaklar:** CLAUDE.md (Sızıntı), `todo.md` §2, `docs/reports/[redacted: internal project]_karsilastirma_ve_oneriler.md` §5 madde 8; gerektiğinde [redacted: internal project] `plan/q1/faz-04-chbmit-veri.md`, `faz-05-capraz-hasta.md` kapanış notları

**Amaç:** Bonn'a yönelik "küçük, eski, hasta kimliği yok" eleştirisine yanıt vermek. CHB-MIT bir **performans doğrulaması** olarak değil, **yöntem sıralamasının (4 temsil + 2 baseline) hasta-bağımsız koşulda korunup korunmadığının testi** olarak sunulur. [redacted: internal project] beklentisi: düşük performans (BA 0.56–0.64), RP en iyi, NVG en zayıf.

## Görevler
- [x] **Ön-kayıt** (kanal, pencere, etiketleme, embargo, split, metrikler, karar kuralı) eğitimden önce commit'lenir. Kural: performans düşükse sonuç gizlenmez, test verisine bakarak ayar yapılmaz, genelleme iddiası daraltılır.
- [x] **Veri:** [redacted: internal project]'deki CHB-MIT kopyası (856 dosya, SHA-256 doğrulanmış) **salt okunur** kaynak olarak kullanılır veya PhysioNet'ten `data_root/chbmit/raw/`'a indirilir. SHA-256 [redacted: internal project] manifestiyle karşılaştırılır. Lisans: PhysioNet ODC-By.
- [x] **Hasta grupları:** aynı kişiye ait vakalar (chb01/chb21) tek `patient_group_id` altında. 23 grup.
- [x] **Kanal ve pencere:** tek bipolar kanal ([redacted: internal project]: FP1-F7; seçim gerekçesi ve alternatif kullanıcıya sorulur). Bonn ile uyum için 23.6 s / 4096 örnek pencere (256 Hz → 173.61 Hz yeniden örnekleme) veya validation ile seçilen kısa pencere. Ön işleme Bonn ile aynı.
- [x] **Sızıntı:** önce grup split'i (StratifiedGroupKFold, 5 fold veya LOPO), sonra pencere üretimi. Nöbet başlangıcı/bitişi etrafında buffer/embargo. İç validation grup koruyan. Assert: hasta grubu kesişimi boş.
- [ ] **Dengesizlik:** eğitimde alt örnekleme/ağırlık yalnız train'de. Testte doğal dağılım; ayrıca önceden tanımlı dengeli senaryo ayrı rapor.
- [ ] **Eğitim:** altı yöntem, Bonn protokolündeki hiperparametreler (Faz 9 `lr_tuned` kuralı). İki kol: Bonn'da seçilen konfigürasyon (donmuş) vs CHB-MIT iç validation ile ayarlı.
- [ ] **Metrikler:**
  - pencere düzeyi: Macro-F1, sensitivity, specificity, BA, AUROC, **AUPRC**
  - olay düzeyi: ön-kayıtlı birleştirme ve cooldown kuralıyla olay duyarlılığı ve yanlış alarm/saat
  - hasta-grup bootstrap CI
- [ ] Hasta bazlı hata dağılımı ve heterojenlik. Kısa nöbetler (< 20 s) ayrıca.
- [ ] (İsteğe bağlı, P2) Gürültü: Faz 12 türleri CHB-MIT test pencerelerine, yeniden eğitim yok.

## Çıktılar
`data_root/chbmit/{meta.csv, splits/, cache/}`, `runs/CHB/...`; `docs/results/chb_*.csv`; `docs/figures/chb_*`.

## Kabul / Durdurma
- Hasta grubu sızıntı assert'i her koşuda geçti. Test hiçbir seçimde kullanılmadı.
- Disk/GPU bütçesi başlamadan raporlanır; tahmin > 1 gün GPU ise kapsam kullanıcıyla daraltılır.
- Bitince **Rapor**'u doldur, **Faz 16 için onay bekle**.

---
## Rapor
_(Faz bitince doldurulacak.)_
