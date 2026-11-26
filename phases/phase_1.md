# Faz 1 — Ortam, veri, QC, bölmeler (~0.5 gün)

**Durum:** DURDURULDU — duplikat bulgusu, kullanıcı kararı bekleniyor (bölmeler üretilmedi) · **Önkoşul:** `todo.md` §0 onayı · **Okunacaklar:** CLAUDE.md (Veri, Sızıntı), `todo.md` §2.2 (L1, L2, L9)

## Görevler
- [ ] `git init`, `.gitignore` (veri/checkpoint/sonuç hariç), `README.md`, `requirements.txt`.
- [ ] `configs/common.yaml`: `paths.code_root`, `paths.data_root` (`EEG02_DATA_ROOT` ezer), tüm ortak hiperparametreler (todo.md §4), tohumlar.
- [ ] Ortam: Python 3.11, PyTorch+torchvision, ts2vg, numpy, scipy, pywt, scikit-learn, statsmodels, pandas, matplotlib → sürümler `reports/env.txt`; donanım → `reports/hardware.txt`.
- [ ] `scripts/01_download.py`: Z/O/N/F/S zip'leri resmi Bonn sayfasından (ukbonn.de, Lehnertz grubu Downloads) → `bonn/raw/`; SHA-256 kaydet.
- [ ] `src/eeg02/data.py` yükleyici: örnek sayısını kontrol et (4096 mı 4097 mi), **4096'ya kırp**; `meta.csv` (`seg_id`, `set`, `class3`: Z,O→0 N,F→1 S→2; `class2`: N,F→0 S→1, Z,O→hariç).
- [ ] Ortak ön işleme: 0.5–85 Hz bant geçiren (4. derece sıfır-fazlı Butterworth veya wavelet; seçileni yaz), örnek başına. Başka ortak işlem yok.
- [ ] L9 duplikat kontrolü (SHA-256 + maks. normalize çapraz-korelasyon) → `bonn/qc/`; eşik üstü çiftler aynı fold'a zorlanır.
- [ ] L10(b) referansı için genlik istatistikleri (std, min, max) + lojistik regresyon *kodu* (çalıştırma Faz 4'de).
- [ ] `scripts/02_splits.py` + `splits.py`: `StratifiedKFold(5, shuffle, random_state=r)`, r∈{0,1,2}; iç val `train_test_split(stratify, 0.15, random_state=r)`. P3 ve P2 için ayrı dosyalar → `splits/rep{r}_fold{k}.json`, dondurulur.
- [ ] `tests/`: train/val/test `seg_id` kesişimi boş; fold kapsama (her segment her tekrarda tam 1 kez test); P2'de Z,O yok; bölme dosyaları deterministik.

## Çıktılar
`bonn/raw/` + SHA-256, `bonn/meta.csv`, `bonn/qc/`, `splits/*.json`, `reports/env.txt`, `reports/hardware.txt`, geçen testler.

## Kabul / Durdurma
- Testler yeşil; segment sayıları P3=500, P2=300. Örnek sayısı farklıysa veya duplikat bulunursa **dur ve bildir**.
- Bitince aşağıdaki **Rapor** bölümünü doldur, özetle ve **Faz 2 için onay bekle**.

---
## Rapor
**Tarih:** 2026-11-26 · **Sonuç:** Faz 1 **tamamlanmadı** — L9 gereği "duplikat bulunursa dur ve bildir" tetiklendi. Bölmeler (`splits/`) bilerek üretilmedi/dondurulmadı.

### Yapılanlar
- `git init` (commit yok), `.gitignore`, `README.md`, `requirements.txt`, `configs/common.yaml`, `src/eeg02/{config,data,qc,splits,baseline}.py`, `scripts/{00_env,01_download,01b_meta_qc,02_splits}.py`, `tests/`.
- Bonn zip'leri resmi sayfadan indirildi (ukbonn.de `/site/assets/files/…`), SHA-256 → `bonn/sha256.txt`, `bonn/raw/{Z,O,N,F,S}/` salt okunur. Her sette 100 segment, 500 toplam; **hepsi 4097 örnek → 4096'ya kırpılıyor** (yükleyici). Tüm değerler sonlu.
- `bonn/meta.csv` (seg_id, set, class3, class2, sha256, n_raw): P3=500, P2=300 (N,F,S).
- Ön işleme: 4. derece Butterworth bant geçiren 0.5–85 Hz, sıfır-fazlı (`sosfiltfilt`), fs=173.61.
- `reports/env.txt`, `reports/hardware.txt` (Ryzen 5 7600X 12 iş parçacığı, 30 GB RAM, RTX 5060 Ti, CUDA kullanılabilir).
- L10(b) genlik referansı kodu (`baseline.py`, çalıştırılmadı).
- Testler: `pytest tests` → **11 geçti** (seg_id kesişimi boş, her segment her tekrarda tam 1 kez test, P2'de Z/O yok, determinizm, val oranı, sızıntı assert'i gerçekten yakalıyor, ön işleme, kırpma, gerçek veri sayısı). Gruplu ve gruplu olmayan bölme yolları ikisi de test edildi.

### Beklenmedik bulgular
1. **Veri düzeni:** zip'ler `__MACOSX/._*` artıkları içeriyor; ilk indirmede script bunları da açtı (`bonn/raw/*/._*`, 100'er adet). Script düzeltildi (atlıyor). Ham dizinler salt okunur olduğundan ve ham veriye dokunmama kuralı nedeniyle artıkları **silmedim**; yükleyici yalnızca `<Set>NNN.txt` desenini okur. İsteğe bağlı: onay verirseniz silinebilir. N kümesi dosyaları büyük harfli `.TXT`.
2. **L9 yakın-duplikat (eşik 0.98, |lag|≤256, ön işlemesiz z-skorlu sinyal):** SHA-256 ile **aynı dosya yok**; **6 çift** ≥0.98 (hepsi aynı küme içinde, yalnızca F ve S):
   F017–F035 (.987), F018–F054 (.984), S033–S087 (.986), S042–S094 (.991), S057–S094 (.987), S080–S097 (.983). Bağlı bileşenler: 5 grup (S042–S057–S094 üçlü) → 11 segment etkilenir.
   Eşik duyarlılığı yüksek: ≥0.99: 1, ≥0.98: 6, ≥0.95: 43, ≥0.90: 109 çift; ≥0.95 olanların tamamı aynı küme içinde. Bu, gerçek kopya olmaktan çok ritmik/yarı-sinüzoidal sinyallerin (özellikle iktal) yüksek çapraz-korelasyonu veya aynı kaydın komşu kesitleri olabileceğini düşündürüyor; ayırt edemiyorum.
   Eşiği (0.98) ve lag penceresini ben a priori seçtim; test performansına bakılmadı.

### Karar gerekiyor
Bölmeler için hangisi?
- **(a) `--groups qc` (öneri):** 6 çiftin bağlı grupları aynı fold'a zorlanır (`StratifiedGroupKFold`). L9'un öngördüğü davranış; fold boyutları ±birkaç segment kayar, protokol metnindeki `StratifiedKFold` yerine gruplu varyant kullanılır → makalede belirtilir.
- **(b) `--groups none`:** düz `StratifiedKFold(random_state=r)`; duplikat çiftler fold'lara dağılabilir (sızıntı riski, makalede sınırlama).
- **(c)** eşiği/yöntemi değiştir (ör. 0.95 → 43 çift). Eşiği test sonucuna bakmadan, yalnızca QC'ye göre seçmeliyiz.
Seçimden sonra: `python scripts/02_splits.py --groups qc|none`, bölmeler dondurulur, bu Rapor tamamlanır ve Faz 2 onayı istenir.

### Faz 1 işlerinden kalan
- [ ] `splits/{P3,P2}/rep{r}_fold{k}.json` (30 dosya) — karar bekliyor. (Dosya yolu `splits/{P3,P2}/…` olarak ayrıldı; CLAUDE.md'deki `splits/rep{r}_fold{k}.json` düzeninden küçük sapma, güncellenecek.)
- [ ] CLAUDE.md/todo.md: seçilen bölme yöntemi ve yol düzeni yansıtılacak.
