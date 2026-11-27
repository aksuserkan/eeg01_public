# Faz 6 — İstatistik, tablolar, figürler (~1 gün)

**Durum:** TAMAMLANDI · **Önkoşul:** Faz 5 raporu onaylandı · **Okunacaklar:** CLAUDE.md (D1 istatistik), `results/*.csv`

## Görevler
- [x] `src/eeg02/stats.py`:
  - Ana: **düzeltilmiş tekrarlı k-fold t-testi** (Nadeau & Bengio 2003; Bouckaert & Frank 2004), Macro-F1, 6 yöntem çifti, **Holm**.
  - Destek: OOF üzerinde segment-düzeyi **McNemar**, her tekrar için.
  - Sıralama: **Friedman + Nemenyi/Holm post-hoc**, kritik fark diyagramı.
  - D3: her SNR'de yöntem çiftleri için düzeltilmiş t-testi (Holm); yöntem×SNR etkileşimi opsiyonel.
  - Not: 5 fold ile Wilcoxon p<0.05'e ulaşamaz (min. p=0.0625), bu yüzden 3×5.
- [x] Tablolar (`results/*.csv` + makale biçimi): Tablo 3 (P3: Acc, Macro-F1, Ictal Recall), Tablo 4 (P2), Tablo 5 (D2 maliyet), D3 tablosu, fold düzeyi ek tablolar.
- [x] Figürler (`figures/*.pdf|png`, 300 dpi): karışıklık matrisleri, kritik fark diyagramı, D2 log-ölçekli süre çubuğu, doğruluk–süre Pareto, SNR eğrileri (Faz 5'den yeniden üretilebilir olmalı).
- [x] Tümü kod + config ile yeniden üretilebilir tek script (`scripts/06_report.py` benzeri).

## Kabul / Durdurma
- Her tablo/figür `results/`'tan üretilir; elle sayı yazılmaz. Anlamlı/anlamsız bulguları olduğu gibi raporla (p-değerleri düzeltilmiş).
- Bitince **Rapor**'u doldur (ana bulgu özeti), **Faz 7 için onay bekle**.

---
## Rapor
**Tarih:** 2026-11-27 · **Sonuç:** Tüm istatistik, tablo ve figürler tek komutla üretiliyor: `python scripts/09_report.py` (~20 s; yalnız `results/` + `runs/*/oof_pred.csv` okur, elle sayı yok). `results/stats_summary.json` commit `ab167e7`, dirty=False kaydetti. `pytest tests` 55/55 geçti.

### Yapılanlar
- `src/eeg02/stats.py`: düzeltilmiş tekrarlı k-fold t-testi (Nadeau-Bengio / Bouckaert-Frank; `t = d̄ / sqrt((1/n + n_test/n_train)·s²)`, df = 14, n_test/n_train = 100/400 = 60/240 = 0.25, n_train = dış eğitim kısmı train+val), Holm, kesin (binom) McNemar, Friedman + Iman-Davenport + Nemenyi CD (q₀.₀₅(k=4) = 2.569 → CD = 1.21) + Holm z post-hoc (Demšar 2006). `tests/test_stats.py` (5 test).
- `scripts/09_report.py` (`06_*` adı Faz 5'te alındığı için 09). Holm her zaman 6 yöntem çifti üzerinde: protokol × metrik (D1), protokol × tekrar (McNemar), protokol × SNR × metrik (D3).
- İstatistik (`results/`): `stats_ttest_d1.csv` (Macro-F1 = birincil; Acc, Ictal Recall, P2 AUC ikincil), `stats_mcnemar_d1.csv`, `stats_friedman_d1.csv`, `stats_friedman_posthoc_d1.csv`, `stats_ttest_d3.csv`, `stats_summary.json`.
- Tablolar (`results/tables/*.csv` + `.tex`, booktabs, en iyi ortalama kalın): `table3_p3`, `table4_p2`, `table5_d2_cost`, `table6_d3`, `table7_ttest_macro_f1`, `table8_ttest_d3.csv`, `tableS1_fold_level_{P3,P2}.csv`.
- Figürler (`figures/`, png+pdf, 300 dpi): `confusion_oof` (OOF, 3 tekrar birleşik, satır-normalize + sayılar), `cd_diagram` (P3, P2), `d2_cost_log` (dönüşüm ve uçtan uca CPU süresi, log, IQR), `pareto_f1_time` (Macro-F1 ve uçtan uca CPU süresi), `d3_snr_f1` + `d3_noise_grid` (`08_d3_figures.py` script içinden yeniden çalıştırılıyor). Palet Faz 5 ile aynı, renk körlüğü doğrulayıcısından geçti; renk yanında işaretçi şekli de kodluyor.

### D1: düzeltilmiş t-testi, Macro-F1 (Holm, 6 çift)
| Çift | P3 Δ | P3 p / p_Holm | P2 Δ | P2 p / p_Holm |
|---|---|---|---|---|
| Connectogram − NVG | +0.043 | 0.046 / 0.276 | +0.075 | 0.045 / 0.240 |
| Connectogram − HVG | +0.025 | 0.243 / 0.876 | +0.049 | 0.077 / 0.240 |
| Connectogram − RP | +0.019 | 0.173 / 0.863 | −0.008 | 0.460 / 0.921 |
| NVG − HVG | −0.018 | 0.371 / 0.876 | −0.026 | 0.511 / 0.921 |
| NVG − RP | −0.024 | 0.219 / 0.876 | −0.083 | 0.040 / 0.240 |
| HVG − RP | −0.006 | 0.782 / 0.876 | −0.057 | 0.059 / 0.240 |

**Düzeltilmiş t-testinde Holm sonrası hiçbir çift anlamlı değil.** Accuracy, Ictal Recall ve AUC için de aynı (en küçük p_Holm = 0.19). Düzeltmeden önce p < 0.05 olanlar: Connectogram > NVG (P3, P2) ve RP > NVG (P2).

### D1: sıralama ve OOF testleri (daha liberal; aşağıdaki nota bakın)
- **Friedman (Macro-F1, 15 blok):** P3 χ² = 18.04, p = 4.3e-4 (Iman-Davenport F = 9.37); ortalama sıra Connectogram 1.53, HVG 2.47, RP 2.47, NVG 3.53. P2 χ² = 27.54, p = 4.5e-6; RP 1.47, Connectogram 1.87, HVG 3.13, NVG 3.53.
- **Nemenyi (CD = 1.21) ve Holm post-hoc aynı sonucu veriyor.** P3'te yalnız Connectogram > NVG anlamlı (p_Holm = 1e-4). P2'de {RP, Connectogram} > {HVG, NVG} (dört çift; p_Holm ≤ 0.022). Grup içi farklar anlamsız.
- **McNemar (OOF, tekrar başına, Holm):** P3'te yalnız tekrar 0'da Connectogram > NVG anlamlı (p_Holm = 0.009); diğer tüm P3 çiftleri ve tekrarları anlamsız. P2'de Connectogram > NVG ve RP > NVG 3/3 tekrarda anlamlı; Connectogram > HVG ve RP > HVG 1/3 tekrarda anlamlı (tekrar 0). Connectogram ile RP hiçbir tekrarda ayrışmıyor.
- **Not:** Friedman/Nemenyi 15 fold'u bağımsız blok sayıyor; McNemar ise eğitim kümesi değişkenliğini yok sayıyor. Örtüşen eğitim kümeleri nedeniyle ikisi de liberaldir. Önceden belirlenen birincil test düzeltilmiş t-testidir. Makalede iki sonuç birlikte ve bu ayrımla raporlanmalı: "tutarlı sıralama eğilimi var, ancak muhafazakâr testte anlamlı değil."

### D3: SNR başına düzeltilmiş t-testi (Holm)
- **P3, 10 dB, Macro-F1:** Connectogram–NVG dışındaki 5 çift anlamlı. RP > Connectogram (p_Holm = 0.014), RP > NVG (0.008), RP > HVG (<1e-4); Connectogram > HVG (0.005), NVG > HVG (0.001).
- **P3, 10 dB, ΔF1 (temiz − gürültülü; yöntem × SNR etkileşimi):** RP diğer üç yöntemden anlamlı ölçüde az bozuluyor (p_Holm ≤ 0.022). HVG diğer üçünden anlamlı ölçüde fazla bozuluyor (p_Holm ≤ 0.026).
- **P3, 20 dB:** yalnız Macro-F1'de Connectogram > HVG anlamlı (p_Holm = 0.035). ΔF1'de anlamlı çift yok (HVG–RP p_Holm = 0.052). 30 dB'de anlamlı çift yok.
- **P2, Macro-F1:** 30 dB'de Connectogram > NVG ve RP > NVG anlamlı. 20 dB'de {Connectogram, RP} > {NVG, HVG} (4 çift) anlamlı. 10 dB'de anlamlı çift yok (varyans büyük). P2'de hiçbir SNR'de ΔF1 farkı anlamlı değil.

### Sapmalar / notlar
- Script adı `06_report.py` yerine `09_report.py`.
- McNemar her tekrar için ayrı uygulandı (her segment bir tekrarda tam bir kez test ediliyor, n = 500/300). Tekrarlar birleştirilmedi.
- D3 testleri, gerçekleşmeleri ortalanmış koşu başına skorlar üzerinde (`d3_noise.csv`) yapıldı. Temiz düzey D1 ile aynı olduğu için D3 testlerine ayrıca alınmadı.
- Genlik-LR referansı tablolarda var, istatistiksel çiftlere dahil değil (6 çift = 4 temsil).
- Hiçbir ayar test verisine bakılarak yapılmadı. Anlamsız sonuçlar olduğu gibi raporlandı.

**Faz 7 için açık onay bekleniyor.**
