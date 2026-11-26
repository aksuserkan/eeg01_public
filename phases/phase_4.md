# Faz 4 — Deney 1: eğitim (120 çalıştırma) + D2 eğitim/inference (1–2 gün)

**Durum:** TAMAMLANDI — Faz 5 onayı bekleniyor · **Önkoşul:** Faz 3 raporu onaylandı + **eğitim için açık onay** · **Okunacaklar:** CLAUDE.md (Ortak hiperparametreler, Sızıntı), `todo.md` §4, §2.2 (L7, L8)

Toplam: 4 yöntem × 2 protokol (P3, P2) × 3 tekrar × 5 fold = **120 eğitim**.

## Görevler
- [ ] `train.py`/`scripts/04_train.py`: ResNet18 (ImageNet, tam fine-tune, dropout 0.25), AdamW lr=1e-4 wd=1e-4, cosine + 1 epoch warm-up, batch 32, ≤60 epoch, early stopping sabır 10 (iç val macro-F1), ağırlıklı CE (**ağırlıklar yalnız eğitim fold'undan**), augmentation yok, AMP + deterministik, eğitim tohumu 42+r.
- [ ] Çalıştırma başına `runs/{P3,P2}/{method}/rep{r}_fold{k}/`: checkpoint (en iyi val), log, config kopyası, commit hash (kirli ağaç uyarısı), tohumlar, epoch süreleri, `oof_pred.csv` (seg_id, y_true, y_prob, y_pred).
- [ ] Çalıştırma öncesi assert: train/val/test `seg_id` kesişimi boş. Test fold'u hiçbir karar için kullanılmaz (yalnız son tahmin).
- [ ] Resumable: tamamlanmış fold'ları atla. Önce 1 yöntem × 1 fold **duman testi**, süre tahmini bildir, sonra tam koşu.
- [ ] `eval.py`: fold başına Accuracy, Macro-F1, Ictal Recall (+ Ictal precision, balanced acc., Cohen κ, P2'de ROC-AUC); 15 değer ortalama ± std; OOF karışıklık matrisleri → `results/d1_metrics.csv`.
- [ ] L10(b): genlik-istatistiği lojistik regresyon referansı (P3, P2), aynı fold'larla.
- [ ] D2 kalan ölçümler: eğitim süresi (epoch süresi, durma epoch'u, toplam; 15 koşu ort.), CNN inference (batch=1, GPU ve CPU) ve uçtan uca (dönüşüm+CNN) ms/örnek → `results/d2_train_infer.csv`.

## Kabul / Durdurma
- 120 koşu tamam, assert'ler geçti. Skorları **test verisine bakarak ayarlama yok**; beklenenden düşük/yüksek sonucu olduğu gibi raporla. Eğitim çökmesi/NaN/anormal %100 → **dur ve bildir**.
- Bitince **Rapor**'u doldur (ana sayılar tablosu dahil), özetle, **Faz 5 için onay bekle**.

---
## Rapor
**Tarih:** 2026-11-26 · **Sonuç:** 120/120 koşu tamamlandı (toplam ~8 dk, RTX 5060 Ti), NaN/çökme/anormal %100 yok; assert'ler (train/val/test kesişimi boş) her koşuda geçti. En uzun koşu 29 epoch.

### Yapılanlar
- `src/eeg02/train.py`, `scripts/04_train.py` (resumable; `DONE` işareti), `src/eeg02/eval.py`, `scripts/05_eval.py`, `scripts/05b_d2_train_infer.py`. Protokol aynen: ResNet18 ImageNet, dropout 0.25, AdamW 1e-4/1e-4, 1 epoch warm-up + cosine (adım bazlı), batch 32, ≤60 epoch, sabır 10 (iç val macro-F1), sınıf ağırlıkları yalnız eğitimden, augmentation yok, AMP + deterministik, tohum 42+r. Test fold'u yalnız en iyi (iç val) checkpoint ile son tahmin için kullanıldı.
- Çıktılar (`/mnt/data/datasets/eeg02/`): `runs/{P3,P2}/{method}/rep{r}_fold{k}/` (best.pt, log.csv, config.json, common.yaml, summary.json, oof_pred.csv), `results/d1_metrics.csv` (koşu başına), `d1_summary.csv`, `d1_confusion_oof.csv`, `d2_train_infer.csv`, `logs/train_d1.log`.
- L10(b): genlik LR (std, min, max; ham sinyal; dış eğitim kısmı = train+val), aynı 15 fold.

### Ana sonuçlar (15 koşu, ort. ± std)
**P3 (3 sınıf)**
| Yöntem | Accuracy | Macro-F1 | Ictal Recall | κ |
|---|---|---|---|---|
| Connectogram | 0.946 ± 0.018 | 0.948 ± 0.018 | 0.933 ± 0.041 | 0.915 ± 0.029 |
| HVG | 0.929 ± 0.031 | 0.924 ± 0.032 | 0.850 ± 0.071 | 0.888 ± 0.049 |
| NVG | 0.915 ± 0.026 | 0.905 ± 0.029 | 0.817 ± 0.086 | 0.866 ± 0.041 |
| RP | 0.926 ± 0.022 | 0.929 ± 0.024 | 0.950 ± 0.050 | 0.885 ± 0.034 |
| Genlik LR (ref.) | 0.604 ± 0.046 | 0.648 ± 0.042 | 0.910 ± 0.076 | 0.381 ± 0.074 |

**P2 (2 sınıf)**
| Yöntem | Accuracy | Macro-F1 | Ictal Recall | κ | ROC-AUC |
|---|---|---|---|---|---|
| Connectogram | 0.964 ± 0.025 | 0.959 ± 0.029 | 0.927 ± 0.068 | 0.919 ± 0.058 | 0.993 ± 0.009 |
| HVG | 0.924 ± 0.032 | 0.911 ± 0.040 | 0.817 ± 0.103 | 0.823 ± 0.079 | 0.970 ± 0.025 |
| NVG | 0.903 ± 0.051 | 0.885 ± 0.063 | 0.777 ± 0.131 | 0.772 ± 0.123 | 0.950 ± 0.036 |
| RP | 0.971 ± 0.018 | 0.968 ± 0.021 | 0.953 ± 0.035 | 0.935 ± 0.041 | 0.996 ± 0.005 |
| Genlik LR (ref.) | 0.943 ± 0.031 | 0.936 ± 0.036 | 0.910 ± 0.066 | 0.872 ± 0.072 | — |

Balanced acc. ve Ictal precision `d1_summary.csv` içinde.

### D2 (eğitim + inference) — `results/d2_train_infer.csv`
| Yöntem | Eğitim (P3, s/koşu) | Epoch (s) | Durma epoch'u | CNN GPU b=1 (ms) | CNN CPU 1 çekirdek (ms) | Uçtan uca GPU (ms) | Uçtan uca CPU (ms) |
|---|---|---|---|---|---|---|---|
| Connectogram | 5.0 ± 3.3 | 0.30 | 15.7 | 1.11 | 28.2 | 1.87 | 28.9 |
| NVG | 5.5 ± 1.2 | 0.26 | 20.2 | 1.12 | 27.5 | 6.46 | 33.5 |
| HVG | 5.7 ± 1.0 | 0.26 | 21.3 | 1.12 | 27.4 | 3.02 | 29.8 |
| RP | 4.3 ± 0.8 | 0.26 | 16.1 | 1.12 | 30.5 | 101.9 | 131.1 |
(P2 eğitim süreleri ~2.3–3.0 s; ayrıntı CSV'de.) Uçtan uca = tek çekirdek CPU dönüşüm + CNN; CNN süresi temsilden bağımsız, fark dönüşümden gelir. Ölçüm: P3 rep0_fold0 checkpoint'i, batch=1, 10 ısınma + 100 ölçüm, medyan; GPU süresi H2D/D2H dahil, fp32.

### Bulgular / notlar
- Sıralama P3'te Connectogram > HVG ≈ RP > NVG (F1); P2'de RP ≳ Connectogram ≫ HVG > NVG. Farklar çoğunlukla 1–2 std içinde; anlamlılık Faz 5'te (Nadeau-Bengio, Holm, McNemar, Friedman) test edilecek, burada iddia edilmiyor. Hiçbir ayar test verisine bakılarak yapılmadı.
- **Kısayol uyarısı (L10b):** genlik LR P2'de acc 0.943 / F1 0.936 — N,F vs S ayrımı basit genlik (std/min/max) ile büyük oranda yapılabiliyor; NVG/HVG P2'de bu referansın altında. P3'te ise 0.604 (Z,O ile N,F ayrımı genlikle zor). Makalede tartışılmalı; P2 sonuçları bu referansla birlikte yorumlanmalı.
- Eğitim süresi küçüktür (~5 s/koşu; ~340 görüntü), connectogram std'si büyük çünkü ilk koşu (smoke, `--force` ile yeniden) CUDA ısınmasını içerir.
- Sapma: ilk smoke koşusu commit sonrası `--force` ile yeniden çalıştırıldı. `summary.json` `dirty=True` olan 102 koşu, eğitim sırasında oluşturulan **izlenmeyen** eval scriptlerinden kaynaklı; eğitim kodu commit `f639bee` ile aynıdır (tümünde aynı hash).
- Çıkarım ölçümü yalnız P3 checkpoint'i ile; tek çekirdek CPU `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`.

**Faz 5 için açık onay bekleniyor.**
