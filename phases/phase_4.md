# Faz 4 — Deney 1: eğitim (120 çalıştırma) + D2 eğitim/inference (1–2 gün)

**Durum:** BEKLEMEDE · **Önkoşul:** Faz 3 raporu onaylandı + **eğitim için açık onay** · **Okunacaklar:** CLAUDE.md (Ortak hiperparametreler, Sızıntı), `todo.md` §4, §2.2 (L7, L8)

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
_(Faz bitince doldurulur.)_
