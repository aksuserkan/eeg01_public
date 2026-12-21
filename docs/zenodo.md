# Zenodo DOI: depoyu arşivleme ve DOI alma

**Tarih:** 2026-12-14, güncelleme 2026-12-21 · **Depo:** https://github.com/aksuserkan/eeg01_public (açık) ·
**Durum:** yapılmadı

Bu belge, kodun ve sonuçların Zenodo'da arşivlenip kalıcı bir DOI alması için gereken adımları anlatır. Adımların
bir kısmını yalnız siz yapabilirsiniz, çünkü kendi Zenodo ve GitHub hesaplarınızla giriş gerekiyor. Her adımda kimin
ne yapacağı belirtildi.

## Neden gerekli?

Scientific Reports için Zenodo **zorunlu değil**; Code availability beyanında GitHub adresi de verilebilir. Zenodo'nun
katkısı şunlar:

- **Kalıcılık:** GitHub deposu değişebilir ya da silinebilir. Zenodo arşivi değiştirilemez ve silinmez.
- **Doğrulanabilirlik:** Makaledeki sayıların hangi kodla üretildiği, gönderim anındaki hâliyle sabitlenir. Ön-kayıtlar
  bağımsız bir zaman damgası taşımadığı için (Methods) bu sabitleme iddiayı güçlendirir.
- **Atıf:** Kod ayrı olarak atıf alabilir.

## Nasıl çalışır?

Zenodo, GitHub'daki bir depoyu izlemeye başlar. Depoda her yeni **release** yayımlandığında, deponun o anki kopyasını
(zip) arşivler ve ona bir DOI verir. Release olmadan arşiv oluşmaz; yalnız commit veya push yetmez.

**Hangi depo?** Arşivlenecek depo **`aksuserkan/eeg01_public`**. Bu depo 2026-12-21'de oluşturuldu ve çalışma deposu
`aksuserkan/eeg01`'in yeniden yazılmış `main` geçmişinin tamamını içerir. Böylece Ek Tablo S14'teki ön-kayıt
hash'leri bu depoda bulunur. `aksuserkan/eeg01` çalışma deposu olarak özel kalır ve Zenodo'ya bağlanmaz.

Yerel klonun `origin`'i hâlâ `aksuserkan/eeg01`'i gösterir. eeg01_public'e gönderim adresle yapılır:

```
git push https://github.com/aksuserkan/eeg01_public.git main:main
```

eeg01_public'te olmayan bir commit release'e girmez. Her release'ten önce iki deponun `main`'i karşılaştırılmalıdır.

---

## Adım 0. Depoyu açmak (siz)

**Yapıldı (2026-12-21):** `aksuserkan/eeg01_public` açık (public). Aşağıdaki adımlar kayıt için duruyor. Zenodo yalnız açık depoları arşivler. Ayrıca makaledeki adres
okuyucular için ancak depo açıkken çalışır.

1. https://github.com/aksuserkan/eeg01_public → **Settings** → en altta **Danger Zone** → **Change repository
   visibility** → **Make public**.
2. Açmadan önce depoyu son bir kez gözden geçirin. Açık depo hemen yayımlanmış sayılır; kopyalanmış veya önbelleğe
   alınmış içerik sonradan geri alınamaz.

Komut satırından da yapılabilir:

```
gh repo edit aksuserkan/eeg01_public --visibility public --accept-visibility-change-consequences
```

## Adım 1. Zenodo'ya GitHub ile giriş (siz, bir kez)

1. https://zenodo.org adresine gidin.
2. **Log in** → **Log in with GitHub** seçin.
3. GitHub bir izin ekranı açar: Zenodo, açık depolarınızı okumak ve release'leri izlemek (webhook kurmak) için izin
   ister. **Authorize** deyin. Kuruluş (organization) erişimi sorulursa gerek yok; depo kişisel hesabınızda.
4. İlk girişte Zenodo profilinizi doldurun: ad, soyad ve isterseniz kurum. Bu bilgiler kayıtta görünebilir.

## Adım 2. Depoyu Zenodo'da açmak (siz)

1. Zenodo'da sağ üstteki hesap menüsünden **GitHub** sayfasına gidin:
   https://zenodo.org/account/settings/github/
2. Depo listesi boşsa ya da `eeg01_public` görünmüyorsa **Sync now** düğmesine basın. Liste birkaç saniyede yenilenir.
3. `aksuserkan/eeg01_public` satırındaki anahtarı **On** yapın. `aksuserkan/eeg01` listede görünürse onu açmayın.

> **Sıra önemli.** Anahtar açılmadan önce yapılmış release'ler arşivlenmez. Önce anahtarı açın, sonra release
> oluşturun.

Arayüzdeki menü ve düğme adları zamanla değişebilir. Bulamazsanız Zenodo'nun "GitHub integration" yardım sayfasına
bakın.

## Adım 3. Kayıt bilgilerini tamamlamak (önerilir, Claude yapabilir)

Zenodo yazarları, başlığı ve lisansı depodaki `CITATION.cff` dosyasından okur. Dosyada şu an şunlar var:

- başlık, tür (`software`)
- üç yazar: Serkan Aksu, Bayram Akgül, Gökhan Kutluana
- lisans: MIT

**Eksik olanlar:** yazarların ORCID numaraları, kurumları ve kısa bir özet (`abstract`). Bunlar olmadan da kayıt
oluşur, ama kayıt daha zayıf görünür ve yazarlar Zenodo'da profillerine bağlanmaz.

**Sizden gereken:** her yazar için ORCID (varsa) ve kurum adı. İletirseniz Claude `CITATION.cff` dosyasını tamamlar,
geçerliliğini denetler ve gönderir.

> **Dikkat:** `CITATION.cff` içinde hatalı bir alan varsa Zenodo arşivi **oluşturamaz** ve bunu ancak Zenodo'daki
> GitHub sayfasında hata olarak görürsünüz. Dosya her değiştirildiğinde denetlenmeli.

## Adım 4. İlk release: `v1.0.0` (siz ya da Claude)

**Claude yaparsa:** önce yerel `main`'in eeg01_public'teki `main` ile aynı olduğunu denetler, sonra şu komutu
çalıştırır. `--repo` gereklidir, çünkü yerel klonun `origin`'i `aksuserkan/eeg01`'dir.

```
gh release create v1.0.0 --repo aksuserkan/eeg01_public --target main \
  --title "v1.0.0: code and results as submitted" --notes "..."
```

**Elle yapmak için:**

1. https://github.com/aksuserkan/eeg01_public → sağdaki **Releases** → **Draft a new release**.
2. **Choose a tag** kutusuna `v1.0.0` yazın ve **Create new tag: v1.0.0 on publish** seçin. Hedef dal (**Target**)
   `main` olmalı.
3. **Release title:** örneğin `v1.0.0: code and results as submitted`.
4. **Description:** kısa bir açıklama. Örneğin: "Code, frozen splits, per-run results, pre-registrations and
   manuscript sources for the submitted version."
5. **Set as a pre-release** işaretlemeyin. **Publish release** deyin.

Birkaç dakika içinde Zenodo arşivi alır ve kaydı yayımlar. Kaydı Zenodo'daki GitHub sayfasında (Adım 2'deki sayfa)
ve e-postanızda görürsünüz.

## Adım 5. İki DOI (bilgi)

Zenodo iki ayrı DOI verir:

| DOI | Neyi gösterir | Ne zaman kullanılır |
|---|---|---|
| **Sürüm DOI'si** | Yalnız `v1.0.0` arşivini | Belirli bir sürüme atıf |
| **Kavram (concept) DOI** | Tüm sürümleri; her zaman en yenisine yönlenir | **Makalede bunu kullanacağız** |

Kavram DOI'si, kayıt sayfasında "Cite all versions" gibi bir başlık altında yer alır.

## Adım 6. DOI'yi makaleye yazmak ve `v1.0.1` (Claude)

**Sorun:** Makale depoda duruyor, DOI ise ancak ilk release'ten sonra belli oluyor. Bu yüzden `v1.0.0` arşivindeki
makalede adres hâlâ `[CHECK]` olarak kalır.

**Çözüm:**

1. DOI'yi Claude'a iletin.
2. Claude, `[CHECK]` yerine depo adresini ve kavram DOI'sini yazar:
   - `docs/reports/paper/sections/05_statements.tex` (Code availability)
   - `docs/reports/paper/sections/06_supplementary.tex` (S2)
3. PDF'leri ve paketleri yeniden üretir ve denetler:
   - `docs/reports/paper/` içinde `main` ve `supplementary` için sırayla `pdflatex`, `bibtex`, `pdflatex`, `pdflatex`
   - `python scripts/52_p16_submission.py`
   - `python scripts/51_p16_supplementary_package.py`
   - `python scripts/12_check_numbers.py`
4. Commit'ler ve `aksuserkan/eeg01_public`'e gönderir (sizin onayınızla). İsterseniz aynı commit'ler `aksuserkan/eeg01`'e de
   gönderilir.
5. `v1.0.1` release'i yapılır. Bu arşiv, dergiye gönderilen makaleyle birebir aynı olur. Makaledeki kavram DOI'si
   otomatik olarak `v1.0.1`'e yönlenir.

İsterseniz README'ye bir DOI rozeti (badge) de eklenir.

## Sonraki sürümler

Hakem revizyonundan sonra kod veya sonuçlar değişirse yeni bir release (`v1.1.0` gibi) yapılır. Kavram DOI'si
değişmez ve yeni sürüme yönlenir; makalede bir şey değiştirmek gerekmez.

---

## Dikkat edilecekler

- **Zenodo kayıtları silinmez.** Kayıt bilgileri (açıklama, anahtar kelimeler, kurumlar) sonradan Zenodo'da elle
  düzenlenebilir, ama arşivlenen dosyalar değiştirilemez. Release'ten önce deponun istenen hâlde olduğundan emin olun.
- **Yalnız `aksuserkan/eeg01_public` arşivlenmeli.** `aksuserkan/eeg01` çalışma deposudur ve özel kalır.
  `aksuserkan/eeg02-private` ve eski geçmişin yerel yedeği (`/home/serkan/git/eeg02_prerewrite_2026-12-14.bundle`)
  yeniden yazılmamış geçmişi içerir. Bunlar için Zenodo anahtarı açılmamalıdır.
- **Arşivin içeriği:** kod, dondurulmuş fold dosyaları, koşu başına sonuçlar, ön-kayıtlar, makale kaynakları ve ek
  paket. EEG verisi yok. Arşiv (zip) yaklaşık 50 MB; Zenodo'nun kayıt başına sınırının (50 GB) çok altında.
- **Lisans:** kod MIT, belgeler CC BY 4.0 (`LICENSE`, `LICENSE-docs`). Zenodo kaydında `CITATION.cff`'teki MIT
  görünür; belgelerin CC BY 4.0 olduğu `LICENSE-docs` dosyasında ve README'de yazılı.

## Sorun giderme

| Belirti | Olası neden | Ne yapılır |
|---|---|---|
| Release yapıldı ama Zenodo'da kayıt yok | Anahtar release'ten sonra açıldı | Anahtarın açık olduğunu kontrol edin, yeni bir release yapın (`v1.0.1`) |
| Zenodo'daki GitHub sayfasında hata | `CITATION.cff` içinde geçersiz alan | Hata mesajını Claude'a iletin; dosya düzeltilip yeni release yapılır |
| Depo listede yok | Depo hâlâ özel ya da liste güncel değil | Depo açık mı bakın (Adım 0); sonra **Sync now**; olmazsa çıkış yapıp yeniden GitHub ile girin |
| Yazar adları yanlış ya da eksik | `CITATION.cff` eksik | Zenodo'da kaydı elle düzenleyin ve dosyayı da düzeltin |

## Kontrol listesi

- [x] `aksuserkan/eeg01_public` açık (public) yapıldı (siz)
- [ ] Zenodo'ya GitHub ile giriş (siz)
- [ ] `aksuserkan/eeg01_public` anahtarı **On** (siz)
- [ ] ORCID ve kurum bilgileri iletildi; `CITATION.cff` tamamlandı (siz + Claude)
- [ ] `v1.0.0` release'i (siz ya da Claude)
- [ ] Kavram DOI'si alındı ve Claude'a iletildi (siz)
- [ ] `[CHECK]` dolduruldu, PDF'ler ve paketler yeniden üretildi, denetimler geçti (Claude)
- [ ] `v1.0.1` release'i; makaledeki DOI çözülüyor (siz ya da Claude)
