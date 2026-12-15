# 🔬 Dünya 18: Laboratuvar Defteri
### Tekrarlanabilirlik ve Deney Takibi

> 🧠 **Akılda Kalsın:** Gerçek bir bilim insanı her deneyini deftere yazar: hangi malzeme, hangi sıcaklık, kaç dakika, ne oldu. Yazmadığı deney **yapılmamış sayılır**, çünkü ne tekrar edebilir ne de başkasına gösterebilir. Makine öğrenmesinde her eğitim bir deneydir ve onlarcasını yaparsın. **Defter tutmazsan kaybolursun.**

---

## 🎬 Sahne

Cuma akşamı. Pito ekranın karşısında saçını (olsaydı) yoluyor.

> 🤖 **Pito:** Salı günü %97.8 doğruluk almıştım! Şimdi aynı kodu çalıştırıyorum, %95.1 çıkıyor. 😱
>
> 👩‍🔬 **Dr. Selin (laboratuvar şefi):** Salı günü öğrenme oranı neydi?
>
> 🤖 **Pito:** 0.001... ya da 0.003? Bir ara dropout'u da değiştirmiştim galiba...
>
> 👩‍🔬 **Dr. Selin:** Tohumu sabitlemiş miydin?
>
> 🤖 **Pito:** Tohum ne? 🌱
>
> 👩‍🔬 **Dr. Selin:** Hmm. Veri setinin hangi versiyonuydu? Kütüphane sürümlerin aynı mı? Hangi dosyanın hangi halini çalıştırdın?
>
> 🤖 **Pito:** ...
>
> 👩‍🔬 **Dr. Selin:** Al şu defteri. Bugünden sonra **her** deneyi yazacaksın. 📓

---

## 🎲 1. Rastgelelik: Tohum (Seed)

Makine öğrenmesinde her yerde zar atılır: başlangıç ağırlıkları, veriyi karıştırma, dropout, train/test bölme... Bilgisayardaki "rastgele" sayılar aslında bir **tohumdan** başlayan, tahmin edilebilir bir dizidir. Tohumu sabitlersen her seferinde **aynı zarlar** gelir.

```python
import random, numpy as np, torch

def tohum_sabitle(tohum=42):
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    # GPU'da tam tekrarlanabilirlik için:
    # torch.cuda.manual_seed_all(tohum)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

train_test_split(X, y, random_state=42)      # scikit-learn'de de unutma!
```

`ornekler.py` çıktısından:

```
🎲 Tohum YOK, aynı kod 5 kez:   %94.1 %95.0 %93.5 %92.6 %94.4
🔒 Tohum 42, aynı kod 3 kez:    %95.2 %95.2 %95.2
🎯 8 farklı tohum:             ortalama %94.0 ± 1.1  (en kötü %92.6, en iyi %96.3)
```

> 🪤 **Pito'nun Tuzağı:** Tohumu sabitlemek tekrarlanabilirlik sağlar ama **şansı ortadan kaldırmaz**, sadece **dondurur**! Yukarıda aynı model, sadece tohum değişince %92.6 ile %96.3 arasında oynuyor. Yani "yeni fikrim %1 iyileştirdi" dediğinde, belki sadece şanslı bir zar attın. Önemli bir karar vermeden önce **birkaç farklı tohumla** dene ve ortalamaya bak.

---

## 📒 2. Ne Yazılmalı?

Bir deneyi aylar sonra **birebir** tekrar edebilmek için gereken her şey:

| Ne? | Neden? | Örnek |
|---|---|---|
| ⚙️ **Hiperparametreler** | Sonucu en çok bunlar belirler | lr, batch, katman, dropout, epok |
| 🎲 **Tohum** | Aynı zarlar | `tohum: 42` |
| 📊 **Ölçümler** (adım adım) | Sadece son sayı değil, **eğri** önemli | her epokta kayıp, doğruluk |
| 🏁 **Sonuçlar** | Karşılaştırma için | doğrulama doğruluğu, F1 |
| 💾 **Kod versiyonu** | Kod değişti mi? | git commit: `a3f9c21` |
| 🗂️ **Veri versiyonu** | Veri değişti mi? | dosya adı + boyutu ya da özeti (hash) |
| 🧪 **Ortam** | "Bende çalışıyordu" sendromu | Python 3.13, torch 2.x, numpy 2.x |
| 📝 **Not** | Ne denemek istedin? | "Dropout'u artırınca ezber azalır mı?" |
| 🖼️ **Dosyalar** | Grafik, model | `kayip.png`, `model.pt` |

> 🤖 **Pito diyor ki:** Ayarları kodun içine gömme! Bir **ayar dosyasına** (JSON / YAML) koy ve kodun onu okusun. Böylece "kod" ve "deney" birbirinden ayrılır: aynı kodla yüzlerce farklı deney yapabilirsin, her birinin ayar dosyası da deneyin kimlik kartı olur. 🪪

---

## 🧰 3. Profesyonel Araçlar

Bu dünyada kendi mini defterimizi yazacağız (nasıl çalıştığını anlamak için). Gerçek projelerde şu araçlardan birini kullanırsın; hepsi aynı fikrin geliştirilmiş hali:

| Araç | Özellik |
|---|---|
| **MLflow** | Açık kaynak, kendi bilgisayarında çalışır, güzel bir web arayüzü var. Model kaydı da yapar |
| **Weights & Biases (wandb)** | Bulut tabanlı, ekip çalışması için çok güçlü, otomatik grafikler |
| **TensorBoard** | PyTorch / TensorFlow ile gelir, eğitim eğrilerini canlı izlemek için |
| **DVC** | Git'in veri ve modeller için olanı: büyük dosyaların versiyonunu tutar |
| **Hydra** | Karmaşık ayar dosyalarını yönetmek için |

MLflow ile aynı iş:

```python
import mlflow

with mlflow.start_run():
    mlflow.log_params({"lr": 0.001, "katman": 3})
    for epok in range(25):
        ...
        mlflow.log_metric("dogruluk", acc, step=epok)
    mlflow.log_artifact("grafik.png")
# Sonra terminalde:  mlflow ui   →  http://localhost:5000
```

Bizim defterimizle:

```python
from deney_defteri import Deney

with Deney("rakam", parametreler={"lr": 0.001, "katman": 3}) as d:
    for epok in range(25):
        ...
        d.olcum_kaydet(epok=epok, dogruluk=acc)
    d.dosya_kaydet("grafik.png")
```

Gördün mü? Neredeyse aynı! Kendi defterini bir kez yazınca bu araçlar artık **sihir** değil. 🪄

---

## 🔍 4. Hiperparametre Araması

Hangi öğrenme oranı? Kaç katman? Bunu tahmin etmek yerine **sistematik arama** yaparız:

```
   Izgara (grid) arama:                    Rastgele arama:
   lr:  0.1   0.01   0.001                 Her deneyde her ayar rastgele seçilir
   ┌─────┬─────┬─────┐                     ┌─────────────────┐
   │  •  │  •  │  •  │  katman=1           │ •      •    •   │
   ├─────┼─────┼─────┤                     │    •       •    │
   │  •  │  •  │  •  │  katman=2           │  •   •   •    • │
   ├─────┼─────┼─────┤                     │      •     •    │
   │  •  │  •  │  •  │  katman=3           └─────────────────┘
   └─────┴─────┴─────┘
   Her lr için sadece 3 değer denendi      Aynı deney sayısıyla çok daha FAZLA farklı lr denendi
```

> 🤖 **Pito diyor ki:** Rastgele arama genelde ızgaradan **daha iyi** sonuç verir! Çünkü çoğu zaman sadece bir-iki hiperparametre gerçekten önemlidir (genelde öğrenme oranı). Izgara aramada o önemli parametrenin sadece birkaç değerini denersin; rastgele aramada her deneyde **yeni** bir değer denersin. Daha akıllı yöntemler de var (Bayesçi optimizasyon, **Optuna** kütüphanesi) ama rastgele arama harika bir başlangıç.

> 🪤 **Pito'nun Tuzağı:** Öğrenme oranını **log ölçekte** ara: `10 ** rng.uniform(-4, -1)`. Düz aralıkta (`uniform(0.0001, 0.1)`) ararsan denemelerin neredeyse hepsi 0.01 ile 0.1 arasına düşer; asıl ilginç olan 0.0001 ile 0.001 arası hiç denenmez.

> 🪤 **Pito'nun İkinci Tuzağı:** Yüzlerce deneyi **doğrulama** setine bakarak seçersen, doğrulama setine de "ezber" yapmış olursun ([Dünya 9](../09-model-degerlendirme/)'u hatırla). Bu yüzden **test seti** en sonda, sadece **bir kez**, seçilen tek model için kullanılır. Projede de tam böyle yapıyoruz.

---

## 🎒 Çantana Koy

```python
tohum_sabitle(42)                                  # random, numpy, torch (ve cuda)
train_test_split(..., random_state=42)
ayarlar = json.load(open("ayarlar.json"))           # ayarları koddan ayır
pip freeze > requirements.txt                       # ortamı dondur
git commit                                          # kodu dondur

with Deney(ad, parametreler=ayarlar) as d:          # her deneyi yaz
    d.olcum_kaydet(epok=e, kayip=k)
    d.sonuc_kaydet(dogruluk=acc)

# Rastgele arama, lr log ölçekte
# Bir karardan önce: birkaç tohum, ortalama ± sapma
# Test seti: en sonda, bir kez
```

## 🏋️ Sıra Sende

1. ⭐ `ornekler.py`'de tohum sayısını 8'den 30'a çıkar. Ortalama ve sapma değişiyor mu?
2. ⭐ Projeyi iki kez çalıştır, sonra `python deney_defteri.py liste`. "Aynı parametrelerle tekrarlanmış" uyarısı geliyor mu? Sonuçlar aynı mı?
3. ⭐⭐ Projedeki arama sayısını 12'den 40'a çıkar. En iyi sonuç ne kadar iyileşti? Tohum testi bu farkı anlamlı buluyor mu?
4. ⭐⭐ `deney_defteri.py`'ye bir `sil` komutu ekle (durum "hata" olan deneyleri temizlesin). Testini de yaz!
5. ⭐⭐⭐ `pip install mlflow` ile [Dünya 13](../13-cnn/)'teki CNN projesine MLflow ekle ve `mlflow ui` ile deneylerini tarayıcıda karşılaştır.

## 🛠️ Dünyanın Projesi: Deney Avı 🎯

İki dosya:
- [`deney_defteri.py`](deney_defteri.py): Kütüphanesiz **mini deney takip sistemi** (parametreler, adım adım ölçümler, sonuçlar, dosyalar, ortam ve git bilgisi, terminalden listeleme / karşılaştırma / grafik). Testleri: [`test_deney_defteri.py`](test_deney_defteri.py)
- [`proje_deney_avi.py`](proje_deney_avi.py): Defteri kullanarak el yazısı rakam tanıyan ağ için **rastgele arama** yapar, en iyileri bulur, en iyiyi **5 farklı tohumla** sınar ve test setine **bir kez** bakar.

```bash
python proje_deney_avi.py                                    # ~20 sn
python deney_defteri.py liste --sirala dogrulama_dogrulugu   # en iyiden kötüye tablo
python deney_defteri.py karsilastir 3a31 0295                # iki deneyin farkı (id'nin bir parçası yeter)
python deney_defteri.py grafik dogrulama_dogrulugu           # bütün eğriler tek grafikte
pytest -q                                                    # 7 test
```

```
📓 2) Defterden en iyi 3 deney:
id                    ad     durum       süre  dropout  gizli  katman  lr         dogrulama_dogrulugu
────────────────────  ─────  ──────────  ────  ───────  ─────  ──────  ─────────  ───────────────────
20261214-011307-9c1e  arama  tamamlandi  1.55  0.5      128    3       0.0009807  0.9778
20261214-011303-02aa  arama  tamamlandi  0.38  0.2      128    2       0.002768   0.9722
...
🎲 3) En iyi ayar, 5 farklı tohumla (şans mıydı?)
   ortalama %97.1 ± 0.3  (aramada görülen: %97.8)
   🪤 Birinci ile ikinci arasındaki fark, tohumdan gelen oynamadan küçük: aslında berabereler!
```

---

**➡️ Sonraki Dünya:** [🏪 Dükkân Açılışı](../19-deploy/). Laboratuvarda mükemmel çalışan model, kimse kullanamıyorsa hiçbir işe yaramaz!
