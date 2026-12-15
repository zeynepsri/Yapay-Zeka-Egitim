# 📝 Dünya 09: Ezberci Öğrenci
### Overfitting, Doğrulama, Cross-Validation, Pipeline ve Data Leakage

> 🧠 **Akılda Kalsın:** **Ezberleyen sınavda kalır.** Bir model eğitim verisinde ne kadar iyi olursa olsun, önemli olan **hiç görmediği** verideki başarısıdır. Ve sınav soruları hiçbir şekilde (kazara bile) öğrenciye sızmamalıdır.

---

## 🎬 Sahne

Pito üniversite sınavına hazırlanan iki kuzenine özel ders veriyor: **Ezber Emre** ve **Anlayan Aslı.**

> 🤖 **Pito:** Size 100 tane çözümlü fizik sorusu verdim. Çalıştınız mı?
>
> 😎 **Emre:** Hepsini ezberledim! Soru 47'nin cevabı C, soru 83'ünki 12 Newton. İstediğini sor!
>
> 🙂 **Aslı:** Ben bazılarını yanlış yapıyorum ama kuvvetin nasıl çalıştığını anladım.
>
> *(Deneme sınavında daha önce görmedikleri sorular...)*
>
> 😰 **Emre:** Bu soruyu hiç görmedim! %30...
> 🙂 **Aslı:** %85!

Emre **ezberledi** (overfitting). Aslı **genelledi.** Makine öğrenmesinde istediğimiz model her zaman Aslı'dır.

---

## 🎯 Üç Durum: Az Öğrenme, Ezber, Tam Kıvam

```
     ●  ●                        ●  ●                        ●  ●
    ●     ●                     ●     ●                     ●     ●
   ●───────●──────             ●  ╭─╮  ●                  ●╭╮  ╭╮●
  ●          ●                ● ╭╯   ╰╮ ●                ●╯╰╮╭╯╰●
                                                            ╰╯
  😴 AZ ÖĞRENME               😊 TAM KIVAM                 🤓 EZBER
  (underfitting)              (good fit)                   (overfitting)
  Model çok basit,            Genel deseni yakaladı        Her noktadan geçmek için
  deseni yakalayamıyor                                     çılgın bir eğri çizdi

  Eğitim: kötü                Eğitim: iyi                  Eğitim: MÜKEMMEL
  Test:   kötü                Test:   iyi                  Test:   KÖTÜ
```

| Belirti | Teşhis | Tedavi |
|---|---|---|
| Eğitim kötü, test kötü | 😴 Az öğrenme | Daha karmaşık model, daha iyi özellikler, daha uzun eğitim |
| Eğitim çok iyi, test kötü | 🤓 Ezber | Daha basit model, **daha çok veri**, regülarizasyon, erken durdurma |
| İkisi de iyi ve yakın | 😊 Tam kıvam | Kutla! 🎉 |

---

## 🗂️ Veriyi Üçe Böl: Eğitim, Doğrulama, Test

> 🤖 **Pito:** Testte en iyi skoru veren modeli seçeyim o zaman!
>
> 🎓 **Hocası Ayten Hanım:** Dur! O zaman test sorularına göre karar vermiş olursun. Test **son sınav** gibidir; sadece **en sonda, bir kere** bakılır. Model seçmek için ayrı bir **deneme sınavı** lazım.

```
  ┌─────────────────────────────────┬────────────┬───────────┐
  │         EĞİTİM (%60-70)          │ DOĞRULAMA  │   TEST    │
  │    Model bundan öğrenir          │  (%15-20)  │  (%15-20) │
  │    📚 ders kitabı                │ 📝 deneme   │ 🎓 son     │
  │                                 │   sınavları │   sınav   │
  └─────────────────────────────────┴────────────┴───────────┘
                                     Model ve ayar  SADECE EN SONDA
                                     seçmek için    BİR KERE bakılır
```

> 🪤 **Pito'nun Tuzağı:** Test skoruna bakıp "biraz daha ayarlayayım" deyip tekrar test etmek, son sınavın sorularını görüp tekrar çalışmaktır. Bunu 20 kez yaparsan test skorun **iyimser** bir yalan olur. Gerçek dünyada model daha kötü çıkar.

---

## 🔄 Cross-Validation: Tek Deneme Sınavı Şansa Bağlı Olabilir

Doğrulama setin küçükse, şans eseri kolay sorulara denk gelebilir. Çözüm: **K-Katlı Çapraz Doğrulama.** Veriyi K parçaya böl, her parça bir kez deneme sınavı olsun:

```
   Kat 1:  [📝 doğ.] [📚 eğt] [📚 eğt] [📚 eğt] [📚 eğt]  → skor 0.84
   Kat 2:  [📚 eğt] [📝 doğ.] [📚 eğt] [📚 eğt] [📚 eğt]  → skor 0.87
   Kat 3:  [📚 eğt] [📚 eğt] [📝 doğ.] [📚 eğt] [📚 eğt]  → skor 0.81
   Kat 4:  [📚 eğt] [📚 eğt] [📚 eğt] [📝 doğ.] [📚 eğt]  → skor 0.86
   Kat 5:  [📚 eğt] [📚 eğt] [📚 eğt] [📚 eğt] [📝 doğ.]  → skor 0.85
                                            Ortalama: 0.846 ± 0.02 ✅
```

```python
from sklearn.model_selection import cross_val_score
skorlar = cross_val_score(model, X_egitim, y_egitim, cv=5, scoring="roc_auc")
print(f"{skorlar.mean():.3f} ± {skorlar.std():.3f}")
```

`±` kısmı çok değerli: modelin ne kadar **kararlı** olduğunu söyler.

> 🤖 **Pito diyor ki:** Sınıflandırmada `StratifiedKFold` kullanılır (sklearn bunu otomatik yapar): her katta sınıf oranları aynı kalır. Zaman serisinde (hisse fiyatı, hava durumu) ise **asla karıştırma**, geçmişle eğitip gelecekle test et: `TimeSeriesSplit`.

---

## 🎛️ Hiperparametre Ayarı

**Parametre:** Modelin veriden **kendisinin** öğrendiği şeyler (regresyon katsayıları, ağaçtaki sorular).
**Hiperparametre:** **Senin** eğitimden önce seçtiğin ayarlar (`max_depth`, `n_estimators`, `learning_rate`, `C`).

En iyi hiperparametreleri cross-validation ile ararız:

```python
from sklearn.model_selection import GridSearchCV

arama = GridSearchCV(
    RandomForestClassifier(random_state=0),
    param_grid={"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 5, 20]},
    cv=5, scoring="roc_auc", n_jobs=-1,
)
arama.fit(X_egitim, y_egitim)           # 4 × 3 × 5 = 60 eğitim!
arama.best_params_                      # {'max_depth': 10, 'min_samples_leaf': 5}
arama.best_score_
```

Çok fazla kombinasyon varsa `RandomizedSearchCV` rastgele bir alt kümesini dener, çok daha hızlıdır.

---

## 🕳️ Data Leakage: Sınav Sorularının Sızması

Profesyonellerin bile düştüğü, en tehlikeli tuzak. Model eğitim sırasında, **gerçek hayatta tahmin anında elinde olmayacak** bir bilgiye erişirse ne olur? Test skoru harika çıkar, gerçek hayatta model çöker.

### Sızıntı Türleri

**1) Ön işlemi bölmeden önce yapmak**
```python
X_olcekli = StandardScaler().fit_transform(X)     # ❌ Ortalamayı TEST verisini de görerek hesapladı
X_tr, X_te = train_test_split(X_olcekli, ...)
```

**2) Özellik seçimini bölmeden önce yapmak** (`ornekler.py`'de bunun ne kadar büyük bir yalan ürettiğini göreceksin: **tamamen rastgele** veride %90 başarı! 😱)

**3) Hedefi ele veren özellikler**
> Bir hastanın "kanser" olup olmayacağını tahmin ediyorsun. Özelliklerden biri "kemoterapi_aldı_mi". Model %99 başarılı! ...çünkü cevabı zaten biliyor. Ama tahmin anında (hastalık teşhisinden önce) bu bilgi **yoktur.**

**4) Zaman sızıntısı**
> Bugünün hisse fiyatını tahmin etmek için yarının verisini kullanmak. Rastgele `train_test_split` zaman serisinde bunu yapar!

**5) Aynı kişinin hem eğitimde hem testte olması**
> Bir hastanın 10 röntgeni var. 7'si eğitimde, 3'ü testte. Model **hastayı** tanımayı öğrenir, hastalığı değil. Çözüm: `GroupKFold`.

> 🤖 **Pito diyor ki:** Kendine her zaman şunu sor: **"Gerçek hayatta tahmin yapacağım anda bu bilgi elimde olacak mı?"** Cevap hayırsa, o özellik ya da o işlem bir sızıntıdır. Ve test skorun "fazla iyi" görünüyorsa, sevinmeden önce şüphelen. 🕵️

---

## 🔧 Pipeline: Sızıntıya Karşı Kalkan

Bütün ön işlem adımlarını ve modeli **tek bir nesnede** birleştir:

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

sayisal = Pipeline([
    ("doldur", SimpleImputer(strategy="median")),
    ("olcekle", StandardScaler()),
])
kategorik = Pipeline([
    ("doldur", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
on_isleme = ColumnTransformer([
    ("sayi", sayisal, ["yas", "gelir", "borc"]),
    ("kat", kategorik, ["sehir", "meslek"]),
])
model = Pipeline([
    ("on_isleme", on_isleme),
    ("siniflandirici", RandomForestClassifier()),
])

model.fit(X_egitim, y_egitim)       # Her şey SADECE eğitim verisinden öğrenilir ✅
model.predict(X_test)               # Test aynı adımlardan geçer ✅
```

Pipeline'ın faydaları:
- 🛡️ Cross-validation'da her katta ön işlem **yeniden ve sadece o katın eğitim kısmıyla** yapılır → sızıntı imkânsız
- 📦 Tek bir dosyaya kaydedilir, yeni veri gelince **aynı adımlar** otomatik uygulanır
- 🧹 Kod temiz ve tekrar kullanılabilir

### 💾 Modeli Kaydetmek

```python
import joblib
joblib.dump(model, "kredi_modeli.joblib")
model = joblib.load("kredi_modeli.joblib")     # Başka bir programda, aylar sonra
```

---

## 📈 Öğrenme Eğrisi: Daha Çok Veri İşe Yarar mı?

Eğitim verisi miktarını artırarak eğitim ve doğrulama skorlarını çiz:

```
  skor
   │ ─────────────────── eğitim
   │          ___________ doğrulama        Aralarında büyük boşluk + doğrulama hâlâ yükseliyor?
   │      ___/                             → DAHA ÇOK VERİ İŞE YARAR 📈
   │   __/
   │  /
   └────────────────────── eğitim örneği sayısı

  skor
   │ ═══════════════════ eğitim
   │ ═══════════════════ doğrulama         İkisi de düşük ve birleşmiş?
   │                                       → Veri değil, MODEL yetersiz. Daha güçlü model dene.
   └──────────────────────
```

```python
from sklearn.model_selection import learning_curve
```

---

## 🎒 Çantana Koy

```
Eğitim iyi + test kötü = 🤓 ezber   |  İkisi de kötü = 😴 az öğrenme
Eğitim / doğrulama / TEST (son sınav, en sonda BİR kere)
```
```python
cross_val_score(model, X, y, cv=5, scoring="roc_auc")     # ortalama ± sapma
GridSearchCV(model, param_grid, cv=5).fit(X, y).best_params_
RandomizedSearchCV(...)                                    # hızlı arama
Pipeline([("adim", ...), ("model", ...)])                  # sızıntı kalkanı 🛡️
ColumnTransformer([("sayi", ..., sayisal_sutunlar), ("kat", ..., kategorik)])
SimpleImputer  OneHotEncoder(handle_unknown="ignore")
learning_curve(...)                                        # daha çok veri gerekli mi?
joblib.dump(model, "m.joblib");  joblib.load(...)
"Tahmin anında bu bilgi elimde olacak mı?" 🕵️
```

## 🏋️ Sıra Sende

1. ⭐ `load_breast_cancer` ile lojistik regresyonun 5-katlı cross-validation skorunu hesapla.
2. ⭐ Bir karar ağacında `max_depth`'i değiştirerek az öğrenme / tam kıvam / ezber üçlüsünü göster.
3. ⭐⭐ `ornekler.py`'deki özellik seçimi sızıntısını düzelt: `SelectKBest`'i bir Pipeline'ın içine koy ve cross-validation yap. Skor ne oldu?
4. ⭐⭐ Projedeki GridSearch'ü `RandomizedSearchCV` ile değiştir (`n_iter=20`). Süre ve skor farkı?
5. ⭐⭐⭐ Kaydettiğin modeli **başka bir Python dosyasında** yükle ve kullanıcıdan alınan bilgilerle tahmin yap.

## 🛠️ Dünyanın Projesi: Uçtan Uca Kredi Onay Modeli 🏦

[`proje_kredi_onay.py`](proje_kredi_onay.py): Bir bankanın 6000 kredi başvurusu: sayısal ve kategorik sütunlar, eksik değerler, hatta içinde **sinsi bir sızıntı sütunu** var! Bir profesyonelin yapacağı gibi:
1. 🕵️ Sızıntı avı: "fazla iyi" bir sütunu yakala ve çıkar
2. 🗂️ Eğitim / test ayrımı (test kilitli bir kasada 🔒)
3. 🔧 ColumnTransformer + Pipeline
4. 🔄 Üç modeli cross-validation ile karşılaştır
5. 🎛️ Kazanana GridSearch
6. 📈 Öğrenme eğrisi: daha çok veri toplamaya değer mi?
7. 🎓 Kasayı aç: test setinde **tek bir kez** son değerlendirme
8. 💾 Modeli kaydet, yükle, yeni bir başvuruyu değerlendir

```bash
python proje_kredi_onay.py
# → modeller/kredi_modeli.joblib, ciktilar/kredi_onay.png
```

---

**🎉 Bölge 2 bitti!** Artık klasik makine öğrenmesinin bütün temel taşlarını biliyorsun.

**➡️ Sonraki Dünya:** [🏭 Montaj Hattı](../10-sinir-agi-sifirdan/). Bölge 3: **Derin öğrenme** başlıyor! Kendi sinir ağımızı sıfırdan kuruyoruz. 🧠
