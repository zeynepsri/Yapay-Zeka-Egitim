# 🏠 Dünya 05: Emlakçı Hüseyin Bey
### Doğrusal Regresyon: Sayı Tahmin Etmek

> 🧠 **Akılda Kalsın:** Regresyon = **noktaların arasından en iyi çizgiyi geçirmek.** Sonra yeni bir ev geldiğinde, çizgiye bakıp fiyatını okursun.

---

## 🎬 Sahne

Pito ev arıyor. Kadıköy'deki emlakçı Hüseyin Bey'in ofisine giriyor.

> 🤖 **Pito:** Hüseyin Bey, 95 metrekare, 3+1, 10 yıllık bir daire kaç para eder?
>
> 🧔 **Hüseyin Bey** *(gözlüğünü indirir, 2 saniye düşünür)*: 7.5 milyon civarı.
>
> 🤖 **Pito:** Nasıl bu kadar hızlı bildiniz?! 😮
>
> 🧔 **Hüseyin Bey:** 30 yıldır bu mahallede binlerce ev sattım. Kafamda bir hesap var: metrekare başına şu kadar, her oda biraz ekler, eski bina biraz düşürür, deniz görüyorsa uçar gider...

Hüseyin Bey'in "kafasındaki hesap" aslında bir **doğrusal regresyon modelidir:**

```
fiyat ≈ (m² × a) + (oda × b) - (bina yaşı × c) + (deniz manzarası × d) + sabit
```

Biz bu `a, b, c, d` sayılarını Hüseyin Bey'in tecrübesinden değil, **geçmiş satış verisinden** öğreneceğiz.

---

## 📏 Tek Özellikle Başlayalım

Sadece metrekareye bakalım:

```
   fiyat (milyon TL)
     12 │                          •
     10 │                   •   •    •
      8 │            •  •  •  •
      6 │       •  •  •
      4 │   •  •                       ← her nokta bir satılmış ev
      2 │ •
        └──────────────────────────── m²
          50    80    110   140   170
```

Bu noktalardan geçen **en iyi çizgiyi** arıyoruz:

```
   fiyat = w × m² + b
```

- `w` (ağırlık, eğim) → "1 metrekare fazlası fiyatı ne kadar artırır?"
- `b` (kesişim, bias) → çizginin başlangıç yüksekliği

### "En İyi" Çizgi Ne Demek?

Her ev için tahminle gerçek fiyat arasında bir fark (hata) var. **En iyi çizgi, bu hataların karelerinin ortalamasını en küçük yapan çizgidir:**

```
   MSE = ortalama( (tahmin - gerçek)² )
```

Neden kare? (1) Negatif ve pozitif hatalar birbirini götürmesin. (2) Büyük hatalar daha çok cezalandırılsın.

> 🤖 **Pito diyor ki:** Bunu zaten [Dünya 04](../04-matematik/)'te **gradient descent ile sıfırdan** yaptık! Doğrusal regresyon için matematikçiler bir de kısa yol bulmuştur (normal denklem), scikit-learn onu kullanır. Ama sinir ağlarında kısa yol yok, orada hep dağdan ineceğiz.

---

## 🛠️ scikit-learn ile 5 Adım

**scikit-learn** (sklearn), klasik ML'nin İsviçre çakısı. Her model **aynı 3 komutla** çalışır: `fit`, `predict`, `score`.

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 1) Veriyi hazırla: X = özellikler (tablo), y = hedef (sütun)
X = df[["metrekare", "oda", "bina_yasi"]]
y = df["fiyat"]

# 2) Eğitim ve test olarak ayır (sınav soruları gizli kalsın!)
X_egitim, X_test, y_egitim, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3) Modeli oluştur ve eğit
model = LinearRegression()
model.fit(X_egitim, y_egitim)              # 🏋️ Hüseyin Bey 30 yılda ne öğrendiyse, 0.01 saniyede

# 4) Tahmin et
tahminler = model.predict(X_test)

# 5) Değerlendir
print(model.score(X_test, y_test))         # R² skoru
```

> 🪤 **Pito'nun Tuzağı:** `X` **her zaman 2 boyutludur** (satırlar × özellikler), tek özellik olsa bile:
> ```python
> model.fit(df["metrekare"], y)       # ❌ ValueError: Expected 2D array
> model.fit(df[["metrekare"]], y)     # ✅ çift köşeli parantez → DataFrame
> ```

### 🔍 Model Ne Öğrendi?

```python
model.coef_         # [62000, 350000, -45000]  → her özelliğin katsayısı
model.intercept_    # sabit (b)
```

Okunuşu: *"Diğer her şey aynıyken, 1 m² fazlası fiyatı **62.000 TL** artırıyor. Bina 1 yaş eskidikçe **45.000 TL** düşüyor."*

Bu **yorumlanabilirlik** doğrusal regresyonun süper gücüdür. Derin öğrenme modellerinde bunu bu kadar kolay göremezsin.

---

## 📐 Ne Kadar İyi? Regresyon Metrikleri

| Metrik | Anlamı | Hüseyin Bey'in dilinde |
|---|---|---|
| **MAE** (Ortalama Mutlak Hata) | Ortalama kaç TL yanılıyoruz? | "Ortalama **±450 bin** sapıyorum" ⭐ en anlaşılır |
| **RMSE** (Kök Ortalama Kare Hata) | MAE gibi ama büyük hataları daha çok cezalandırır | "Arada bir büyük gafım oluyor mu?" |
| **R²** (Belirleme katsayısı) | Fiyat farklarının yüzde kaçını açıklayabiliyoruz? (0-1) | "Fiyatı belirleyen şeylerin **%87'sini** biliyorum" |

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mean_absolute_error(y_test, tahminler)
mean_squared_error(y_test, tahminler) ** 0.5     # RMSE
r2_score(y_test, tahminler)
```

> 🤖 **Pito diyor ki:** R² = 0 ise modelin "her eve ortalama fiyatı söylemekten" daha iyi değildir. R² = 1 ise mükemmeldir (ve şüphelenmelisin! 🕵️). Gerçek hayattaki ev fiyatları için 0.7-0.9 arası çok iyidir.

---

## 🏷️ Sayı Olmayan Özellikler: One-Hot Encoding

"İlçe" bir metin. Modele `Kadıköy = 1, Beşiktaş = 2, Esenyurt = 3` diye verirsen model "Esenyurt, Kadıköy'ün 3 katıdır" gibi saçma bir şey düşünür.

Çözüm: Her ilçe için ayrı bir **evet/hayır** sütunu:

```
   ilçe         →    ilce_Kadıköy  ilce_Beşiktaş  ilce_Esenyurt
   Kadıköy                 1             0              0
   Esenyurt                0             0              1
```

```python
X = pd.get_dummies(df, columns=["ilce"], drop_first=True)
```

---

## ⚖️ Ölçekleme (Scaling)

Metrekare 50-200 arası, oda sayısı 1-5 arası, metroya uzaklık 100-5000 metre... Farklı ölçekler bazı modellerin (ve gradient descent'in) kafasını karıştırır. Hepsini benzer aralığa getiririz:

```python
from sklearn.preprocessing import StandardScaler
olcekleyici = StandardScaler()
X_egitim_olcekli = olcekleyici.fit_transform(X_egitim)    # Ortalamayı ve sapmayı EĞİTİMDEN öğren
X_test_olcekli = olcekleyici.transform(X_test)             # Testi aynı ölçüyle dönüştür
```

> 🪤 **Pito'nun Tuzağı (çok önemli!):** Ölçekleyiciyi **test verisiyle eğitme** (`fit` etme). Test verisi "gelecekten gelen, hiç görmediğin" veridir. Ortalamasını bile bilemezsin! Bunu yaparsan modelin olduğundan iyi görünür. Bu hatanın adı **data leakage** (veri sızıntısı) ve profesyonellerin bile düştüğü bir tuzak. ([Dünya 09](../09-model-degerlendirme/)'da `Pipeline` ile bundan kesin olarak kurtulacağız.)

---

## 〰️ Düz Çizgi Yetmezse: Polinom Regresyon

Bazı ilişkiler düz değil. Mesela bina yaşı: yeni binalar pahalı, 20-40 yıllıklar ucuz, ama **100 yıllık tarihi binalar** yine pahalı! Bu bir eğri.

```python
from sklearn.preprocessing import PolynomialFeatures
poli = PolynomialFeatures(degree=2)       # x → [1, x, x²]
```

Model hâlâ "doğrusal" ama artık eğri çizebiliyor (çünkü `x²` diye yeni bir özellik ekledik).

### 🔒 Ridge ve Lasso: Modeli Frenlemek

Çok fazla özellik ve küçük veri olunca model **aşırı uyar** (overfitting, [Dünya 09](../09-model-degerlendirme/)'da). Katsayıları küçük tutmaya zorlayarak frenleriz:

```python
from sklearn.linear_model import Ridge, Lasso
Ridge(alpha=1.0)     # Katsayıları küçültür
Lasso(alpha=0.1)     # Önemsizleri tam SIFIR yapar → özellik seçimi yapar!
```

---

## 🔬 Artık (Residual) Grafiği: Model Nerede Yanılıyor?

```python
artiklar = y_test - tahminler
plt.scatter(tahminler, artiklar)
plt.axhline(0)
```

İyi bir modelde noktalar 0 çizgisinin etrafında **rastgele** dağılır. Bir **desen** görüyorsan (mesela pahalı evlerde hep eksik tahmin), model bir şeyi kaçırıyor demektir.

---

## 🎒 Çantana Koy

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, r2_score

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_tr, y_tr)
model.predict(X_te);  model.coef_;  model.intercept_
MAE (anlaşılır)  RMSE (büyük hatalara duyarlı)  R² (0..1, açıklanan oran)

pd.get_dummies(df, columns=["kategori"], drop_first=True)   # metin → sayı
scaler.fit_transform(X_tr);  scaler.transform(X_te)         # testle FIT ETME!
X her zaman 2D: df[["s"]]
```

## 🏋️ Sıra Sende

1. ⭐ Kendi uydurduğun 10 evlik bir veriyle (`m²`, `fiyat`) LinearRegression eğit. 100 m²'lik bir evin fiyatını tahmin et.
2. ⭐ `model.coef_` değerlerini yorumla: hangi özellik fiyatı en çok artırıyor, hangisi düşürüyor?
3. ⭐⭐ Projede `bina_yasi`'nı polinom (derece 2) yapınca R² değişiyor mu?
4. ⭐⭐ Ridge'in `alpha` değerini 0.01, 1, 100, 10000 yap. Katsayılara ne oluyor?
5. ⭐⭐⭐ scikit-learn'ün `load_diabetes()` veri setini kullan (internet gerektirmez). Hastalık ilerlemesini tahmin eden bir model kur, MAE ve R² raporla, en önemli 3 özelliği bul.

## 🛠️ Dünyanın Projesi: İstanbul Ev Fiyatı Tahmincisi 🏙️

[`proje_ev_fiyati.py`](proje_ev_fiyati.py): 3000 evlik gerçekçi bir İstanbul ilan verisi üretiyoruz (ilçe, m², oda, bina yaşı, kat, metroya mesafe, deniz manzarası, site içi mi...). Sonra:
1. Sadece m² ile basit model → R² kaç?
2. Bütün özelliklerle model → ne kadar iyileşti?
3. Katsayılarla **"Hüseyin Bey'in kafasındaki hesabı"** çıkarıyoruz
4. Artık grafiğiyle modelin nerede yanıldığını buluyoruz
5. Pito'nun hayalindeki evin fiyatını tahmin ediyoruz 🏡

```bash
python proje_ev_fiyati.py
# → ciktilar/ev_fiyati.png
```

---

**➡️ Sonraki Dünya:** [🚪 Kapıdaki Görevli](../06-siniflandirma/). Sayı değil, karar tahmin etmeyi öğreniyoruz.
