# 🌳 Dünya 07: 20 Soru Oyunu
### Karar Ağaçları, Random Forest ve Gradient Boosting

> 🧠 **Akılda Kalsın:** Karar ağacı = **20 soru oyunu.** Her soruda ihtimalleri ikiye bölersin. Ama tek bir oyuncu yanılabilir; **yüz oyuncudan oluşan bir jüri** (Random Forest) çok daha az yanılır.

---

## 🎬 Sahne

Pito, arkadaşlarıyla yılbaşı gecesi "20 Soru" oynuyor. Sıra Ece'de, aklında bir şey tutuyor.

> 🤖 **Pito:** Canlı mı?
> 👧 **Ece:** Evet.
> 🤖 **Pito:** Uçabiliyor mu?
> 👧 **Ece:** Hayır.
> 🤖 **Pito:** Evde beslenir mi?
> 👧 **Ece:** Evet.
> 🤖 **Pito:** Miyavlar mı?
> 👧 **Ece:** Evet!
> 🤖 **Pito:** KEDİ! 🐱
>
> 👧 **Ece:** Vay, 4 soruda! Nasıl bu kadar iyi sorular seçtin?
>
> 🤖 **Pito:** Her seferinde **ihtimalleri en çok azaltan** soruyu sordum. "Adı K ile mi başlıyor?" diye sorsaydım ihtimallerin çoğu kalırdı. "Canlı mı?" ise dünyayı ikiye böler.

Karar ağacı tam olarak budur: veriyi **en iyi bölen soruları** sırayla sorarak karara varan bir model.

---

## 🌳 Karar Ağacı

```
                    [ Son 30 günde kaç gün giriş yaptı? ]
                         ≤ 5                 > 5
                    ┌─────┘                     └──────┐
       [ Fiyat şikâyeti var mı? ]             [ Abonelik kaç aylık? ]
          evet         hayır                    ≤ 3           > 3
        ┌──┘             └──┐               ┌───┘             └───┐
   🔴 İPTAL EDER    🟡 %40 iptal       🟡 %25 iptal         🟢 KALIR
      (%85)                                                   (%95)
```

- Her **düğüm** bir soru sorar (bir özelliğe ve bir eşiğe bakar).
- Her **yaprak** bir cevap verir.
- Yeni bir müşteri geldiğinde **yukarıdan aşağı** soruları cevaplayarak bir yaprağa varır.

### Ağaç Hangi Soruyu Seçer?

Her olası soruyu dener (her özellik, her eşik) ve sonucunda grupları **en "saf"** hale getireni seçer. Saf grup = içinde hep aynı sınıf olan grup. Saflığı ölçmenin adı **Gini** ya da **entropi.** İsimlerini bilmen yeter, sklearn hesaplar.

```python
from sklearn.tree import DecisionTreeClassifier, plot_tree

agac = DecisionTreeClassifier(max_depth=3)     # En fazla 3 soru derinliği
agac.fit(X_egitim, y_egitim)
plot_tree(agac, feature_names=X.columns, filled=True)   # Ağacı çiz!
```

### 🌟 Ağaçların Süper Güçleri

| Avantaj | Neden? |
|---|---|
| 📖 **Okunabilir** | Ağacı çizip bir müdüre gösterebilirsin |
| ⚖️ **Ölçeklemeye gerek yok** | Sadece "büyük mü küçük mü" diye sorduğu için metre ile kilometre fark etmez |
| 〰️ **Doğrusal olmayan ilişkiler** | "Genç VE düşük gelirli VE yeni üye" gibi kombinasyonları kendiliğinden bulur |
| 🏷️ **Hem sınıflandırma hem regresyon** | `DecisionTreeRegressor` da var |

### ⚠️ Büyük Zaafı: Ezberlemek

Derinliği sınırlamazsan ağaç, **her bir müşteri için ayrı bir yaprak** oluşturana kadar soru sorar. Eğitim verisinde %100 başarı, yeni veride felaket. Bu **ezberlemek**tir (overfitting).

```
   max_depth=2  → 🙂 basit, genelleyebilir ama bazı detayları kaçırır
   max_depth=5  → 😊 genelde iyi bir denge
   max_depth=∞  → 🤓 eğitimde %100, testte 😱 (her müşteriyi ayrı ayrı ezberledi)
```

> 🪤 **Pito'nun Tuzağı:** Tek bir ağacı derin bırakıp eğitim skoruna bakarak sevinme. **Her zaman test skoruna bak.** ([Dünya 09](../09-model-degerlendirme/) tamamen bu konuya ayrıldı.)

---

## 🌲🌲🌲 Random Forest: Jürinin Bilgeliği

> 🤖 **Pito:** Tek bir ağaç ezberliyor ve kararsız. Verideki küçük bir değişiklik bütün ağacı değiştiriyor...
>
> 👧 **Ece:** "Kim Milyoner Olmak İster"de **seyirciye sorma** jokeri neden bu kadar işe yarıyor biliyor musun? Tek tek seyirciler yanılabilir ama **çoğunluğun cevabı** genelde doğrudur.

**Random Forest** = yüzlerce ağaç eğit, **oylamayla** karar ver. Ama ağaçların hepsi aynı olursa jüri işe yaramaz (hepsi aynı hatayı yapar). O yüzden her ağaç **farklı** olsun diye:

1. 🎲 Her ağaç verinin **rastgele bir örneklemiyle** eğitilir (bootstrap: bazı satırlar birden fazla, bazıları hiç)
2. 🎲 Her soruda sadece **rastgele birkaç özelliğe** bakabilir

```
   🌳 Ağaç 1: İPTAL     🌳 Ağaç 2: KALIR      🌳 Ağaç 3: İPTAL
   🌳 Ağaç 4: İPTAL     🌳 Ağaç 5: İPTAL  ...  🌳 Ağaç 300: KALIR
                              ↓
                 🗳️ Oylama: %72 İPTAL → İPTAL
```

```python
from sklearn.ensemble import RandomForestClassifier
orman = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
orman.fit(X_egitim, y_egitim)
```

Her ağaç biraz ezberlese bile **farklı yerlerde** ezberledikleri için hatalar birbirini götürür. Sonuç: tek ağaçtan çok daha sağlam bir model, hem de neredeyse hiç ayar yapmadan.

> 🤖 **Pito diyor ki:** Yeni bir tablo verisiyle (Excel gibi) karşılaştığında ilk denemen gereken modellerden biri Random Forest'tır. "Varsayılan ayarlarla bile iyi çalışır" ünü haklıdır.

---

## 🚀 Gradient Boosting: Hatalarından Ders Alan Öğrenci Zinciri

Random Forest'ta ağaçlar **birbirinden bağımsız** ve paralel çalışır. Boosting'de ise **sırayla** çalışırlar:

```
   🌱 Ağaç 1: Kaba bir tahmin yapar. Bazı müşterilerde yanılır.
   🌱 Ağaç 2: SADECE Ağaç 1'in yanıldığı yerlere odaklanır, onu düzeltmeye çalışır.
   🌱 Ağaç 3: Önceki ikisinin HÂLÂ yanıldığı yerlere odaklanır.
   ...
   🌱 Ağaç 300: Kalan küçük hataları törpüler.

   Tahmin = Ağaç1 + Ağaç2 + Ağaç3 + ... (her biri küçük bir düzeltme)
```

Bir sınav hazırlığı gibi: ilk deneme sınavından sonra **sadece yanlış yaptığın konulara** çalışırsın, sonra yine yanlışlarına...

```python
from sklearn.ensemble import HistGradientBoostingClassifier
boost = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05)
```

Kaggle yarışmalarında **tablo verisi** için en çok kazanan modeller gradient boosting ailesidir: **XGBoost**, **LightGBM**, **CatBoost.** (Kurulum: `pip install xgboost lightgbm catboost`)

> 🪤 **Pito'nun Tuzağı:** Boosting, Random Forest'tan daha güçlü ama daha **hassastır.** Çok fazla ağaç + yüksek learning rate = ezberler. `learning_rate` küçük (0.03-0.1), ağaç sayısı orta tut ve doğrulama setinde takip et (`early_stopping`).

---

## 🔍 Hangi Özellik Önemli?

```python
pd.Series(orman.feature_importances_, index=X.columns).sort_values()
```

Bu sana **"model hangi bilgiye en çok güveniyor"** sorusunun cevabını verir. Ama dikkat: ağaçların kendi önem ölçüsü, çok farklı değer alan sütunları (ID gibi) olduğundan önemli gösterebilir. Daha güvenilir yöntem **permutation importance:** "Bu sütunu karıştırırsam model ne kadar kötüleşir?"

```python
from sklearn.inspection import permutation_importance
sonuc = permutation_importance(orman, X_test, y_test, n_repeats=10)
```

---

## 🤔 Hangi Model Ne Zaman?

| Durum | İlk dene |
|---|---|
| Açıklanabilirlik çok önemli (banka kredisi, sağlık) | Lojistik regresyon, sığ karar ağacı |
| Tablo verisi, hızlı ve güçlü bir başlangıç | **Random Forest** |
| Tablo verisi, son damlasına kadar performans | **Gradient Boosting** (LightGBM/XGBoost) |
| Görüntü, ses, metin | Derin öğrenme (Bölge 3) |

---

## 🎒 Çantana Koy

```python
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

DecisionTreeClassifier(max_depth=4)                  # 20 soru; derinliği SINIRLA
RandomForestClassifier(n_estimators=300, n_jobs=-1)  # jüri: paralel, oylama
HistGradientBoostingClassifier(learning_rate=.05)    # hatalarından ders alan zincir
model.feature_importances_                           # hızlı ama yanıltabilir
permutation_importance(model, X_te, y_te)            # daha güvenilir
Ağaçlar ölçekleme istemez. Eğitim skoru ≠ test skoru!
```

## 🏋️ Sıra Sende

1. ⭐ Kendi "20 soru" karar ağacını kâğıda çiz: 8 hayvanı 3 soruda ayırt etmeye çalış.
2. ⭐ Projede `max_depth`'i 1'den 20'ye kadar değiştir, eğitim ve test skorlarını aynı grafikte çiz. Ezberleme hangi derinlikte başlıyor?
3. ⭐⭐ Random Forest'ta `n_estimators`'ı 1, 10, 50, 300 yap. Test skoru nasıl değişiyor? Bir noktadan sonra artış duruyor mu?
4. ⭐⭐ Projeye `musteri_id` diye anlamsız, her satırda farklı bir sayı sütunu ekle. `feature_importances_` onu önemli gösteriyor mu? `permutation_importance` ne diyor?
5. ⭐⭐⭐ `pip install lightgbm` yap ve `LGBMClassifier` ile projedeki boosting modelini karşılaştır.

## 🛠️ Dünyanın Projesi: Pito Müzik Abonelik İptali Tahmini 🎧

[`proje_abonelik_iptali.py`](proje_abonelik_iptali.py): Pito'nun müzik uygulamasında aboneler gitmeye başladı! Kim gidecek? (Buna sektörde **churn** denir.) 5000 aboneyle:
1. Tek karar ağacı (derinlik 3) → ağacı çizip **pazarlama ekibine gösterilecek kuralları** çıkarıyoruz
2. Derinlik arttıkça ezberleme grafiği
3. Random Forest vs Gradient Boosting yarışı
4. Permutation importance: iptalin asıl sebepleri ne?
5. **İş kararı:** En riskli 200 aboneye indirim teklif edersek kaç kişiyi kurtarırız?

```bash
python proje_abonelik_iptali.py
# → ciktilar/abonelik_iptali.png
```

---

**➡️ Sonraki Dünya:** [🧦 Çorap Çekmecesi](../08-denetimsiz-ogrenme/). Etiket yoksa ne yaparız?
