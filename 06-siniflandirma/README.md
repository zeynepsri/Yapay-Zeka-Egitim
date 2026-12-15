# 🚪 Dünya 06: Kapıdaki Görevli
### Sınıflandırma: Lojistik Regresyon ve Doğru Metrikler

> 🧠 **Akılda Kalsın:** Sınıflandırma = **"içeri girsin mi, girmesin mi?"** kararı. Model önce bir **olasılık** hesaplar (%83 şüpheli), sonra bir **eşiğe** göre karar verir. Eşiği nereye koyacağın, hangi hatanın daha pahalı olduğuna bağlıdır.

---

## 🎬 Sahne

Pito, büyük bir teknoloji konferansında kapı güvenliğinde gönüllü. Elinde kayıtlı katılımcıların listesi yok, sadece insanlara bakıp karar vermesi gerekiyor.

> 🤖 **Pito:** Yaka kartı var, takım elbise giymiş, laptop çantası... içeri! ✅ Kartı yok, şapkasını gözüne indirmiş, ders saatinde bir lise üniforması... hmm. 🤔
>
> 💂 **Güvenlik şefi Yavuz Bey:** Pito, kimse %100 belli olmaz. Sen her gelen için bir **şüphe puanı** ver. Sonra bir **çizgi** çek: o çizginin üstündekileri durdur.
>
> 🤖 **Pito:** Çizgiyi nereye çekeyim?
>
> 💂 **Yavuz Bey:** Duruma göre! Bir konserde birkaç kaçak girse dünya yıkılmaz, ama herkesi durdurursan kuyruk sokağa taşar. Bir **havalimanında** ise bir tane bile kaçırırsan felaket olur. Orada çizgiyi aşağı çekeriz, gerekirse masum birini de aratırız.

Bu dünyanın iki dersi tam olarak bu: **olasılık** ve **eşik.**

---

## 📈 Regresyondan Sınıflandırmaya: Sigmoid

[Dünya 05](../05-regresyon/)'te `w × x + b` bize bir **sayı** veriyordu: -∞ ile +∞ arası herhangi bir şey. Ama biz **0 ile 1 arası bir olasılık** istiyoruz.

Çözüm: Bu sayıyı **sigmoid** fonksiyonundan geçirmek:

```
   σ(z) = 1 / (1 + e^(-z))

   olasılık
     1 │                 ___________
       │              _/
   0.5 │ - - - - - - -/- - - - - - -   ← z = 0'da tam %50
       │           _/
     0 │__________/
       └──────────────────────────── z = w·x + b
        çok negatif  0  çok pozitif
```

- `z` çok büyükse → olasılık ~1 ("kesin şüpheli")
- `z` çok küçükse → olasılık ~0 ("kesin masum")
- `z = 0` → %50 ("emin değilim")

Bu modelin adı **lojistik regresyon.** İsminde "regresyon" geçse de bir **sınıflandırma** modelidir. (Tarihî bir isim karmaşası, kusura bakma 🙂)

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_egitim, y_egitim)              # y: 0 veya 1

model.predict_proba(X_test)[:, 1]          # Her örnek için "1 olma" olasılığı ⭐
model.predict(X_test)                       # Eşik 0.5 ile verilmiş kararlar (0/1)
```

---

## 🎚️ Eşik: Çizgiyi Nereye Çekeceksin?

`predict()` varsayılan olarak **0.5** eşiğini kullanır. Ama sen değiştirebilirsin:

```python
olasiliklar = model.predict_proba(X_test)[:, 1]
kararlar = (olasiliklar > 0.3).astype(int)       # Daha sıkı güvenlik: %30 şüphe bile yeter
```

---

## 🧮 Doğruluk (Accuracy) Yetmez!

> 🤖 **Pito:** Modelim %99 doğru! 🎉
>
> 💂 **Yavuz Bey:** Gelenlerin kaçı gerçekten tehlikeliydi?
>
> 🤖 **Pito:** 1000 kişiden 10'u.
>
> 💂 **Yavuz Bey:** Yani herkesi içeri alsan da %99 doğru olurdun, değil mi? Peki o 10 kişinin kaçını yakaladın?
>
> 🤖 **Pito:** ...hiçbirini. 😶

Buna **dengesiz veri** (imbalanced data) denir ve gerçek hayatta çok sık görülür: dolandırıcılık, hastalık teşhisi, spam... Accuracy burada **yalan söyler.**

### 🔲 Karmaşıklık Matrisi (Confusion Matrix)

Bütün kararları 4 kutuya ayırırız:

```
                         GERÇEKTE
                    Tehlikeli     Masum
              ┌──────────────┬──────────────┐
   MODEL  Dur │ ✅ Doğru      │ 😤 Yanlış     │
   DEDİ Ki    │    Pozitif   │    Pozitif   │
              │    (TP)      │    (FP)      │
              │ "Yakaladık!" │ "Masumu      │
              │              │  aradık"     │
              ├──────────────┼──────────────┤
         Geç  │ 😱 Yanlış     │ ✅ Doğru      │
              │    Negatif   │    Negatif   │
              │    (FN)      │    (TN)      │
              │ "Kaçırdık!"  │ "Masum geçti"│
              └──────────────┴──────────────┘
```

### 🎯 Kesinlik (Precision) ve Duyarlılık (Recall)

| Metrik | Soru | Formül |
|---|---|---|
| **Precision** (kesinlik) | "Durdurduklarımın yüzde kaçı gerçekten tehlikeliydi?" | TP / (TP + FP) |
| **Recall** (duyarlılık) | "Tehlikelilerin yüzde kaçını yakaladım?" | TP / (TP + FN) |
| **F1** | İkisinin dengeli ortalaması | 2·P·R / (P + R) |

Ve bunlar **birbiriyle savaşır:**

```
   Eşiği düşür (herkesi durdur)  →  Recall ↑ (kimseyi kaçırmazsın)   Precision ↓ (çok masum aranır)
   Eşiği yükselt (az durdur)     →  Precision ↑ (durdurduğun kesin)   Recall ↓ (çok kaçırırsın)
```

**Hangisi önemli?** Hangi hatanın daha **pahalı** olduğuna bağlı:

| Durum | Pahalı hata | Öncelik |
|---|---|---|
| 🏥 Kanser taraması | Hastayı kaçırmak (FN) | **Recall** |
| ✈️ Havalimanı güvenliği | Tehlikeliyi kaçırmak (FN) | **Recall** |
| 📧 Spam filtresi | Önemli maili spam'e atmak (FP) | **Precision** |
| ⚖️ Suçlu tespiti | Masumu suçlu ilan etmek (FP) | **Precision** |

```python
from sklearn.metrics import confusion_matrix, classification_report
print(confusion_matrix(y_test, tahmin))
print(classification_report(y_test, tahmin))     # Hepsini tek seferde ⭐
```

> 🪤 **Pito'nun Tuzağı:** Dengesiz veride sadece accuracy'ye bakıp "harika model!" deme. **Her zaman** confusion matrix'e ve sınıf bazında precision/recall'a bak.

### 📉 ROC Eğrisi ve AUC

Bütün eşikleri tek tek denesen ne olur? Her eşik için "yakaladığım tehlikelilerin oranı" ile "yanlışlıkla durdurduğum masumların oranı"nı çizersen **ROC eğrisi** çıkar. Eğrinin altındaki alan (**AUC**) modelin genel ayırt etme gücüdür:

- AUC = 0.5 → yazı tura atmakla aynı 🪙
- AUC = 1.0 → mükemmel ayırıyor
- Eşikten bağımsızdır, modelleri karşılaştırmak için harika.

```python
from sklearn.metrics import roc_auc_score
roc_auc_score(y_test, olasiliklar)       # Kararları değil OLASILIKLARI ver!
```

---

## 🌈 İkiden Fazla Sınıf

"Kedi mi, köpek mi, kuş mu?" Lojistik regresyon bunu da yapar (arka planda **softmax** kullanır: her sınıfa bir olasılık, toplamı 1):

```python
model.predict_proba(x)    # [[0.7, 0.2, 0.1]] → %70 kedi, %20 köpek, %10 kuş
```

Softmax'ı [Dünya 11](../11-pytorch/)'de sinir ağlarının son katmanında tekrar göreceğiz.

---

## 📝 Metni Sayıya Çevirmek: Kelime Torbası

Spam filtresi yapacağız ama model metin okuyamaz! En basit yol: **kelime torbası** (bag of words). Her mesaj, hangi kelimeden kaç tane içerdiğini gösteren bir vektör olur:

```
   "BEDAVA hediye kazandınız bedava"
                  ↓
   bedava: 2, hediye: 1, kazandınız: 1, toplantı: 0, yarın: 0, ...
```

```python
from sklearn.feature_extraction.text import TfidfVectorizer
vektorlestirici = TfidfVectorizer()
X = vektorlestirici.fit_transform(mesajlar)     # metin → sayı matrisi
```

**TF-IDF**, kelime sayısını bir de "bu kelime ne kadar nadir?" bilgisiyle ağırlıklandırır. "ve", "bir" gibi her mesajda geçen kelimeler önemsizleşir, "bedava", "kazandınız" gibi ayırt edici kelimeler öne çıkar.

> 🤖 **Pito diyor ki:** Kelime torbası kelimelerin **sırasını** bilmez: "köpek adamı ısırdı" ile "adam köpeği ısırdı" aynı görünür. 🐕 Basit ama spam gibi işlerde şaşırtıcı derecede iyi çalışır. Sırayı anlayan modelleri [Dünya 15](../15-nlp-ve-rnn/) ve [16](../16-attention-transformer/)'da göreceğiz.

---

## 🎒 Çantana Koy

```python
from sklearn.linear_model import LogisticRegression
m = LogisticRegression().fit(X_tr, y_tr)
p = m.predict_proba(X_te)[:, 1]            # olasılık
karar = (p > esik).astype(int)             # eşik sen seç

from sklearn.metrics import (confusion_matrix, classification_report,
                             precision_score, recall_score, f1_score, roc_auc_score)
Precision = durdurduklarımın kaçı gerçekten suçlu?   (FP pahalıysa)
Recall    = suçluların kaçını yakaladım?            (FN pahalıysa)
Dengesiz veri → accuracy YALAN söyler
AUC → eşikten bağımsız, OLASILIK ver

from sklearn.feature_extraction.text import TfidfVectorizer   # metin → sayı
```

## 🏋️ Sıra Sende

1. ⭐ `sigmoid(z)`'yi NumPy ile yaz, -10'dan 10'a çiz.
2. ⭐ Kendi confusion matrix'ini elle say: 100 hastadan 10'u hasta. Model 8 hastayı yakaladı ve 5 sağlıklıyı yanlışlıkla hasta dedi. Precision, recall ve accuracy kaç?
3. ⭐⭐ `load_breast_cancer()` veri setiyle (internet gerektirmez) lojistik regresyon eğit. Eşiği 0.1'den 0.9'a değiştir, precision ve recall'u bir grafikte çiz. Kanser taramasında hangi eşiği seçerdin?
4. ⭐⭐ Projede eğitim verisinde spam oranını %5'e düşür. Accuracy, recall ve AUC'ye ne oldu? `class_weight="balanced"` parametresi işe yarıyor mu?
5. ⭐⭐⭐ `load_digits()` ile 10 sınıflı rakam tanıma yap. Confusion matrix'i ısı haritası olarak çiz. Model en çok hangi rakamları karıştırıyor?

## 🛠️ Dünyanın Projesi: Türkçe Spam Filtresi 📧

[`proje_spam_filtresi.py`](proje_spam_filtresi.py): 4000 Türkçe SMS üretiyoruz ("Tebrikler! 5000 TL hediye kazandınız, hemen tıklayın" vs "Akşam yemeğe geliyor musun?"). Sonra:
1. TF-IDF ile metni sayıya çeviriyoruz
2. Lojistik regresyon eğitiyoruz
3. Confusion matrix, precision/recall, ROC eğrisi
4. **Eşik ayarı:** "Hiçbir önemli mesaj spam'e düşmesin" kuralıyla en iyi eşiği buluyoruz
5. Modelin **en spam ve en masum kelimelerini** listeliyoruz
6. Kendi mesajlarını yazıp test ediyorsun! 📱

```bash
python proje_spam_filtresi.py
# → ciktilar/spam_filtresi.png
```

---

**➡️ Sonraki Dünya:** [🌳 20 Soru Oyunu](../07-agaclar-ve-ormanlar/). Bir model değil, bir model **ormanı** kuruyoruz.
