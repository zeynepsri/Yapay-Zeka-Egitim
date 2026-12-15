# 🧑‍🔧 Dünya 00: Çırak ile Usta
### Yapay Zekâ, Makine Öğrenmesi ve Derin Öğrenme Nedir?

> 🧠 **Akılda Kalsın:** Klasik programlamada bilgisayara **kuralları** yazarsın. Makine öğrenmesinde **örnekleri** gösterirsin, kuralı bilgisayar kendisi bulur.

---

## 🎬 Sahne

Pito, Python'dan mezun olduktan sonra Kapalıçarşı'daki eski dostu Halı Ustası Mehmet Bey'i ziyaret ediyor.

> 🤖 **Pito:** Usta, bana bir program yazdır: halıya bakınca el dokuması mı makine mi, söylesin.
>
> 🧔 **Mehmet Usta:** Kolay! Kuralları yaz: *"Arkasında düğüm varsa el dokuması..."*
>
> 🤖 **Pito:** Tamam! `if dugum_var: ...` Başka?
>
> 🧔 **Mehmet Usta:** Desenin kenarı biraz eğriyse... rengin tonu yer yer değişiyorsa... saçağı halının kendisinden çıkıyorsa... ama bazı makineler bunu da taklit ediyor... bir de Uşak halılarında durum farklı...
>
> 🤖 **Pito:** *(3 saat sonra, 400 satır if-else ile)* 😵‍💫
>
> 🧔 **Mehmet Usta:** Evladım, ben bu işi kurallardan öğrenmedim. Çırakken ustam bana **binlerce halı gösterdi**, "bu el, bu makine" dedi. Bir gün kendim bilmeye başladım. Kuralı hâlâ tam anlatamam ama **bilirim.**

İşte makine öğrenmesinin bütün fikri bu.

---

## 🔁 İki Farklı Dünya

```
  KLASİK PROGRAMLAMA (Pito ile Python'da yaptığımız)

     Kurallar  ──┐
                 ├──►  [ Program ]  ──►  Cevaplar
     Veri     ───┘

  MAKİNE ÖĞRENMESİ (Bu repoda yapacağımız)

     Veri      ──┐
                 ├──►  [ Eğitim ]  ──►  Kurallar (= MODEL)
     Cevaplar ───┘
```

Makine öğrenmesinde sen **örnekleri ve doğru cevapları** verirsin (*"bu halı el dokuması, şu makine"*), bilgisayar aradaki **kuralı** kendisi çıkarır. Çıkardığı bu kurala **model** denir. Sonra model, hiç görmediği yeni halılar için tahmin yapar.

> 🤖 **Pito diyor ki:** Kurallarını tam yazabildiğin işler için makine öğrenmesine ihtiyacın yok! KDV hesaplamak için model eğitmezsin. ML, **kuralı yazmanın çok zor ya da imkânsız olduğu** yerlerde parlar: yüz tanımak, sesi yazıya dökmek, spam'i ayırt etmek, fiyat tahmin etmek...

---

## 🪆 Yapay Zekâ, ML ve Derin Öğrenme

Bu kelimeler birbirine karıştırılır. Matruşka bebek gibi iç içedirler:

```
  ┌───────────────────────────────────────────────┐
  │  🤖 YAPAY ZEKÂ                                 │
  │  Akıllı görünen her türlü program             │
  │   ┌───────────────────────────────────────┐   │
  │   │  📈 MAKİNE ÖĞRENMESİ                   │   │
  │   │  Veriden öğrenen programlar            │   │
  │   │   ┌───────────────────────────────┐   │   │
  │   │   │  🧠 DERİN ÖĞRENME               │   │   │
  │   │   │  Çok katmanlı sinir ağlarıyla   │   │   │
  │   │   │  öğrenme (görüntü, ses, dil)    │   │   │
  │   │   └───────────────────────────────┘   │   │
  │   └───────────────────────────────────────┘   │
  └───────────────────────────────────────────────┘
```

---

## 🧭 Makine Öğrenmesinin Üç Ana Türü

| Tür | Çıraklık benzetmesi | Örnek |
|---|---|---|
| 👨‍🏫 **Denetimli** (supervised) | Usta her halının doğru cevabını söyler | Ev fiyatı tahmini, spam tespiti, rakam tanıma |
| 🔍 **Denetimsiz** (unsupervised) | Usta hiçbir şey söylemez, "bunları grupla" der | Müşterileri gruplara ayırmak |
| 🎮 **Pekiştirmeli** (reinforcement) | Doğru yaparsan ödül, yanlış yaparsan ceza | Oyun oynayan yapay zekâ, robot yürütme |

Denetimli öğrenmenin de iki alt türü var:

| Alt tür | Ne tahmin eder? | Örnek |
|---|---|---|
| 📏 **Regresyon** | Bir **sayı** | "Bu ev kaç TL?" → 4.250.000 |
| 🏷️ **Sınıflandırma** | Bir **kategori** | "Bu mail spam mi?" → Evet |

Bu repoda en çok denetimli öğrenme ile çalışacağız. [Dünya 08](../08-denetimsiz-ogrenme/) denetimsiz öğrenmeye ayrıldı.

---

## 📖 Sözlük: Bu Kelimeleri Çok Duyacaksın

| Terim | Çıraklıktaki karşılığı |
|---|---|
| **Veri seti** (dataset) | Ustanın gösterdiği halıların hepsi |
| **Örnek** (sample, satır) | Tek bir halı |
| **Özellik** (feature, X) | Halının ölçülebilir özellikleri: düğüm sayısı, renk tonu, kenar eğriliği... |
| **Etiket** (label, hedef, y) | Doğru cevap: "el" ya da "makine" |
| **Model** | Çırağın kafasında oluşan sezgi |
| **Eğitim** (training) | Çırağın halılara bakıp öğrenmesi |
| **Tahmin** (prediction) | Çırağın yeni bir halıya bakıp karar vermesi |
| **Eğitim / test verisi** | Çalışırken gösterilen halılar / sınavda sorulan **yeni** halılar |

> 🪤 **Pito'nun Tuzağı:** Modeli, eğitimde gördüğü örneklerle sınamak, öğrenciye **sınav sorularını önceden vermek** gibidir. Her zaman bir kısım veriyi **ayır ve modele hiç gösterme.** Gerçek başarı, hiç görmediği verideki başarıdır. ([Dünya 09](../09-model-degerlendirme/)'da bunun derinine ineceğiz.)

---

## 🔄 Bir ML Projesinin Yaşam Döngüsü

```
  1. 🎯 Problemi tanımla       "Neyi tahmin edeceğim? Başarıyı nasıl ölçeceğim?"
  2. 📦 Veri topla             Bu repo boyunca çoğunu kendimiz üreteceğiz
  3. 🧹 Veriyi temizle, keşfet  Gerçek hayatta zamanın %60-80'i buraya gider!
  4. 🏋️ Model eğit
  5. 📏 Değerlendir             Test verisinde ne kadar iyi?
  6. 🔁 İyileştir               Daha iyi özellik, daha iyi model, daha çok veri
  7. 🚀 Yayına al (deploy)      Gerçek kullanıcılar kullanabilsin
  8. 👀 İzle                    Dünya değişir, model eskir
```

---

## 🧰 Araç Kutun

| Araç | Ne işe yarar? | Dünya |
|---|---|---|
| **NumPy** | Hızlı sayı dizileri | 01 |
| **Pandas** | Tablo verisi (Excel'in Python'u) | 02 |
| **Matplotlib** | Grafik | 03 |
| **scikit-learn** | Klasik ML modelleri | 05-09 |
| **PyTorch** | Derin öğrenme | 10-20 |
| **Hugging Face** | Hazır dev modeller | 17 |
| **FastAPI** | Modeli internete açmak | 19-20 |

### 💻 Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

### 📓 Jupyter Notebook: Laboratuvar Masan

ML'de kod genelde **hücre hücre** çalıştırılır. Veriyi yükle, bak, grafiğini çiz, bir şey dene... Bunun için **Jupyter** kullanılır:

```bash
pip install jupyterlab
jupyter lab
```

Bu repodaki `ornekler.py` dosyalarındaki kodları bir notebook'a hücre hücre kopyalayarak çalışmak çok iyi bir öğrenme yöntemi.

### ☁️ Google Colab: Bedava GPU

Bilgisayarın yavaşsa ya da GPU'n yoksa [colab.research.google.com](https://colab.research.google.com) tarayıcıda çalışan, ücretsiz GPU'lu bir Jupyter verir. Bu repodaki her şey Colab'da da çalışır.

---

## 🎒 Çantana Koy

```
Klasik program:  kurallar + veri  → cevap
ML:              veri + cevaplar  → kural (model)

Denetimli:   cevaplar var  → regresyon (sayı) | sınıflandırma (kategori)
Denetimsiz:  cevap yok     → kümeleme, boyut indirgeme
X = özellikler (girdi)       y = etiket (doğru cevap)
Eğitim verisi ≠ test verisi  (sınav soruları önceden verilmez!)
```

## 🏋️ Sıra Sende

1. ⭐ Hayatından 3 tane "kuralı yazılabilir" ve 3 tane "kuralı yazılamaz ama örnekle öğrenilebilir" problem bul.
2. ⭐ Şu problemler regresyon mu, sınıflandırma mı? (a) Yarın kaç derece olacak? (b) Bu fotoğrafta kedi mi köpek mi var? (c) Bu müşteri aboneliğini iptal edecek mi? (d) Bu araba kaç km daha gider?
3. ⭐⭐ Bir spam filtresi için hangi **özellikleri** (feature) kullanırdın? En az 5 tane yaz.
4. ⭐⭐ Jupyter Lab'i kur, bu klasördeki `ornekler.py`'nin kodunu bir notebook'ta hücre hücre çalıştır.

## 🛠️ Dünyanın Projesi: Pito'nun İlk Çırağı

[`proje_ilk_cirak.py`](proje_ilk_cirak.py): Pito bir **kahveci** açtı. Bir müşteri sıcaklığa ve saate bakarak sıcak mı soğuk mu içecek ister? Önce Pito **kuralları elle** yazıyor, sonra bir "çırak" (karar ağacı modeli) **geçmiş siparişlere bakarak** kendi kuralını öğreniyor. Kim daha iyi tahmin edecek? 🥊

```bash
python ornekler.py
python proje_ilk_cirak.py
```

---

**➡️ Sonraki Dünya:** [🥚 Yumurta Kolisi](../01-numpy/). Yapay zekânın asıl dili: sayı dizileri.
