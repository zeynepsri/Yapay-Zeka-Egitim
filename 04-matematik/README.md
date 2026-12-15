# ⛰️ Dünya 04: Sisli Dağdan İniş
### Yapay Zekâ İçin Yeterli Matematik: Vektör, Matris, Türev, Gradient Descent

> 🧠 **Akılda Kalsın:** Sisli bir dağdasın, hiçbir şey göremiyorsun. Vadiye inmek için **ayağınla eğimi yokla, en dik inen yöne küçük bir adım at, tekrarla.** Bütün derin öğrenme bu tek fikirle çalışır: **gradient descent.**

---

## 🎬 Sahne

Pito, Uludağ'da yürüyüş yaparken sis bastırdı. Telefonu çekmiyor, harita yok. Göz gözü görmüyor.

> 🤖 **Pito:** 😰 Aşağıdaki köye nasıl ineceğim? Yolu göremiyorum!
>
> 🧓 **Yaşlı çoban Ahmet Dede** *(sisin içinden)*: Evlat, gözün görmüyorsa ayağın görür. Ayağını sağa sola koy, **hangi taraf daha çok aşağı iniyorsa** o yöne bir adım at. Sonra tekrar yokla. Çok büyük adım atma, uçurumdan düşersin. Çok küçük adım atarsan da sabaha kadar inemezsin.

Pito bir saat sonra köydeydi. Ve yapay zekânın en önemli algoritmasını öğrenmişti.

> 🤖 **Pito diyor ki:** Matematikten korkuyorsan rahat ol. Bu dünyada **ispat yok**, formül ezberi yok. Sadece her kavramın **ne işe yaradığını** ve **koddaki karşılığını** göreceğiz. Bir mühendis olarak sezgiye ihtiyacın var, matematikçi olmana gerek yok.

---

## ➡️ Bölüm 1: Vektör, Bir Şeyi Sayılarla Anlatmak

**Vektör = sayılardan oluşan bir liste.** Ama aslında her şeyi temsil edebilir:

```python
ev = np.array([120, 3, 15, 2])         # [m², oda, bina yaşı, kat]
renk = np.array([255, 128, 0])         # [R, G, B] turuncu
kullanici = np.array([5, 0, 3, 4])     # [aksiyon, romantik, komedi, bilimkurgu] film puanları
```

Yapay zekâda **her şey** vektöre dönüştürülür: evler, fotoğraflar, kelimeler, müşteriler. Çünkü bilgisayar sadece sayılarla çalışabilir.

### 📏 İki Vektör Ne Kadar Benzer? Nokta Çarpımı (Dot Product)

Pito ve iki arkadaşının film zevkleri:

```python
#                 aksiyon  romantik  komedi  bilimkurgu
pito  = np.array([   5,       0,       3,       4   ])
ayse  = np.array([   4,       1,       2,       5   ])
mert  = np.array([   0,       5,       4,       0   ])

pito @ ayse     # 5*4 + 0*1 + 3*2 + 4*5 = 46   → benzer zevk! 🤝
pito @ mert     # 5*0 + 0*5 + 3*4 + 4*0 = 12   → farklı zevk 🤷
```

**Nokta çarpımı:** karşılıklı elemanları çarp, topla. Aynı yönde büyük değerler varsa sonuç büyük çıkar → **benzerlik.**

### 🧭 Kosinüs Benzerliği

Nokta çarpımı vektörlerin **uzunluğundan** etkilenir (her filme 5 veren biri herkese benzer çıkar). Sadece **yönü** karşılaştırmak için uzunluklara böleriz:

```python
def kosinus(a, b):
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

kosinus(pito, ayse)   # 0.96  → çok benzer (1'e yakın)
kosinus(pito, mert)   # 0.27  → pek benzemiyor
```

```
     ↗ ayşe
    ↗  pito         Aynı yöne bakıyorlar → kosinüs ≈ 1
                    ↑ mert
                    │       90° açı → kosinüs ≈ 0
```

> 🤖 **Pito diyor ki:** Bunu **çok** göreceksin. Netflix'in film önerisi, Google'ın arama sonuçları, sohbet botlarının kelimeleri anlaması... Hepsinin temelinde "iki vektör ne kadar benzer?" sorusu var. ([Dünya 15](../15-nlp-ve-rnn/)'te kelimeleri vektöre çevireceğiz!)

---

## 🔲 Bölüm 2: Matris, Toplu Dönüşüm Makinesi

**Matris = vektörlerin yığını** (bir tablo). Ama asıl önemli olan **ne yaptığı:** bir matris, vektörleri **dönüştüren bir makinedir.**

Bir kafede 3 içeceğin malzeme tarifi:

```python
#                     süt  kahve  çikolata (birim)
tarifler = np.array([[ 1,    1,     0   ],     # latte
                     [ 1,    0,     1   ],     # sıcak çikolata
                     [ 1,    1,     1   ]])    # mocha

siparis = np.array([10, 4, 6])     # 10 latte, 4 sıcak çikolata, 6 mocha

siparis @ tarifler    # [20, 16, 10] → 20 birim süt, 16 kahve, 10 çikolata lazım!
```

Tek bir `@` ile bütün hesap yapıldı. **Sinir ağlarında her katman tam olarak budur:** girdi vektörü × ağırlık matrisi = çıktı vektörü.

```
  girdi (3)        ağırlıklar (3×4)          çıktı (4)
  [x1 x2 x3]   @   [ w w w w ]          =    [y1 y2 y3 y4]
                   [ w w w w ]
                   [ w w w w ]
```

> 🪤 **Pito'nun Tuzağı:** Matris çarpımında boyutlar uymalı: `(a, b) @ (b, c) → (a, c)`. İçteki iki sayı **aynı** olmalı. `(3, 4) @ (3, 4)` çalışmaz, `(3, 4) @ (4, 2)` çalışır. Hata alırsan `.shape` yazdır!

---

## 📐 Bölüm 3: Türev, Eğimi Ölçmek

Ahmet Dede'nin "ayağınla yokla" dediği şeyin matematikteki adı **türev.**

**Türev = bir noktadaki eğim.** "Burada biraz sağa gidersem, yükseklik ne kadar değişir?"

```
  yükseklik
     │  ╲                     ╱
     │   ╲  ← eğim negatif   ╱  ← eğim pozitif
     │    ╲   (sağa git,    ╱      (sola git,
     │     ╲   iniyorsun)  ╱        iniyorsun)
     │      ╲___________╱
     │            ↑
     │       eğim = 0 (vadi! 🏡)
     └──────────────────────────── konum
```

Bilgisayarda türevi şöyle yaklaşık hesaplarız:

```python
def f(x):
    return (x - 3) ** 2        # Vadisi x=3'te olan bir dağ

def egim(f, x, h=1e-5):
    return (f(x + h) - f(x)) / h       # "Çok az sağa git, ne kadar değişti?"

egim(f, 0)    # -6  → negatif: sağa git
egim(f, 5)    # +4  → pozitif: sola git
egim(f, 3)    # ~0  → vadidesin! 🎉
```

Bazı türevleri bilmek işe yarar ama ezberlemen şart değil. PyTorch bunları [Dünya 11](../11-pytorch/)'de **otomatik** hesaplayacak:

| Fonksiyon | Türevi |
|---|---|
| `x²` | `2x` |
| `ax + b` | `a` |
| `(x - 3)²` | `2(x - 3)` |

### 🧭 Gradient: Çok Boyutlu Eğim

Gerçek dağ 2 boyutludur (kuzey-güney, doğu-batı). Her yön için ayrı eğim hesaplanır. Bu eğimlerin vektörüne **gradient** denir. Gradient **en dik yokuş yukarı** yönü gösterir. Biz aşağı ineceğimiz için **tersine** gideriz.

---

## ⬇️ Bölüm 4: Gradient Descent, Dağdan İniş Algoritması

```python
x = 0.0                         # Başlangıç: dağda rastgele bir yer
ogrenme_orani = 0.1             # Adım büyüklüğü (learning rate)

for adim in range(50):
    gradient = 2 * (x - 3)                      # Ayağınla eğimi yokla
    x = x - ogrenme_orani * gradient            # Ters yöne küçük bir adım at

print(x)    # 2.9999... → vadiyi bulduk! 🏡
```

Bu **5 satır**, derin öğrenmenin kalbi. GPT gibi milyarlarca parametreli modeller de tam olarak bunu yapıyor, sadece **x** tek bir sayı değil, milyarlarca sayı.

### 🦶 Adım Büyüklüğü (Learning Rate) Çok Önemli

Ahmet Dede'nin uyarısı:

```
  Çok küçük (0.001):   . . . . . . . . . . . . . . . 🐌 sabaha kadar inemezsin
  İyi (0.1):           .   .   .  . .🏡              ✅
  Çok büyük (1.1):     ↗    ↙       ↗         ↙      🤸 vadinin üstünden zıplar, dağa tırmanır!
```

> 🪤 **Pito'nun Tuzağı:** Eğitim sırasında hata (loss) **artıyor** ya da `nan` oluyorsa, ilk şüphelin çok büyük learning rate'tir. Küçült ve tekrar dene. ([Dünya 12](../12-egitim-sanati/)'de çok detaylı göreceğiz.)

### 🤔 Peki Bu Dağ Ne? Makine Öğrenmesiyle Bağlantısı

İşte büyük resim:

- 🏔️ **Dağın yüksekliği** = modelin **hatası** (loss). Ne kadar yanlış tahmin ediyor?
- 📍 **Konumun** = modelin **parametreleri** (ağırlıklar).
- 🏡 **Vadi** = hatanın en az olduğu parametreler = **iyi eğitilmiş model.**

"Modeli eğitmek" = **hata dağından gradient descent ile inmek.** Bu dünyanın projesinde bunu ilk kez gerçek bir veri üzerinde yapacağız!

---

## 🎲 Bölüm 5: Olasılık ve İstatistik (Hızlı Tur)

| Kavram | Anlamı | Kod |
|---|---|---|
| **Ortalama** (mean) | Değerlerin dengelendiği nokta | `x.mean()` |
| **Medyan** | Sıralayınca tam ortadaki değer (aykırı değerlerden etkilenmez) | `np.median(x)` |
| **Standart sapma** | Değerler ortalamadan ne kadar uzağa dağılıyor | `x.std()` |
| **Olasılık** | 0 (imkânsız) ile 1 (kesin) arası bir sayı | `p = 0.7` |
| **Normal dağılım** | Çan eğrisi. Boy, kilo, ölçüm hataları... | `rng.normal(ort, sapma, n)` |
| **Korelasyon** | İki şey birlikte artıp azalıyor mu? (-1 ile +1 arası) | `np.corrcoef(a, b)` |

> 🤖 **Pito diyor ki:** Bir ML modelinin "%87 kedi" demesi, bir **olasılık** söylemesidir. Modeller asla "kesin" konuşmaz, **ne kadar emin olduklarını** söylerler. Bu çok önemli bir fikir: [Dünya 06](../06-siniflandirma/)'da sınıflandırmanın tamamen buna dayandığını göreceksin.

---

## 🎒 Çantana Koy

```python
a @ b                                   # nokta çarpımı: benzerlik
a @ b / (norm(a) * norm(b))             # kosinüs benzerliği: -1..1
(a, b) @ (b, c) → (a, c)                # matris çarpımı: dönüşüm
türev = eğim = (f(x+h) - f(x)) / h
gradient = her yönün eğimi = en dik YUKARI yön

# 🏔️ GRADIENT DESCENT
for adim in range(n):
    g = gradient(parametre)
    parametre -= ogrenme_orani * g      # ters yöne, küçük adım

Loss = dağın yüksekliği   Parametre = konum   Eğitim = vadiye inmek
lr çok küçük 🐌   lr çok büyük 🤸   lr doğru 🏡
```

## 🏋️ Sıra Sende

1. ⭐ 3 arkadaşının 4 müzik türüne verdiği puanlardan vektörler oluştur. Hangi ikisinin zevki en benzer? (kosinüs benzerliği)
2. ⭐ `f(x) = x² - 4x + 7` fonksiyonunun en küçük değerini gradient descent ile bul. (Türevi: `2x - 4`) Cevap x=2 olmalı.
3. ⭐⭐ Aynı fonksiyonda learning rate'i 0.01, 0.1, 0.5, 0.9, 1.01 yap. Her biri için 30 adımlık yolu çiz. Ne gözlemledin?
4. ⭐⭐ İki boyutlu dağ: `f(x, y) = (x - 2)² + 3(y + 1)²`. Gradient: `[2(x - 2), 6(y + 1)]`. (0, 0)'dan başlayıp vadiyi bul.
5. ⭐⭐⭐ Türevi formülle değil, `egim(f, x)` fonksiyonuyla (sayısal türev) hesaplayarak gradient descent yap. Formülle bulduğun sonuçla karşılaştır.

## 🛠️ Dünyanın Projesi: Sıfırdan Gradient Descent ile Çizgi Uydurma 📉

[`proje_gradient_descent.py`](proje_gradient_descent.py): Kafede sıcaklık arttıkça soğuk içecek satışları artıyor. Noktalardan geçen **en iyi çizgiyi** (`satış = w × sıcaklık + b`), hiçbir ML kütüphanesi kullanmadan, **sadece gradient descent** ile buluyoruz. Pito'nun hata dağından inişini **adım adım** çiziyoruz: çizginin her adımda nasıl düzeldiğini, hata dağının 3B haritasını ve farklı learning rate'lerin akıbetini görüyorsun.

> 🤖 **Pito diyor ki:** Bu proje aslında [Dünya 05](../05-regresyon/)'teki **doğrusal regresyonun** ta kendisi. Bir sonraki dünyada aynı şeyi scikit-learn ile tek satırda yapacağız. Ama artık o tek satırın arkasında ne olduğunu biliyor olacaksın. 😎

```bash
python proje_gradient_descent.py
# → ciktilar/gradient_descent.png
```

---

**➡️ Sonraki Dünya:** [🏠 Emlakçı Hüseyin Bey](../05-regresyon/). Bölge 2'ye, yani gerçek makine öğrenmesine hoş geldin! 🟡
