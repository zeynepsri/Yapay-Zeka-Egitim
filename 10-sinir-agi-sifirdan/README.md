# 🏭 Dünya 10: Montaj Hattı
### Sinir Ağlarını Sıfırdan Kurmak: Nöron, İleri Yayılım, Backpropagation

> 🧠 **Akılda Kalsın:** Sinir ağı bir **montaj hattıdır.** Malzeme (veri) hattın başından girer, her istasyonda (katman) biraz işlenir, sonunda ürün (tahmin) çıkar. Ürün hatalıysa kalite kontrol **hatayı hattın sonundan başına doğru** istasyonlara paylaştırır; her istasyon ayarını biraz düzeltir. Bunun adı **backpropagation.**

---

## 🎬 Sahne

Pito, Bursa'daki bir oyuncak fabrikasında montaj hattını geziyor. Hat, ham plastik parçalarını robot oyuncağa çeviriyor.

> 🤖 **Pito:** Her istasyon ne yapıyor?
>
> 👷 **Hat şefi Serkan Bey:** 1. istasyon parçaları birleştirir, 2. istasyon boyar, 3. istasyon kontrol eder. Her işçinin bir **ayar düğmesi** var: ne kadar yapıştırıcı, ne kadar boya...
>
> 🤖 **Pito:** Peki sondaki oyuncak kusurluysa?
>
> 👷 **Serkan Bey:** Kalite kontrol bakar: "Renk çok koyu!" O zaman boyacı düğmesini biraz kısar. Ama belki sorun boyacıda değil, ondan önceki istasyonda, malzeme yanlış birleştirilmiş olabilir. O yüzden **suç geriye doğru paylaştırılır:** "Bu hatada senin payın ne kadardı?" diye her istasyona sorulur, herkes kendi payı kadar düzeltir.
>
> 🤖 **Pito:** Ve bunu binlerce oyuncakta tekrarlarsanız...
>
> 👷 **Serkan Bey:** Hat kusursuz ürün çıkarmayı **öğrenir.**

İşte derin öğrenmenin bütün fikri bu. Bu dünyada bu hattı **sadece NumPy ile, sıfırdan** kuracağız.

---

## ⚙️ Tek Bir İşçi: Nöron

Bir nöron üç şey yapar:

```
   girdiler    ağırlıklar
     x1 ───── w1 ──┐
     x2 ───── w2 ──┼──► Σ (topla) + b ──► 🔀 aktivasyon ──► çıktı
     x3 ───── w3 ──┘
```

1. Her girdiyi kendi **ağırlığıyla** çarpar (ayar düğmeleri: hangi girdi ne kadar önemli?)
2. Hepsini **toplar** ve bir **bias** ekler
3. Sonucu bir **aktivasyon fonksiyonundan** geçirir

```python
z = x @ w + b              # 1 ve 2: nokta çarpımı + bias (Dünya 04!)
cikti = aktivasyon(z)      # 3
```

> 🤖 **Pito diyor ki:** Fark ettin mi? Aktivasyon sigmoid olursa bu tek nöron, [Dünya 06](../06-siniflandirma/)'daki **lojistik regresyonun ta kendisi!** Sinir ağı, aslında birbirine bağlanmış bir sürü lojistik regresyon gibidir.

### 🔀 Aktivasyon Fonksiyonu Neden Şart?

Aktivasyon olmasaydı her katman sadece bir matris çarpımı olurdu. Ve **iki matris çarpımı da yine tek bir matris çarpımıdır.** 100 katman da koysan, model düz bir çizgiden fazlasını çizemezdi!

Aktivasyon, hatta **"kıvrım"** ekler. Kıvrımlar üst üste binince model her şekli çizebilir.

| Aktivasyon | Formül | Şekil | Nerede? |
|---|---|---|---|
| **ReLU** ⭐ | `max(0, z)` | `__/` | Gizli katmanlarda, varsayılan tercih |
| **Sigmoid** | `1 / (1 + e⁻ᶻ)` | `_/‾` (0-1) | İkili sınıflandırma çıktısı |
| **Tanh** | `tanh(z)` | `_/‾` (-1, 1) | Bazen gizli katmanlarda, RNN'lerde |
| **Softmax** | `eᶻⁱ / Σeᶻ` | olasılıklar, toplam 1 | Çok sınıflı çıktı |

**ReLU** = "negatifse 0 yap, pozitifse olduğu gibi bırak." Bu kadar basit bir şeyin bu kadar işe yaraması derin öğrenmenin güzel sürprizlerinden biri. 🙂

---

## 🏭 İstasyonlar: Katmanlar

Nöronları yan yana dizince **katman**, katmanları arka arkaya dizince **ağ** olur:

```
   GİRDİ KATMANI       GİZLİ KATMAN 1      GİZLİ KATMAN 2      ÇIKTI KATMANI
   (2 özellik)         (16 nöron)          (16 nöron)          (3 sınıf)

      x1 ●───────────────● ────────────────● ─────────────────● kedi   %10
          ╲╱╲╱╲╱╲╱╲╱╲╱  ● ╲╱╲╱╲╱╲╱╲╱╲╱╲  ● ╲╱╲╱╲╱╲╱╲╱╲╱╲╱
          ╱╲╱╲╱╲╱╲╱╲╱╲  ● ╱╲╱╲╱╲╱╲╱╲╱╲╱  ● ╱╲╱╲╱╲╱╲╱╲╱╲╱╲  ● köpek  %85
      x2 ●───────────────● ────────────────● ─────────────────● kuş    %5
                         ...                ...
                       W1: (2, 16)        W2: (16, 16)        W3: (16, 3)
```

Her katman = bir matris çarpımı + aktivasyon. **Bütün katmanı tek seferde** hesaplarız (Dünya 01'deki toptan işlem!):

```python
h1 = relu(X @ W1 + b1)          # (n, 2) @ (2, 16)  → (n, 16)
h2 = relu(h1 @ W2 + b2)         # (n, 16) @ (16, 16) → (n, 16)
cikti = softmax(h2 @ W3 + b3)   # (n, 16) @ (16, 3)  → (n, 3) her satır bir olasılık dağılımı
```

Buna **ileri yayılım** (forward pass) denir. Malzeme hattın başından sonuna akar.

> 🤖 **Pito diyor ki:** "Derin" öğrenmedeki **derin**, çok sayıda gizli katman demek. GPT gibi modellerde yüzlerce katman ve milyarlarca ağırlık var. Ama her biri bu dünyada gördüğün şeyin aynısı: matris çarpımı + aktivasyon.

---

## 📉 Kalite Kontrol: Kayıp (Loss) Fonksiyonu

Ürün ne kadar kusurlu? Sınıflandırmada **cross-entropy** kullanılır:

```
   loss = -log(doğru sınıfa verilen olasılık)
```

- Doğru cevaba %90 verdiyse → `-log(0.9)` = **0.10** (küçük ceza) 😊
- Doğru cevaba %10 verdiyse → `-log(0.1)` = **2.30** (büyük ceza) 😬
- Doğru cevaba %1 verdiyse → `-log(0.01)` = **4.60** (çok büyük ceza, kendinden emin bir şekilde yanıldın!) 😱

Cross-entropy, **"emin ama yanlış"** olmayı çok ağır cezalandırır.

---

## ⏪ Suçu Geriye Dağıtmak: Backpropagation

Şimdi asıl soru: Loss yüksek. **Hangi ağırlığı ne yöne, ne kadar** değiştirmeliyim?

Cevap [Dünya 04](../04-matematik/)'ten tanıdık: **gradient.** Her ağırlık için "bu ağırlığı biraz artırırsam loss ne kadar değişir?" Bu eğimleri hesaplayıp **ters yöne** küçük bir adım atarız.

Ama binlerce ağırlık var, hepsi birbirine bağlı! Backpropagation bunun zekice bir yolu: **zincir kuralı.** Hatayı sondan başa doğru, istasyon istasyon geriye taşırız:

```
   İLERİ  →→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→
   X ──[W1]──► h1 ──[W2]──► h2 ──[W3]──► tahmin ──► loss
                                                       │
   GERİ   ←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←┘
   dW1 ◄──── dh1 ◄──── dW2 ◄──── dh2 ◄──── dW3 ◄──── d(tahmin)
   "senin     "senin      "senin              "çıktı ne kadar
    payın"     payın"      payın"              yanlış?"
```

**Zincir kuralı** sezgisi: Bisikletin pedalını 1 tur çevirirsen arka teker 3 tur döner, arka teker 1 tur dönerse bisiklet 2 metre gider. Pedal 1 tur → bisiklet **3 × 2 = 6** metre. Etkiler **çarpılarak** zincirlenir.

Softmax + cross-entropy'nin türevinin çok güzel bir sonucu var:

```python
d_cikti = tahmin_olasiliklari - dogru_cevap_onehot    # "Ne kadar yanıldın?" Bu kadar basit!
```

Gerisi her katmanda tekrarlanan iki satır (`ornekler.py`'de satır satır açıklamalı):

```python
dW = girdi.T @ d_cikti            # Bu katmanın ağırlıklarının suç payı
d_girdi = d_cikti @ W.T           # Suçu bir önceki istasyona aktar
d_girdi[girdi_z <= 0] = 0         # ReLU: kapalı olan nöron suç almaz
```

> 🤖 **Pito diyor ki:** Backpropagation'ı bir kere **elle** yazmak, derin öğrenmeyi anlamanın en iyi yoludur. Sonraki dünyada PyTorch bütün bunları **otomatik** yapacak (`loss.backward()`). Ama arka planda tam olarak bu dünyada yazdığın şey olacak.

### 🔁 Eğitim Döngüsü

```python
for epoch in range(1000):
    tahmin = ileri(X)                      # 1. Malzeme hattan geçsin
    loss = cross_entropy(tahmin, y)        # 2. Kalite kontrol
    gradyanlar = geri(...)                 # 3. Suçu dağıt
    for W, dW in zip(agirliklar, gradyanlar):
        W -= ogrenme_orani * dW            # 4. Her istasyon düğmesini biraz çevirsin
```

### 🧪 Gradient Kontrolü

Backprop'u elle yazınca hata yapmak çok kolay. Kontrol etmenin yolu: türevi [Dünya 04](../04-matematik/)'teki gibi **sayısal olarak** da hesapla (bir ağırlığı minicik değiştir, loss ne kadar değişti?) ve iki sonucu karşılaştır. Aynı çıkmalı! `test_sinir_agi.py` bunu yapıyor.

---

## 🎲 Başlangıç Ayarları Önemli

> 🪤 **Pito'nun Tuzağı:** Bütün ağırlıkları **sıfırla** başlatırsan, bütün nöronlar aynı şeyi hesaplar, aynı gradienti alır, hep aynı kalır. 100 nöronun 1 nörondan farkı kalmaz! Ağırlıklar **küçük rastgele** sayılarla başlatılmalı. ReLU için iyi bir tarif: `rng.normal(0, sqrt(2 / girdi_sayisi))` (He başlatması).

---

## 🎒 Çantana Koy

```
Nöron:   z = x @ w + b  →  aktivasyon(z)
Katman:  H = aktivasyon(X @ W + b)          # toptan
Aktivasyon şart (yoksa 100 katman = 1 katman). Gizlide ReLU, çıktıda softmax/sigmoid.
Loss:    cross-entropy = -log(doğru sınıfa verilen olasılık)

İleri:   X → W1 → h1 → W2 → ... → tahmin → loss
Geri:    d_cikti = olasılık - onehot(y)
         dW = girdi.T @ d;   d_onceki = d @ W.T;   relu'da kapalılar 0
Güncelle: W -= lr * dW
Başlatma: küçük RASTGELE (sıfır değil!)
Gradient check: sayısal türev ≈ backprop türevi
```

## 🏋️ Sıra Sende

1. ⭐ Tek bir nöronla (sigmoid) AND kapısını öğret: `[0,0]→0, [0,1]→0, [1,0]→0, [1,1]→1`.
2. ⭐ Aynı tek nöronla XOR'u (`[0,1]→1, [1,0]→1, diğerleri 0`) öğretmeyi dene. Neden başaramıyor? (İpucu: XOR'u tek bir düz çizgiyle ayırabilir misin?)
3. ⭐⭐ Projedeki ağın gizli katmanındaki nöron sayısını 2, 4, 16, 64 yap. Karar sınırı nasıl değişiyor?
4. ⭐⭐ Aktivasyonu ReLU'dan tanh'a çevir (türevi: `1 - tanh²`). Eğitim hızı değişiyor mu?
5. ⭐⭐⭐ Ağa üçüncü bir gizli katman ekle ve backprop'unu yaz. `test_sinir_agi.py`'deki gradient kontrolünden geçir.

## 🛠️ Dünyanın Projesi: NumPy ile Sinir Ağı 🌀

- [`sinir_agi.py`](sinir_agi.py): **Sadece NumPy** ile yazılmış, istediğin kadar katmanlı bir sinir ağı sınıfı (ileri, geri, eğitim)
- [`proje_spiral.py`](proje_spiral.py): Üç kollu bir **spiral** veriyi (doğrusal modellerin asla ayıramayacağı bir şekil) ayırıyoruz. Lojistik regresyonun başarısızlığını, sinir ağının başarısını ve **karar sınırının eğitim boyunca nasıl şekillendiğini** görüyorsun.
- [`test_sinir_agi.py`](test_sinir_agi.py): Gradient kontrolü ve XOR testi

```bash
python proje_spiral.py      # → ciktilar/spiral.png
pytest -v
```

---

**➡️ Sonraki Dünya:** [🧱 Lego Atölyesi](../11-pytorch/). Aynı şeyi PyTorch ile 10 satırda yapıyoruz. 🔥
