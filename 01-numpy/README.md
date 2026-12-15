# 🥚 Dünya 01: Yumurta Kolisi
### NumPy: Yapay Zekânın Ana Dili

> 🧠 **Akılda Kalsın:** Veri = **sayı kolisi.** Yumurtaları tek tek damgalamazsın, koliye toptan damga basarsın. NumPy'de de döngü yazmazsın, bütün koliye **tek hamlede** işlem yaparsın.

---

## 🎬 Sahne

Pito, Bursa'daki bir yumurta çiftliğinde hafta sonu çalışıyor. Sabah 30.000 yumurtaya son kullanma tarihi damgası basılacak.

> 🤖 **Pito:** Kolay! Python'da şöyle yaparım:
> ```python
> for yumurta in yumurtalar:
>     yumurta.damgala()
> ```
> 🐔 **Çiftlik sahibi Kadir Abi:** Hepsini tek tek mi damgalayacaksın? Akşam olur! Bak, makineye bir koliyi koyuyorsun, **30 yumurtaya aynı anda** iniyor damga. Bum! Sonraki koli.

Yapay zekâda bu çok önemli. Bir fotoğraf **milyonlarca** sayıdır, bir veri seti **milyarlarca.** Python döngüleri bunlar için çok yavaştır. **NumPy**, sayılarla toptan çalışmanın aracıdır ve PyTorch dahil bütün ML kütüphaneleri onun fikri üzerine kuruludur.

---

## 📦 Koli Oluşturmak: `np.array`

```python
import numpy as np        # Herkes "np" diye kısaltır, gelenek

agirliklar = np.array([62, 58, 65, 60, 59, 63])      # 1 sıra yumurta (1 boyutlu)
print(agirliklar * 2)                                 # [124 116 130 120 118 126]  → DÖNGÜ YOK!
```

Liste ile karşılaştır:

```python
liste = [62, 58, 65]
liste * 2           # [62, 58, 65, 62, 58, 65]  → listeyi tekrarladı! 😅
np.array(liste) * 2 # [124, 116, 130]           → her elemanı 2 ile çarptı ✅
```

### Koli Şekilleri (shape)

```python
koli = np.array([
    [62, 58, 65, 60, 59],
    [61, 64, 57, 63, 60],
    [59, 62, 66, 58, 61],
])                          # 3 sıra × 5 sütun = 2 boyutlu koli

koli.shape     # (3, 5)   → 3 satır, 5 sütun
koli.ndim      # 2        → kaç boyutlu
koli.size      # 15       → toplam yumurta
koli.dtype     # int64    → içindeki sayıların türü
```

```
   Boyut sayısı     Örnek                          shape
   ─────────────────────────────────────────────────────────────
   0  (skaler)      tek yumurta: 62                ()
   1  (vektör)      bir sıra yumurta               (5,)
   2  (matris)      bir koli                       (3, 5)
   3  (tensör)      koliler yığını / renkli foto   (10, 3, 5)  ya da (yükseklik, genişlik, 3)
   4                fotoğraf yığını (batch)        (32, 3, 224, 224)
```

> 🤖 **Pito diyor ki:** Derin öğrenmede en sık göreceğin hata **shape uyuşmazlığı** olacak. Takıldığın her yerde önce `print(x.shape)` yaz. Bu repo boyunca bunu yüzlerce kez yapacaksın. 😄

### Hazır Koliler

```python
np.zeros((3, 4))              # 3×4 sıfır
np.ones((2, 2))               # 2×2 bir
np.arange(0, 10, 2)           # [0 2 4 6 8]       (range'in NumPy hali)
np.linspace(0, 1, 5)          # [0. 0.25 0.5 0.75 1.]  (0 ile 1 arası eşit 5 nokta)
np.eye(3)                     # 3×3 birim matris

rng = np.random.default_rng(42)          # 42 = tohum, her seferinde aynı "rastgele" sayılar
rng.random((2, 3))                       # 0-1 arası rastgele
rng.normal(loc=60, scale=3, size=1000)   # Ortalama 60, sapma 3 olan 1000 sayı (yumurta ağırlıkları gibi!)
rng.integers(1, 7, size=10)              # 10 zar
```

---

## 🎯 Koliden Seçmek: İndeksleme ve Dilimleme

Python listelerindeki gibi ama **her boyut için virgülle:**

```python
koli[0, 2]        # 1. satır, 3. sütun → 65
koli[1]           # 2. satırın tamamı
koli[:, 0]        # bütün satırların 1. sütunu → [62 61 59]
koli[0:2, 1:4]    # ilk 2 satır, 2-4. sütunlar (bir alt-koli)
koli[-1, -1]      # son satır, son sütun
```

### Şartla Seçmek (Boolean Maskeleme) ⭐

Yapay zekâda **çok** kullanılır:

```python
koli > 62                 # Her yumurta için True/False koli
koli[koli > 62]           # Sadece 62'den ağırlar → [65 64 63 66]
koli[koli < 58] = 0       # Küçükleri sıfırla (hatalı yumurta)
(koli > 62).sum()         # Kaç tane büyük yumurta var? → True'lar 1 sayılır
```

---

## ⚡ Toptan İşlemler (Vektörizasyon)

```python
koli + 1          # Her yumurtaya 1 ekle
koli * 0.001      # Grama değil kilograma çevir
np.sqrt(koli)     # Hepsinin karekökü
koli ** 2

a = np.array([1, 2, 3])
b = np.array([10, 20, 30])
a + b             # [11 22 33]  → eleman eleman
a * b             # [10 40 90]  → eleman eleman (matris çarpımı DEĞİL!)
```

### İstatistik

```python
koli.mean()           # Bütün kolinin ortalaması
koli.mean(axis=0)     # Her SÜTUNUN ortalaması  (yukarıdan aşağı ezer)
koli.mean(axis=1)     # Her SATIRIN ortalaması  (soldan sağa ezer)
koli.max(), koli.min(), koli.std(), koli.sum()
koli.argmax()         # En büyüğünün SIRASI (yeri)
```

> 🪤 **Pito'nun Tuzağı: axis.** `axis=0` "satırları ez" demek, yani sonuç **her sütun için bir** sayı olur. Ben de ilk başta hep karıştırırdım. Hatırlama yolu: **"axis hangi boyutu yok ediyorsa"** o.
> ```
>   koli.shape = (3, 5)
>   koli.mean(axis=0).shape = (5,)   ← 0. boyut (3) yok oldu
>   koli.mean(axis=1).shape = (3,)   ← 1. boyut (5) yok oldu
> ```

---

## 📡 Broadcasting: Farklı Boyutlu Kolileri Eşleştirmek

Her sütun farklı bir çiftlikten geldi ve her çiftliğin tartısı farklı sapıyor. Her sütuna farklı bir düzeltme eklemek istiyoruz:

```python
koli.shape                                    # (3, 5)
duzeltme = np.array([1, -2, 0, 3, -1])        # (5,)
koli + duzeltme                               # (3, 5) → düzeltme her SATIRA uygulandı!
```

NumPy, küçük koliyi büyük kolinin boyutuna **kendiliğinden genişletti.** Buna **broadcasting** denir.

```
   (3, 5)  +  (5,)    →  (5,) satır gibi davranır, 3 kez tekrarlanır  ✅
   (3, 5)  +  (3, 1)  →  (3, 1) sütun gibi davranır, 5 kez tekrarlanır ✅
   (3, 5)  +  (3,)    →  ❌ ValueError: shapes could not be broadcast
```

Kural: Shape'leri **sağdan** hizala. Her boyut ya **eşit** olmalı ya da biri **1** olmalı.

---

## 🔁 Koliyi Yeniden Düzenlemek

```python
x = np.arange(12)           # [0 1 2 ... 11]  shape (12,)
x.reshape(3, 4)             # 3×4
x.reshape(2, -1)            # -1 = "sen hesapla" → 2×6
x.reshape(3, 4).T           # Transpoz: satırlar ↔ sütunlar → 4×3
x.reshape(3, 4).flatten()   # Tekrar düzleştir

np.concatenate([a, b])      # Uç uca ekle
np.stack([a, b])            # Üst üste koy (yeni boyut)
```

---

## ✖️ Matris Çarpımı: `@`

Sinir ağlarının kalbi. [Dünya 04](../04-matematik/)'te anlamını göreceğiz, şimdilik sadece yazımını öğren:

```python
A = np.array([[1, 2], [3, 4]])     # (2, 2)
B = np.array([[5], [6]])            # (2, 1)
A @ B                               # [[17], [39]]  → (2, 1)
```

İçteki boyutlar eşit olmalı: `(2, 2) @ (2, 1)` → **(2, 1)**

---

## 🖼️ Bir Fotoğraf Aslında Bir Kolidir

```python
foto.shape    # (480, 640, 3)  → 480 piksel yükseklik, 640 genişlik, 3 renk (Kırmızı, Yeşil, Mavi)
foto[0, 0]    # Sol üst pikselin rengi: [R, G, B]  → mesela [135, 206, 235] (gök mavisi)
```

Her piksel 0 (karanlık) ile 255 (en parlak) arası bir sayıdır. Fotoğrafı **parlatmak** = bütün koliye sayı eklemek. **Siyah-beyaz** yapmak = renk kanallarının ortalamasını almak. Bu dünyanın projesinde tam olarak bunu yapacağız!

---

## 🏎️ Ne Kadar Hızlı?

```python
import time
sayilar = list(range(1_000_000))
dizi = np.arange(1_000_000)

sum(x * x for x in sayilar)     # Python döngüsü 🐢
(dizi * dizi).sum()             # NumPy 🚀
```

Bilgisayara göre değişir ama NumPy genelde **5 ila 50 kat** daha hızlıdır. Matris çarpımı gibi ağır işlemlerde fark **yüzlerce kata** çıkar. `ornekler.py` bunu senin bilgisayarında ölçüyor.

---

## 🎒 Çantana Koy

```python
import numpy as np
a = np.array([...])   np.zeros(s)  np.ones(s)  np.arange()  np.linspace()
rng = np.random.default_rng(42);  rng.normal()  rng.random()  rng.integers()

a.shape  a.ndim  a.dtype  a.reshape(r, -1)  a.T  a.flatten()
a[i, j]  a[:, 0]  a[1:3, 2:]  a[a > 5]           # seç
a + b  a * b (eleman eleman)   a @ b (matris çarpımı)
a.mean(axis=0) .sum() .max() .argmax() .std()     # axis = yok edilen boyut
Broadcasting: shape'leri sağdan hizala, eşit ya da 1 olmalı
Takıldın mı? → print(x.shape)
```

## 🏋️ Sıra Sende

1. ⭐ 1'den 100'e kadar sayıların karelerinin toplamını **tek satırda** hesapla.
2. ⭐ 5×5'lik rastgele bir matris oluştur, 0.5'ten büyükleri 1, küçükleri 0 yap.
3. ⭐⭐ Bir sınıfın 4 sınavdaki notları `(30, 4)` şeklinde. Her öğrencinin ortalamasını ve her sınavın ortalamasını bul. Hangi öğrenci en yüksek ortalamaya sahip (`argmax`)?
4. ⭐⭐ Notları **standardize et:** her sütundan o sütunun ortalamasını çıkar, standart sapmasına böl (broadcasting!). Sonuçta her sütunun ortalaması ~0, sapması ~1 olmalı. (ML'de bu çok yapılır!)
5. ⭐⭐⭐ İki nokta listesi var: `A (100, 2)` ve `B (50, 2)`. Her A noktasının her B noktasına uzaklığını **döngüsüz** hesapla. Sonuç `(100, 50)` olmalı. (İpucu: `A[:, None, :] - B[None, :, :]`)

## 🛠️ Dünyanın Projesi: Pito'nun Fotoğraf Stüdyosu 📸

[`proje_fotograf_studyosu.py`](proje_fotograf_studyosu.py): Bir İstanbul gün batımı manzarasını **sıfırdan, sadece NumPy ile** çiziyoruz (gökyüzü, güneş, deniz, Kız Kulesi silueti). Sonra Instagram filtreleri yapıyoruz: siyah-beyaz, negatif, parlaklık, ayna, kırpma, bulanıklaştırma ve **kenar bulma.** Hepsi döngüsüz, toptan koli işlemleriyle!

> 🤖 **Pito diyor ki:** Kenar bulma filtresini iyi incele. [Dünya 13](../13-cnn/)'te CNN'lerin **kendi filtrelerini kendileri öğrendiğini** göreceksin. Bu dünyada filtreyi biz elle yazıyoruz.

```bash
python proje_fotograf_studyosu.py
# → ciktilar/fotograf_studyosu.png
```

---

**➡️ Sonraki Dünya:** [📒 Muhtarlık Defteri](../02-pandas/). Gerçek hayattaki dağınık tablolarla tanışıyoruz.
